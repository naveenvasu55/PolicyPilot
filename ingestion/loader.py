"""
Step 1 of ingestion: read the PDF into a flat list of "elements".

Why not just use LangChain's PyPDFLoader?
    PyPDFLoader gives one blob of text per page. That loses three things we
    need for good RAG on policy documents:
      1. Tables. Rows come out as loose words, so "G5 / 12 hours / Premium
         Economy" no longer line up. We use PyMuPDF's table finder and keep
         every table as a Markdown table, which LLMs read very well.
      2. Headings. We need to know where a policy and a section start, so we
         read the font size and bold flag of each text block.
      3. Noise. Page headers/footers ("INTERNAL USE ONLY", "Page 34") repeat
         on every page and would pollute every chunk. We drop them by position.

Output: list[PageElement] in reading order. parser.py turns it into sections.
"""

from __future__ import annotations

import logging
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

import pymupdf  # PyMuPDF

log = logging.getLogger(__name__)

# The page header sits above y=50 and the footer below y=795 (A4 = 842pt tall).
HEADER_BOTTOM_Y = 50
FOOTER_TOP_Y = 795

# Table-of-contents pages are full of dot leaders ". . . . . 12". Indexing
# them would make every policy title match the TOC instead of the policy.
TOC_LEADER = re.compile(r"(?:\.\s+){10,}")

POLICY_TITLE = re.compile(r"^([A-Z]{2,4}-\d{3})\s+(.+?)\s+\(v(\d+(?:\.\d+)*)\)$")
SECTION_TITLE = re.compile(r"^(\d+)\.\s+(.+)$")
PART_TITLE = re.compile(r"^Part\s+\d+:\s+(.+)$")

BOLD_FLAG = 16  # PyMuPDF span flag bit for bold text


@dataclass
class PageElement:
    """One piece of the page in reading order."""
    kind: str      # "big_title" | "policy_title" | "section_title" | "text" | "table"
    text: str
    page: int      # 1-based page number (what a human sees in the footer)
    y: float       # vertical position, used to sort elements on a page


def _clean(text: str) -> str:
    """Tidy extracted text: bullet glyphs -> '-', collapse whitespace."""
    text = text.replace("�", "-").replace("•", "-")
    return re.sub(r"\s+", " ", text).strip()


def _classify(text: str, size: float, bold: bool) -> str:
    """
    Decide what a text block is from its font size + pattern.
    Sizes come from data_gen's styles: Part 20pt, Policy 15pt, Section 11.5pt.
    Using BOTH size and a regex avoids false matches like a rule "4.1 ...".
    """
    if size >= 18:
        return "big_title"
    if size >= 14 and POLICY_TITLE.match(text):
        return "policy_title"
    if 11 <= size < 14 and bold and SECTION_TITLE.match(text):
        return "section_title"
    return "text"


def _is_toc_page(page: pymupdf.Page) -> bool:
    return len(TOC_LEADER.findall(page.get_text())) >= 5


def _page_elements(page: pymupdf.Page, page_no: int) -> list[PageElement]:
    elements: list[PageElement] = []

    # --- 1. Tables: extract each one as Markdown, remember where it is ---
    table_rects = []
    for table in page.find_tables().tables:
        rect = pymupdf.Rect(table.bbox)
        table_rects.append(rect)
        markdown = table.to_markdown(clean=False).strip().replace("<br>", " ")
        elements.append(PageElement("table", markdown, page_no, rect.y0))

    # --- 2. Text blocks outside tables, headers and footers ---
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:          # 0 = text, 1 = image
            continue
        rect = pymupdf.Rect(block["bbox"])
        if rect.y1 < HEADER_BOTTOM_Y or rect.y0 > FOOTER_TOP_Y:
            continue                    # page header / footer
        centre = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        if any(tr.contains(centre) for tr in table_rects):
            continue                    # already captured inside a table

        spans = [s for line in block["lines"] for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = _clean(" ".join(s["text"] for s in spans))
        size = max(s["size"] for s in spans if s["text"].strip() not in ("�", "•"))
        bold = bool(spans[0]["flags"] & BOLD_FLAG)
        elements.append(PageElement(_classify(text, size, bold), text, page_no, rect.y0))

    # Reading order = top to bottom
    elements.sort(key=lambda e: e.y)
    return elements


def _has_running_header(page: pymupdf.Page) -> bool:
    """Normal pages have a header line at the top. The cover page does not."""
    return any(b[3] < HEADER_BOTTOM_Y for b in page.get_text("blocks"))


def _load_page_range(pdf_path: str, start: int, stop: int) -> tuple[list[PageElement], int]:
    """
    Worker: load pages [start, stop). Runs in its own process, so it opens
    its own copy of the PDF (PyMuPDF documents can't be shared between processes).
    Returns (elements, number of pages skipped).
    """
    elements: list[PageElement] = []
    skipped = 0
    with pymupdf.open(pdf_path) as doc:
        for index in range(start, stop):
            page = doc[index]
            # Skip the cover (no running header) and table-of-contents pages
            if not _has_running_header(page) or _is_toc_page(page):
                skipped += 1
                continue
            elements.extend(_page_elements(page, page_no=index + 1))
    return elements, skipped


def load_pdf_elements(pdf_path: Path, workers: int | None = None) -> list[PageElement]:
    """
    Read every page of the PDF and return its elements in reading order.

    Table detection is CPU-heavy (about 0.3-1 s per page), so pages are split
    into ranges and processed in parallel. Measured: 4 processes are ~1.6x
    faster than 1. More than 4 did not help, because PyMuPDF's layout model
    already uses several threads per process.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}. Run `python -m data_gen.generate` first.")

    with pymupdf.open(pdf_path) as doc:
        page_count = doc.page_count
    workers = workers or max(1, min(4, (os.cpu_count() or 2) - 1))
    step = math.ceil(page_count / workers)
    ranges = [(i, min(i + step, page_count)) for i in range(0, page_count, step)]
    log.info("Loading %s (%d pages) with %d worker processes", pdf_path.name, page_count, len(ranges))

    elements: list[PageElement] = []
    skipped = 0
    with ProcessPoolExecutor(max_workers=len(ranges)) as pool:
        # pool.map keeps the results in page order
        for part, part_skipped in pool.map(_load_page_range, repeat(str(pdf_path)),
                                           [r[0] for r in ranges], [r[1] for r in ranges]):
            elements.extend(part)
            skipped += part_skipped

    log.info("Extracted %d elements (%d tables); skipped %d cover/TOC pages",
             len(elements), sum(e.kind == "table" for e in elements), skipped)
    return elements
