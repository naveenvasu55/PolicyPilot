"""
Step 3 of ingestion: turn sections into chunks (LangChain Documents).

Chunking rules (these are the things to explain in an interview):

1. One section -> one chunk, when it fits (most do). Section = natural unit
   of meaning, and it makes the citation precise: "HR-013, section 6, p.33".

2. Long sections are packed paragraph by paragraph up to CHUNK_MAX_TOKENS.
   We never split in the middle of a rule or a paragraph unless that single
   paragraph is itself too long (then a token-based splitter with overlap
   cuts it).

3. Tables are never split across chunks. A very large table is split by
   rows, and every part repeats the header row so it still makes sense alone.

4. Every chunk starts with a "context header":
       [HR-013 Parental Leave | v3.1 | Status: Current | Effective: 2025-01-01]
       Section 6: Leave Entitlements
   Without it, a chunk that only says "16 weeks at full pay" has no idea
   which policy, version or status it belongs to. With it, both the vector
   search and the LLM can tell v2.0 (superseded) from v3.0 (current).

5. Each chunk gets a stable ID = hash of its content + position. Same
   content -> same ID, which is what makes re-running ingestion free (see
   indexer.py).
"""

from __future__ import annotations

import hashlib
import logging

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .loader import PageElement
from .parser import SectionUnit

log = logging.getLogger(__name__)


class SectionChunker:
    def __init__(self, max_tokens: int, overlap_tokens: int, encoding: str, source: str) -> None:
        self.max_tokens = max_tokens
        self.source = source                       # PDF file name, saved in metadata
        self.enc = tiktoken.get_encoding(encoding)  # same tokenizer as the embedding model
        self.encoding = encoding
        self.overlap_tokens = overlap_tokens

    def count(self, text: str) -> int:
        return len(self.enc.encode(text))

    # ------------------------------------------------------------------
    def chunk(self, units: list[SectionUnit], manifest: dict[tuple[str, str], dict]) -> list[Document]:
        docs: list[Document] = []
        for unit in units:
            meta = self._metadata(unit, manifest)
            header = self._header(unit, meta)
            budget = self.max_tokens - self.count(header) - 2
            for index, (body, pages) in enumerate(self._pack(unit.elements, budget)):
                text = f"{header}\n\n{body}"
                chunk_meta = {
                    **meta,
                    "chunk_index": index,
                    "page_start": min(pages),
                    "page_end": max(pages),
                    "has_table": "|---" in body,
                    "token_count": self.count(text),
                }
                docs.append(Document(page_content=text, metadata=chunk_meta,
                                     id=self._chunk_id(text, chunk_meta)))
        log.info("Created %d chunks from %d section units", len(docs), len(units))
        return docs

    # ------------------------------------------------------------------
    def _metadata(self, unit: SectionUnit, manifest: dict) -> dict:
        """
        Metadata stored next to each vector. Chroma only accepts str/int/float/
        bool values (no None), so missing values become "".
        The retriever can filter on these later, e.g. status == "Current".
        """
        record = manifest.get((unit.policy_id, unit.version), {})
        if unit.policy_id and not record:
            log.warning("Policy %s v%s not found in manifest", unit.policy_id, unit.version)
        return {
            "source": self.source,
            "unit_type": unit.unit_type,
            "domain": unit.domain,
            "policy_id": unit.policy_id,
            "policy_title": unit.policy_title,
            "version": unit.version,
            "status": record.get("status", ""),
            "effective_date": record.get("effective_date", ""),
            "owner": record.get("owner", ""),
            "section_number": unit.section_number,
            "section_title": unit.title,
        }

    @staticmethod
    def _header(unit: SectionUnit, meta: dict) -> str:
        if unit.unit_type != "policy_section":
            return f"[{unit.title}]"
        return (f"[{unit.policy_id} {unit.policy_title} | v{unit.version} | "
                f"Status: {meta['status'] or 'Unknown'} | Effective: {meta['effective_date'] or 'Unknown'}]\n"
                f"Section {unit.section_number}: {unit.title}")

    # ------------------------------------------------------------------
    def _pieces(self, elements: list[PageElement], budget: int) -> list[tuple[str, int]]:
        """
        Break a section into pieces that each fit in the budget:
        - normal paragraph -> 1 piece (or several if the paragraph is huge)
        - table            -> 1 piece (or row groups with the header repeated)
        """
        pieces: list[tuple[str, int]] = []
        for el in elements:
            if self.count(el.text) <= budget:
                pieces.append((el.text, el.page))
            elif el.kind == "table":
                pieces.extend((part, el.page) for part in self._split_table(el.text, budget))
            else:
                pieces.extend((part, el.page) for part in self._split_text(el.text, budget))
        return pieces

    def _split_text(self, text: str, budget: int) -> list[str]:
        """
        Split ONE paragraph that is longer than the budget. Pieces are sized to
        the budget (max_tokens minus the context header), not to max_tokens,
        otherwise header + piece would overshoot the limit.
        """
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=self.encoding, chunk_size=budget,
            chunk_overlap=min(self.overlap_tokens, budget // 4),
        )
        return splitter.split_text(text)

    def _split_table(self, markdown: str, budget: int) -> list[str]:
        """Split a big Markdown table by rows; each part keeps the header rows."""
        lines = markdown.splitlines()
        head, rows = lines[:2], lines[2:]          # header row + |---| separator
        parts, current = [], list(head)
        for row in rows:
            if len(current) > 2 and self.count("\n".join(current + [row])) > budget:
                parts.append("\n".join(current))
                current = list(head)
            current.append(row)
        parts.append("\n".join(current))
        return parts

    def _pack(self, elements: list[PageElement], budget: int):
        """
        Greedily fill each chunk with whole pieces until the next one would
        not fit. Yields (chunk_body, pages_it_came_from).
        """
        body: list[str] = []
        pages: list[int] = []
        used = 0
        for text, page in self._pieces(elements, budget):
            size = self.count(text) + 1
            if body and used + size > budget:
                yield "\n".join(body), pages
                body, pages, used = [], [], 0
            body.append(text)
            pages.append(page)
            used += size
        if body:
            yield "\n".join(body), pages

    @staticmethod
    def _chunk_id(text: str, meta: dict) -> str:
        key = f"{meta['source']}|{meta['policy_id']}|{meta['version']}|" \
              f"{meta['section_number']}|{meta['chunk_index']}|{text}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
