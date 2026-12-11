"""
PDF renderer: turns the Corpus objects into a real-looking PDF with ReportLab.

What makes it look like a real company document:
    - cover page, clickable table of contents and PDF bookmarks (side panel)
    - header and footer on every page with company name and page number
    - a "document control" box under every policy title
    - real tables, numbered rules, bullet lists and footnotes

Those details also matter for RAG later: page numbers become citations,
and tables test whether our loader keeps rows together.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, ListFlowable, ListItem, NextPageTemplate, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from .config import GeneratorConfig
from .models import (
    FAQ, BulletList, Corpus, Footnote, NumberedRule, NumberedSteps, Policy,
    TableBlock, TextBlock,
)

BRAND = colors.HexColor("#1F3A5F")   # dark blue used for headings and table headers
LIGHT = colors.HexColor("#E8EEF5")   # light blue used for table stripes

# Heading style name -> bookmark level. Levels 0 and 1 also go into the TOC.
OUTLINE_LEVELS = {"PartTitle": 0, "PolicyTitle": 1, "SectionTitle": 2}


def _p(text: str) -> str:
    """Escape &, < and > so ReportLab doesn't read them as markup."""
    return escape(text)


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica",
                          fontSize=10, leading=14, spaceAfter=6)
    return {
        "Body": body,
        "CoverTitle": ParagraphStyle("CoverTitle", parent=body, fontName="Helvetica-Bold",
                                     fontSize=26, leading=32, alignment=TA_CENTER, textColor=BRAND),
        "CoverSub": ParagraphStyle("CoverSub", parent=body, fontSize=14, leading=20,
                                   alignment=TA_CENTER),
        "PartTitle": ParagraphStyle("PartTitle", parent=body, fontName="Helvetica-Bold",
                                    fontSize=20, leading=26, textColor=BRAND, spaceAfter=14),
        "PolicyTitle": ParagraphStyle("PolicyTitle", parent=body, fontName="Helvetica-Bold",
                                      fontSize=15, leading=20, textColor=BRAND, spaceAfter=8),
        # keepWithNext stops a heading being stranded at the bottom of a page
        "SectionTitle": ParagraphStyle("SectionTitle", parent=body, fontName="Helvetica-Bold",
                                       fontSize=11.5, leading=16, spaceBefore=10,
                                       spaceAfter=4, keepWithNext=1),
        "SubTitle": ParagraphStyle("SubTitle", parent=body, fontName="Helvetica-Bold",
                                   fontSize=10, keepWithNext=1),
        "Cell": ParagraphStyle("Cell", parent=body, fontSize=8.5, leading=11, spaceAfter=0),
        "Caption": ParagraphStyle("Caption", parent=body, fontName="Helvetica-Oblique",
                                  fontSize=8.5, textColor=colors.grey, keepWithNext=1),
        "Footnote": ParagraphStyle("Footnote", parent=body, fontSize=7.5, leading=10,
                                   textColor=colors.HexColor("#444444")),
        "TOCHeading": ParagraphStyle("TOCHeading", parent=body, fontName="Helvetica-Bold",
                                     fontSize=18, leading=24, textColor=BRAND, spaceAfter=12),
    }


# ---------------------------------------------------------------------------
# Document template: page layout, header/footer, bookmarks, TOC hooks
# ---------------------------------------------------------------------------
class CompendiumDocTemplate(BaseDocTemplate):
    def __init__(self, filename: str, cfg: GeneratorConfig) -> None:
        super().__init__(
            filename, pagesize=A4,
            leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2.3 * cm, bottomMargin=2 * cm,
            # PDF metadata (visible in File > Properties)
            title=cfg.document_title, author=cfg.company_name,
            subject="Internal policies and procedures", creator="data_gen",
            invariant=True,   # no timestamps inside the file -> same bytes every run
        )
        self.cfg = cfg
        self.total_pages = 0
        self._bookmark_id = 0

        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="body")
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame]),   # no header/footer on the cover
            PageTemplate(id="body", frames=[frame], onPage=self._header_footer),
        ])

    def beforeDocument(self) -> None:
        # multiBuild renders the document several times (to fill in TOC page
        # numbers). Reset the bookmark counter each pass so keys match.
        self._bookmark_id = 0

    def _header_footer(self, canvas, doc) -> None:
        """Draws the header and footer on every normal page."""
        width, height = A4
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.setStrokeColor(colors.lightgrey)
        # header
        canvas.drawString(self.leftMargin, height - 1.4 * cm, self.cfg.company_name)
        canvas.drawRightString(width - self.rightMargin, height - 1.4 * cm, "INTERNAL USE ONLY")
        canvas.line(self.leftMargin, height - 1.55 * cm, width - self.rightMargin, height - 1.55 * cm)
        # footer
        canvas.line(self.leftMargin, 1.5 * cm, width - self.rightMargin, 1.5 * cm)
        canvas.drawString(self.leftMargin, 1.1 * cm, f"{self.cfg.document_title} | {self.cfg.edition}")
        canvas.drawRightString(width - self.rightMargin, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()
        self.total_pages = max(self.total_pages, doc.page)

    def afterFlowable(self, flowable) -> None:
        """
        Called by ReportLab after each element is placed on a page.
        For headings we add a PDF bookmark and a table-of-contents entry.
        """
        if not isinstance(flowable, Paragraph):
            return
        level = OUTLINE_LEVELS.get(flowable.style.name)
        if level is None:
            return
        text = flowable.getPlainText()
        self._bookmark_id += 1
        key = f"h{self._bookmark_id}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=level < 1)
        if level <= 1:   # only parts and policies in the printed TOC
            self.notify("TOCEntry", (level, _p(text), self.page, key))


# ---------------------------------------------------------------------------
# Converting content blocks to ReportLab elements ("flowables")
# ---------------------------------------------------------------------------
def _table(block: TableBlock, s: dict, avail_width: float) -> list:
    ratios = block.col_ratios or [1 / len(block.header)] * len(block.header)
    # Wrapping every cell in a Paragraph lets long text wrap inside the cell.
    data = [[Paragraph(f"<b>{_p(h)}</b>", s["Cell"]) for h in block.header]]
    data += [[Paragraph(_p(c), s["Cell"]) for c in row] for row in block.rows]
    table = Table(data, colWidths=[avail_width * r for r in ratios], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),          # shaded header row
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA8B8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return [Paragraph(_p(block.caption), s["Caption"]), table, Spacer(1, 8)]


def _control_box(policy: Policy, s: dict, avail_width: float) -> Table:
    """The 'document control' box printed under each policy title."""
    status = policy.status.upper()
    if policy.status != "Current":
        status = f'<font color="#B00020"><b>{status}</b></font>'
    rows = [
        ["Policy ID", policy.policy_id, "Version", policy.version],
        ["Status", status, "Effective date", policy.effective_date],
        ["Policy owner", policy.owner, "Approved by", policy.approved_by],
        ["Classification", policy.classification, "Review cycle", "Annual"],
    ]
    data = [[Paragraph(f"<b>{c}</b>" if i % 2 == 0 else c, s["Cell"]) for i, c in enumerate(r)]
            for r in rows]
    table = Table(data, colWidths=[avail_width * r for r in (0.18, 0.32, 0.18, 0.32)])
    table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, BRAND),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("BACKGROUND", (0, 0), (0, -1), LIGHT),
        ("BACKGROUND", (2, 0), (2, -1), LIGHT),
    ]))
    return table


def _block(block, section_no: int, rule_no: int, s: dict, avail_width: float) -> list:
    """Turn one content block into a list of ReportLab flowables."""
    if isinstance(block, TextBlock):
        marker = f"<super>{block.footnote_marker}</super>" if block.footnote_marker else ""
        return [Paragraph(_p(block.text) + marker, s["Body"])]
    if isinstance(block, NumberedRule):
        return [Paragraph(f"<b>{section_no}.{rule_no}</b>&nbsp;&nbsp;{_p(block.text)}", s["Body"])]
    if isinstance(block, BulletList):
        items = [ListItem(Paragraph(_p(i), s["Body"]), leftIndent=14) for i in block.items]
        return [ListFlowable(items, bulletType="bullet", start="•", leftIndent=14)]
    if isinstance(block, NumberedSteps):
        items = [ListItem(Paragraph(_p(st), s["Body"]), leftIndent=16) for st in block.steps]
        return [Paragraph(_p(block.title), s["SubTitle"]),
                ListFlowable(items, bulletType="1", leftIndent=16)]
    if isinstance(block, TableBlock):
        return _table(block, s, avail_width)
    if isinstance(block, Footnote):
        return [Paragraph(f"<super>{block.marker}</super> {_p(block.text)}", s["Footnote"])]
    if isinstance(block, FAQ):
        return [Paragraph(f"<b>Q: {_p(block.question)}</b>", s["Body"]),
                Paragraph(f"A: {_p(block.answer)}", s["Body"])]
    raise TypeError(f"Unknown block type: {type(block).__name__}")


def _policy(policy: Policy, s: dict, avail_width: float) -> list:
    """All flowables for one policy, starting on a new page."""
    out = [
        PageBreak(),
        Paragraph(_p(f"{policy.policy_id}  {policy.title} (v{policy.version})"), s["PolicyTitle"]),
        _control_box(policy, s, avail_width),
        Spacer(1, 10),
    ]
    for section_no, section in enumerate(policy.sections, start=1):
        out.append(Paragraph(_p(f"{section_no}. {section.heading}"), s["SectionTitle"]))
        rule_no = 0
        for block in section.blocks:
            if isinstance(block, NumberedRule):
                rule_no += 1
            out.extend(_block(block, section_no, rule_no, s, avail_width))
    return out


# ---------------------------------------------------------------------------
# Front matter
# ---------------------------------------------------------------------------
def _cover(cfg: GeneratorConfig, s: dict) -> list:
    return [
        Spacer(1, 6 * cm),
        Paragraph(_p(cfg.company_name), s["CoverSub"]),
        Spacer(1, 0.8 * cm),
        Paragraph(_p(cfg.document_title), s["CoverTitle"]),
        Spacer(1, 0.8 * cm),
        Paragraph(_p(cfg.edition), s["CoverSub"]),
        Spacer(1, 8 * cm),
        Paragraph("Synthetic document describing a fictional organisation. "
                  "Generated for software testing; not real policy.", s["Caption"]),
    ]


def _toc(s: dict) -> list:
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle("TOC0", fontName="Helvetica-Bold", fontSize=10.5, leading=15,
                       spaceBefore=6, textColor=BRAND),
        ParagraphStyle("TOC1", fontName="Helvetica", fontSize=9, leading=12, leftIndent=16),
    ]
    return [Paragraph("Table of Contents", s["TOCHeading"]), toc]


def _about(corpus: Corpus, cfg: GeneratorConfig, s: dict) -> list:
    """An introduction page, the way real compendiums start."""
    count = len(corpus.all_policies())
    return [
        PageBreak(),
        Paragraph("About this Compendium", s["PartTitle"]),
        Paragraph(_p(f"This compendium brings together {count} policies, standards and procedures "
                     f"that apply to all staff of {cfg.company_name}. It is organised into "
                     f"{len(corpus.domains)} parts, one for each business function."), s["Body"]),
        Paragraph("<b>Policy identifiers.</b> Each policy has an identifier made of a function code "
                  "and a number, for example HR-004. The version number increases whenever the "
                  "content changes.", s["Body"]),
        Paragraph("<b>Status.</b> Only policies marked CURRENT are in force. Policies marked "
                  "SUPERSEDED are kept in this compendium for audit reference only. Finance "
                  "circulars may amend specific sections of other policies; where they do, the "
                  "circular states which section it replaces.", s["Body"]),
        Paragraph("<b>Questions.</b> Contact the policy owner shown in the document control box "
                  "of each policy.", s["Body"]),
    ]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def render_pdf(corpus: Corpus, cfg: GeneratorConfig, out_path: Path) -> int:
    """Render the corpus to `out_path`. Returns the number of pages."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s = build_styles()
    doc = CompendiumDocTemplate(str(out_path), cfg)

    story: list = _cover(cfg, s)
    story += [NextPageTemplate("body"), PageBreak()]   # switch to header/footer pages
    story += _toc(s)
    story += _about(corpus, cfg, s)

    for part_no, domain in enumerate(corpus.domains, start=1):
        # Part divider page with a short list of the policies in this part
        story += [PageBreak(), Paragraph(_p(f"Part {part_no}: {domain.name}"), s["PartTitle"]),
                  Paragraph(_p(f"This part contains {len(domain.policies)} policies owned by the "
                               f"{domain.name} function:"), s["Body"]),
                  ListFlowable([ListItem(Paragraph(_p(f"{p.policy_id}  {p.title} (v{p.version}, "
                                                      f"{p.status})"), s["Body"]), leftIndent=14)
                                for p in domain.policies],
                               bulletType="bullet", start="•", leftIndent=14)]
        for policy in domain.policies:
            story += _policy(policy, s, doc.width)

    # multiBuild = build several times until TOC page numbers stop changing
    doc.multiBuild(story)
    return doc.total_pages
