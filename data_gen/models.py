"""
Data models for the synthetic policy corpus.

Why this file exists:
    We never write content straight into the PDF. First we build the whole
    document as plain Python objects (Corpus -> Domain -> Policy -> Section ->
    Block). Then a separate renderer turns those objects into a PDF.

    Keeping "what the content is" apart from "how it looks" means we can later
    render the same corpus as DOCX or HTML without touching the content code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Union


# ---------------------------------------------------------------------------
# Content blocks: the smallest pieces of a section.
# Each block type maps to one kind of visual element in the PDF.
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    """A normal paragraph of text."""
    text: str
    # Optional footnote marker such as "1". The renderer prints it as a
    # superscript at the end of the paragraph.
    footnote_marker: str = ""


@dataclass
class BulletList:
    """An unordered list (bullets)."""
    items: list[str]


@dataclass
class NumberedSteps:
    """An ordered list of procedure steps (1, 2, 3 ...)."""
    title: str
    steps: list[str]


@dataclass
class NumberedRule:
    """
    One numbered policy rule. The renderer numbers it from the section
    number, for example "4.3", the way real policy documents do.
    """
    text: str


@dataclass
class TableBlock:
    """A table with a caption, a header row and data rows."""
    caption: str
    header: list[str]
    rows: list[list[str]]
    # Relative column widths, e.g. [0.3, 0.7]. Leave empty for equal widths.
    col_ratios: list[float] = field(default_factory=list)


@dataclass
class Footnote:
    """Small-print note shown at the end of a section."""
    marker: str
    text: str


@dataclass
class FAQ:
    """A single question-and-answer pair."""
    question: str
    answer: str


# A Block is any one of the types above.
Block = Union[TextBlock, BulletList, NumberedSteps, NumberedRule, TableBlock, Footnote, FAQ]


# ---------------------------------------------------------------------------
# Document structure
# ---------------------------------------------------------------------------

@dataclass
class Section:
    """A numbered section inside a policy, e.g. '4. Policy Statements'."""
    heading: str
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Policy:
    """
    One policy document. The fields at the top become the "document control"
    box in the PDF, and later we will store them as metadata on every chunk
    (policy_id, version, status ...) so the retriever can filter on them.
    """
    policy_id: str          # e.g. "HR-004"
    title: str              # e.g. "Performance Management"
    domain_code: str        # e.g. "HR"
    version: str            # e.g. "3.1"
    status: str             # "Current" or "Superseded"
    effective_date: str     # ISO date, e.g. "2025-07-01"
    owner: str              # job title that owns the policy
    approved_by: str        # person who signed it off
    classification: str = "Internal"
    sections: list[Section] = field(default_factory=list)
    # Facts we know are inside this policy. Not printed: used only to create
    # evaluation questions with known correct answers.
    facts: list[dict] = field(default_factory=list)


@dataclass
class Domain:
    """A business area (HR, IT Security ...). Each one becomes a 'Part' of the PDF."""
    code: str
    name: str
    policies: list[Policy] = field(default_factory=list)


@dataclass
class GoldenQA:
    """
    A question with a known correct answer. Saved to JSON and used later as
    the LangSmith evaluation dataset.
    """
    qa_id: str
    question: str
    expected_answer: str
    category: str                  # e.g. "version_conflict", "unanswerable"
    source_policy_ids: list[str]   # where the answer lives ([] if unanswerable)
    answerable: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Corpus:
    """The whole compendium: every domain and its policies."""
    company_name: str
    domains: list[Domain] = field(default_factory=list)

    def domain(self, code: str) -> Domain:
        """Find a domain by its code, e.g. corpus.domain('HR')."""
        for d in self.domains:
            if d.code == code:
                return d
        raise KeyError(f"Unknown domain code: {code}")

    def all_policies(self) -> list[Policy]:
        return [p for d in self.domains for p in d.policies]
