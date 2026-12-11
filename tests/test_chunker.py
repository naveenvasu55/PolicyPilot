"""Chunker rules, tested on small hand-made sections (no PDF needed)."""

import pytest

from ingestion.chunker import SectionChunker
from ingestion.loader import PageElement
from ingestion.parser import SectionUnit

MANIFEST = {("HR-999", "1.0"): {"status": "Current", "effective_date": "2026-01-01", "owner": "HR"}}


@pytest.fixture
def chunker():
    return SectionChunker(max_tokens=200, overlap_tokens=20, encoding="cl100k_base", source="test.pdf")


def unit(*elements, policy_id="HR-999", version="1.0"):
    return SectionUnit(unit_type="policy_section", title="Leave Entitlements", domain="HR",
                       policy_id=policy_id, policy_title="Test Leave Policy", version=version,
                       section_number=6, elements=list(elements))


def table(rows: int) -> str:
    lines = ["|Activity|Target|Escalate to|", "|---|---|---|"]
    lines += [f"|Activity number {i}|{i} business days|Manager {i}|" for i in range(rows)]
    return "\n".join(lines)


def test_every_chunk_carries_a_context_header(chunker):
    [doc] = chunker.chunk([unit(PageElement("text", "Primary caregivers get 16 weeks.", 33, 100.0))], MANIFEST)
    assert doc.page_content.startswith(
        "[HR-999 Test Leave Policy | v1.0 | Status: Current | Effective: 2026-01-01]\n"
        "Section 6: Leave Entitlements")
    assert doc.metadata["status"] == "Current"
    assert doc.metadata["policy_id"] == "HR-999"


def test_text_and_footnote_on_next_page_stay_together(chunker):
    [doc] = chunker.chunk([unit(
        PageElement("text", "Primary caregivers get 16 weeks at full pay. 1", 33, 700.0),
        PageElement("text", "1 Netherlands employees receive 20 weeks.", 34, 80.0),
    )], MANIFEST)
    assert "16 weeks" in doc.page_content and "Netherlands" in doc.page_content
    assert (doc.metadata["page_start"], doc.metadata["page_end"]) == (33, 34)


def test_small_table_is_never_split(chunker):
    docs = chunker.chunk([unit(PageElement("text", "Intro.", 1, 1.0),
                               PageElement("table", table(4), 1, 2.0))], MANIFEST)
    table_docs = [d for d in docs if d.metadata["has_table"]]
    assert len(table_docs) == 1
    assert all(f"Activity number {i}" in table_docs[0].page_content for i in range(4))


def test_big_table_is_split_by_rows_with_header_repeated(chunker):
    docs = chunker.chunk([unit(PageElement("table", table(60), 1, 1.0))], MANIFEST)
    assert len(docs) > 1
    for doc in docs:
        assert "|Activity|Target|Escalate to|\n|---|---|---|" in doc.page_content
        assert doc.metadata["token_count"] <= 200
    all_rows = [line for d in docs for line in d.page_content.splitlines() if line.startswith("|Activity number")]
    assert len(all_rows) == 60                  # no row lost or duplicated


def test_long_paragraph_is_split_within_budget(chunker):
    long_text = " ".join(f"Sentence number {i} about leave rules." for i in range(200))
    docs = chunker.chunk([unit(PageElement("text", long_text, 1, 1.0))], MANIFEST)
    assert len(docs) > 1
    assert all(d.metadata["token_count"] <= 200 for d in docs)


def test_chunk_ids_are_stable_and_content_based(chunker):
    section = unit(PageElement("text", "Primary caregivers get 16 weeks.", 33, 1.0))
    first = chunker.chunk([section], MANIFEST)[0].id
    again = chunker.chunk([section], MANIFEST)[0].id
    edited = chunker.chunk([unit(PageElement("text", "Primary caregivers get 18 weeks.", 33, 1.0))], MANIFEST)[0].id
    assert first == again       # same content -> same ID -> no re-embedding
    assert first != edited      # changed content -> new ID -> re-embedded


def test_policy_missing_from_manifest_is_marked_unknown(chunker):
    [doc] = chunker.chunk([unit(PageElement("text", "Text.", 1, 1.0), policy_id="XX-001")], MANIFEST)
    assert "Status: Unknown" in doc.page_content
    assert doc.metadata["status"] == ""
