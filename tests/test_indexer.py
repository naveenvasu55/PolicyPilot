"""Incremental Chroma sync and the embedding cost guard (fake embeddings, temp folder)."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from ingestion.indexer import BudgetExceededError, ChromaIndexer


def doc(i: int, tokens: int = 100) -> Document:
    return Document(page_content=f"chunk {i}", id=f"id-{i}",
                    metadata={"policy_id": "HR-999", "status": "Current", "token_count": tokens})


@pytest.fixture
def indexer(settings, tmp_path):
    s = settings.model_copy(update={"chroma_dir": tmp_path / "chroma", "chroma_collection": "test"})
    return ChromaIndexer(s, DeterministicFakeEmbedding(size=16))


def test_sync_only_embeds_what_changed(indexer):
    docs = [doc(i) for i in range(5)]
    first = indexer.sync(docs)
    assert (first.new_chunks, first.deleted_chunks) == (5, 0)

    second = indexer.sync(docs)                    # nothing changed
    assert (second.new_chunks, second.unchanged_chunks) == (0, 5)

    third = indexer.sync(docs[1:] + [doc(99)])     # one removed, one added
    assert (third.new_chunks, third.deleted_chunks) == (1, 1)
    assert indexer.existing_ids() == {"id-1", "id-2", "id-3", "id-4", "id-99"}


def test_dry_run_writes_nothing(indexer):
    report = indexer.sync([doc(1)], dry_run=True)
    assert report.new_chunks == 1
    assert indexer.existing_ids() == set()


def test_budget_guard_refuses_expensive_runs(indexer):
    # 10 chunks x 1M tokens at $0.02/M = $0.20, above the $0.05 default limit
    with pytest.raises(BudgetExceededError):
        indexer.sync([doc(i, tokens=1_000_000) for i in range(10)])
    assert indexer.existing_ids() == set()        # nothing was embedded
