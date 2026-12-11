"""
Retrieval behaviour plus a QUALITY GATE: if a change makes keyword retrieval
on the golden questions worse than the thresholds, CI fails.

The gate uses BM25 only (free, deterministic, no API key). Vector and hybrid
scores need real embeddings; run `python -m eval.retrieval_eval` for those.
"""

from collections import defaultdict
from statistics import mean

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from eval.retrieval_eval import evaluate_question, summarise
from retrieval import build_retriever

# Current BM25 results: hit 96%, full 94%, MRR 0.90. Thresholds leave a small margin.
GATE = {"hit": 0.92, "full": 0.90, "mrr": 0.85}


def test_current_version_wins_over_superseded(bm25_retriever):
    results = bm25_retriever.retrieve("What is the minimum password length?", mode="bm25")
    versions = {(r.doc.metadata["policy_id"], r.doc.metadata["version"]) for r in results}
    assert ("ITS-013", "3.0") in versions
    assert ("ITS-013", "2.0") not in versions


def test_history_question_can_see_superseded(bm25_retriever):
    results = bm25_retriever.retrieve("What did version 2.0 of the password standard require?", mode="bm25")
    assert any(r.doc.metadata["status"] == "Superseded" for r in results)


def test_exact_identifier_is_found(bm25_retriever):
    results = bm25_retriever.retrieve("PRC-013 approval matrix", mode="bm25")
    assert results[0].doc.metadata["policy_id"] == "PRC-013"


def test_hybrid_fuses_both_retrievers(settings, chroma_copy):
    """Real vectors from the copied store, fake query embedding: checks the plumbing, not quality."""
    s = settings.model_copy(update={"chroma_dir": chroma_copy})
    retriever = build_retriever(s, embeddings=DeterministicFakeEmbedding(size=1536))
    results = retriever.retrieve("What is the minimum password length?", mode="hybrid")
    assert len(results) == settings.retrieval_k
    assert any(r.bm25_rank for r in results) and any(r.vector_rank for r in results)
    assert all(r.doc.metadata["status"] != "Superseded" for r in results)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


@pytest.mark.quality
def test_bm25_quality_gate(bm25_retriever, golden, settings):
    rows = [evaluate_question(bm25_retriever, qa, "bm25", settings.retrieval_k)
            for qa in golden if qa["answerable"]]
    overall = summarise(rows)
    print(f"\nBM25 gate: hit={overall['hit']:.0%} full={overall['full']:.0%} "
          f"mrr={overall['mrr']:.2f} leak={overall['leak']:.0%}")

    assert overall["leak"] == 0, "a superseded policy was retrieved for a normal question"
    for metric, minimum in GATE.items():
        assert overall[metric] >= minimum, f"{metric} {overall[metric]:.2f} fell below {minimum}"

    by_category = defaultdict(list)
    for r in rows:
        by_category[r["category"]].append(r["hit"])
    # The planted traps must always be retrieved
    for category in ("version_conflict", "table_lookup", "footnote", "cross_document_conflict", "multi_hop"):
        assert mean(by_category[category]) == 1.0, f"{category} retrieval regressed"
