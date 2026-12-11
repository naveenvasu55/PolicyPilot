"""
Hybrid retriever: BM25 (keywords) + Chroma (meaning), merged with
Reciprocal Rank Fusion (RRF).

How RRF works:
    Each retriever returns a ranked list. A chunk's fused score is
        sum over retrievers of   weight / (rrf_k + rank)
    So a chunk ranked #1 by BM25 and #3 by vectors beats one ranked #1 by
    only one of them. RRF uses RANKS, not raw scores, which matters because
    BM25 scores (0-30+) and cosine distances (0-2) are on different scales and
    cannot be added directly. rrf_k=60 is the value from the original paper
    (Cormack et al., 2009) and works well without tuning.

Cost: one embedding call per question (~20 tokens, about $0.0000004).
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from .bm25 import BM25PolicyRetriever
from .filters import chroma_filter, resolve_include_superseded


@dataclass
class RetrievedChunk:
    """A result plus where it came from: handy for debugging and evaluation."""
    doc: Document
    score: float                 # fused RRF score (higher = better)
    bm25_rank: int | None        # 1-based rank in BM25 results, None if absent
    vector_rank: int | None      # 1-based rank in vector results, None if absent


class HybridRetriever(BaseRetriever):
    bm25: BM25PolicyRetriever
    vector_store: Chroma | None = None   # None = keyword-only (no API key needed)
    k: int = 6                  # final number of chunks returned
    candidates: int = 20         # how many each retriever returns before fusion
    rrf_k: int = 60
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # ------------------------------------------------------------------
    def vector_search(self, query: str, k: int, include_superseded: bool) -> list[Document]:
        """Semantic search in Chroma; the status filter runs inside Chroma."""
        if self.vector_store is None:
            raise RuntimeError("Vector search needs Chroma + embeddings. "
                               "Build the retriever with with_vectors=True.")
        return self.vector_store.similarity_search(
            query, k=k, filter=chroma_filter(include_superseded))

    def retrieve(self, query: str, k: int | None = None,
                 include_superseded: bool | None = None,
                 mode: str = "hybrid") -> list[RetrievedChunk]:
        """
        mode = "hybrid" | "bm25" | "vector". The single-retriever modes exist
        so the evaluation can show how much hybrid actually helps.
        """
        include = resolve_include_superseded(query, include_superseded)
        k = k or self.k
        if mode == "hybrid" and self.vector_store is None:
            mode = "bm25"   # keyword-only retriever (built with with_vectors=False)

        bm25_docs = ([d for d, _ in self.bm25.search(query, self.candidates, include)]
                     if mode in ("hybrid", "bm25") else [])
        vector_docs = (self.vector_search(query, self.candidates, include)
                       if mode in ("hybrid", "vector") else [])

        # --- Reciprocal Rank Fusion ---
        fused: dict[str, RetrievedChunk] = {}
        for docs, weight, field in ((bm25_docs, self.bm25_weight, "bm25_rank"),
                                    (vector_docs, self.vector_weight, "vector_rank")):
            for rank, doc in enumerate(docs, start=1):
                item = fused.setdefault(doc.id, RetrievedChunk(doc, 0.0, None, None))
                item.score += weight / (self.rrf_k + rank)
                setattr(item, field, rank)

        return sorted(fused.values(), key=lambda c: c.score, reverse=True)[:k]

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        """LangChain entry point: retriever.invoke("question") -> list[Document]."""
        results = []
        for item in self.retrieve(query):
            # Copy the document so we never modify the shared BM25 copy
            meta = {**item.doc.metadata, "rrf_score": round(item.score, 5),
                    "bm25_rank": item.bm25_rank or 0, "vector_rank": item.vector_rank or 0}
            results.append(Document(page_content=item.doc.page_content, metadata=meta, id=item.doc.id))
        return results
