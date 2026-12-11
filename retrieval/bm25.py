"""
BM25 keyword retriever.

What BM25 is:
    The classic search-engine scoring (used by Elasticsearch/OpenSearch).
    A chunk scores high when it contains the query's words, especially RARE
    words. No embeddings, no API calls, no cost.

Why we need it next to vector search:
    Embeddings capture meaning, but are weak on exact tokens. A question
    about "HR-013", "G5", "FC-2025-07" or "Halcyon Freight B.V." needs those
    exact strings to match. BM25 is great at that, and bad at synonyms
    ("time off" vs "leave"), which is exactly where vectors are strong.
    Combining the two (hybrid.py) gets the best of both.

Implemented as a LangChain BaseRetriever, so it plugs into chains/graphs
with .invoke(query) and shows up in LangSmith traces.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Okapi

from .filters import is_allowed, resolve_include_superseded

# Very common words carry no signal for ranking.
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its me my of on or "
    "our should the that this to was we what when where which who will with you your".split()
)

# Keep IDs like "hr-013", "fc-2025-07", "g5" and numbers like "50,000" together.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.,][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    # "50,000" -> "50000" so it matches however it was written
    return [t.replace(",", "") for t in tokens if t not in STOPWORDS]


def load_chunks(path: Path) -> list[Document]:
    """Read data/processed/chunks.jsonl written by ingestion."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m ingestion.run` first.")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [Document(page_content=r["text"], metadata=r["metadata"], id=r["id"]) for r in rows]


class BM25PolicyRetriever(BaseRetriever):
    """BM25 over all chunks, with the superseded-version filter."""

    docs: list[Document]
    k: int = 20
    model_config = ConfigDict(arbitrary_types_allowed=True)

    _index: BM25Okapi = PrivateAttr()

    def model_post_init(self, __context) -> None:
        # Build the index once at start-up (~1 s for 1,600 chunks, held in memory)
        self._index = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def search(self, query: str, k: int | None = None,
               include_superseded: bool | None = None) -> list[tuple[Document, float]]:
        """Top-k (document, score) pairs, best first."""
        include = resolve_include_superseded(query, include_superseded)
        scores = self._index.get_scores(tokenize(query))
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked:
            if scores[i] <= 0:
                break                       # no query word matched at all
            if is_allowed(self.docs[i].metadata, include):
                results.append((self.docs[i], float(scores[i])))
                if len(results) == (k or self.k):
                    break
        return results

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [doc for doc, _ in self.search(query)]
