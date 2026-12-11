"""Hybrid retrieval (BM25 + Chroma vectors) with version-aware filtering."""

from .factory import build_retriever
from .hybrid import HybridRetriever, RetrievedChunk

__all__ = ["build_retriever", "HybridRetriever", "RetrievedChunk"]
