"""
One function that builds the ready-to-use retriever from settings.

Every later step (LangGraph nodes, the LangServe API, evaluation) calls
build_retriever() instead of wiring BM25 + Chroma + embeddings itself.
"""

from __future__ import annotations

import logging

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from core.settings import Settings, get_settings
from ingestion.indexer import build_embeddings

from .bm25 import BM25PolicyRetriever, load_chunks
from .hybrid import HybridRetriever

log = logging.getLogger(__name__)


def build_retriever(settings: Settings | None = None,
                    embeddings: Embeddings | None = None,
                    with_vectors: bool = True) -> HybridRetriever:
    """
    with_vectors=False gives a keyword-only retriever: no API key, no cost.
    Useful for quick tests.

    `embeddings` can be injected for tests. Otherwise we use OpenAI
    text-embedding-3-small: the SAME model used at ingestion. Using a
    different model for questions than for chunks would silently break search.
    """
    settings = settings or get_settings()
    docs = load_chunks(settings.chunks_path)

    vector_store = None
    if with_vectors:
        vector_store = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=embeddings or build_embeddings(settings),
            persist_directory=str(settings.chroma_dir),
        )
        stored = len(vector_store.get(include=[])["ids"])
        if stored != len(docs):
            # chunks.jsonl and Chroma come from the same ingestion run; a mismatch
            # means ingestion was interrupted or only the dry run was done.
            log.warning("Chroma has %d vectors but chunks.jsonl has %d chunks. "
                        "Run `python -m ingestion.run` to sync.", stored, len(docs))
        log.info("Retriever ready: %d chunks (BM25) / %d vectors (Chroma)", len(docs), stored)
    else:
        log.info("Retriever ready: %d chunks (BM25 only)", len(docs))

    return HybridRetriever(
        bm25=BM25PolicyRetriever(docs=docs, k=settings.retrieval_candidates),
        vector_store=vector_store,
        k=settings.retrieval_k,
        candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        bm25_weight=settings.bm25_weight,
        vector_weight=settings.vector_weight,
    )
