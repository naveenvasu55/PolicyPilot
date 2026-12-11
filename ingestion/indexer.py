"""
Step 4 of ingestion: embed chunks and store them in Chroma.

Incremental sync (why re-running costs $0):
    Each chunk has an ID made from a hash of its content (chunker.py).
    Before embedding, we ask Chroma which IDs it already has:
        new IDs      -> embed + add       (the only part that costs money)
        known IDs    -> skip              (content unchanged, already embedded)
        missing IDs  -> delete            (chunk removed or changed in the PDF)
    So the first run embeds everything (well under 1 cent), and every later
    run only pays for what actually changed. This is the same idea as
    LangChain's Indexing API (RecordManager), done directly against Chroma.

Cost guard:
    We count tokens BEFORE calling OpenAI and refuse to run if the estimated
    cost is above MAX_EMBEDDING_COST_USD. Protects your small credit balance
    from a config mistake (e.g. pointing at a 50,000-page folder).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core.settings import Settings

log = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when the estimated embedding cost is above the configured limit."""


@dataclass
class SyncReport:
    total_chunks: int
    new_chunks: int
    unchanged_chunks: int
    deleted_chunks: int
    new_tokens: int
    estimated_cost_usd: float
    dry_run: bool


def build_embeddings(settings: Settings) -> Embeddings:
    """Create the OpenAI embedding client (imported here so dry runs need no key)."""
    from langchain_openai import OpenAIEmbeddings

    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        max_retries=5,          # retries with backoff on rate limits / network errors
        chunk_size=settings.embed_batch_size,   # texts per API request
    )


class ChromaIndexer:
    def __init__(self, settings: Settings, embeddings: Embeddings | None = None) -> None:
        """
        `embeddings` can be injected (e.g. a fake one in tests). When it is
        None we only read from Chroma, which is enough for a dry run.
        """
        self.settings = settings
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=embeddings,
            persist_directory=str(settings.chroma_dir),     # saved to disk
            collection_metadata={"hnsw:space": "cosine"},  # cosine similarity for OpenAI vectors
        )

    def existing_ids(self) -> set[str]:
        return set(self.store.get(include=[])["ids"])

    def reset(self) -> None:
        """Delete every vector in the collection (used by --reset)."""
        ids = list(self.existing_ids())
        if ids:
            self.store.delete(ids=ids)
        log.warning("Collection '%s' cleared (%d vectors removed)", self.settings.chroma_collection, len(ids))

    def sync(self, chunks: list[Document], dry_run: bool = False) -> SyncReport:
        existing = self.existing_ids()
        current_ids = {c.id for c in chunks}
        new = [c for c in chunks if c.id not in existing]
        stale = sorted(existing - current_ids)

        new_tokens = sum(c.metadata["token_count"] for c in new)
        cost = new_tokens / 1_000_000 * self.settings.embedding_price_per_million_usd
        report = SyncReport(len(chunks), len(new), len(chunks) - len(new), len(stale),
                            new_tokens, cost, dry_run)
        log.info("Sync plan: %d new, %d unchanged, %d to delete | %d tokens to embed, est. $%.5f",
                 report.new_chunks, report.unchanged_chunks, report.deleted_chunks, new_tokens, cost)

        if dry_run:
            log.info("Dry run: nothing embedded or written to Chroma.")
            return report

        if cost > self.settings.max_embedding_cost_usd:
            raise BudgetExceededError(
                f"Estimated cost ${cost:.4f} is above MAX_EMBEDDING_COST_USD="
                f"${self.settings.max_embedding_cost_usd}. Raise the limit in .env if this is expected.")

        # Delete stale chunks first so the store never holds old + new versions
        if stale:
            self.store.delete(ids=stale)

        # Embed + insert in batches so progress is visible and a failure
        # part-way only loses one batch (the rest is already saved).
        size = self.settings.embed_batch_size
        for start in range(0, len(new), size):
            batch = new[start:start + size]
            self.store.add_documents(batch, ids=[c.id for c in batch])
            log.info("Embedded %d / %d new chunks", min(start + size, len(new)), len(new))

        return report
