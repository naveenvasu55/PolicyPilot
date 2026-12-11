"""
Command-line entry point for ingestion.

Run from the project root:
    python -m ingestion.run --dry-run   # load + chunk + cost estimate, NO OpenAI calls
    python -m ingestion.run             # embed new chunks and save them to Chroma
    python -m ingestion.run --reset     # wipe the collection and rebuild it

Pipeline:
    PDF --load--> elements --parse--> sections --chunk--> chunks
        --save--> data/processed/chunks.jsonl   (used later for BM25 keyword search)
        --check-> every policy in the manifest has chunks
        --sync--> Chroma vectors in data/chroma/
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

from langchain_core.documents import Document

from core.settings import get_settings

from .chunker import SectionChunker
from .indexer import BudgetExceededError, ChromaIndexer, build_embeddings
from .loader import load_pdf_elements
from .parser import load_manifest, parse_sections

log = logging.getLogger("ingestion")


def save_chunks(chunks: list[Document], path: Path) -> None:
    """One JSON object per line. Easy to inspect, and the BM25 retriever reads it later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"id": c.id, "text": c.page_content, "metadata": c.metadata}) + "\n")


def check_coverage(chunks: list[Document], manifest: dict) -> bool:
    """Quality gate: every policy listed in the manifest must have at least one chunk."""
    found = {(c.metadata["policy_id"], c.metadata["version"]) for c in chunks}
    missing = sorted(set(manifest) - found)
    for policy_id, version in missing:
        log.error("No chunks for %s v%s", policy_id, version)
    return not missing


def log_stats(chunks: list[Document]) -> None:
    tokens = [c.metadata["token_count"] for c in chunks]
    log.info("Chunk tokens: min %d | median %d | max %d | total %d | chunks with tables: %d",
             min(tokens), statistics.median(tokens), max(tokens), sum(tokens),
             sum(c.metadata["has_table"] for c in chunks))


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest the policy PDF into Chroma.")
    parser.add_argument("--dry-run", action="store_true", help="Do everything except call OpenAI.")
    parser.add_argument("--reset", action="store_true", help="Clear the Chroma collection first.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # The OpenAI/HTTP libraries log every request at INFO; keep the output readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = get_settings()
    started = time.perf_counter()

    # 1. Load -> 2. Parse -> 3. Chunk
    elements = load_pdf_elements(settings.pdf_path)
    units = parse_sections(elements)
    manifest = load_manifest(settings.manifest_path)
    chunker = SectionChunker(settings.chunk_max_tokens, settings.chunk_overlap_tokens,
                             settings.tokenizer_encoding, source=settings.pdf_path.name)
    chunks = chunker.chunk(units, manifest)
    log_stats(chunks)

    save_chunks(chunks, settings.chunks_path)
    log.info("Saved chunks to %s", settings.chunks_path)

    # Quality gate: stop before spending money if parsing missed a policy
    if not check_coverage(chunks, manifest):
        log.error("Coverage check failed; not indexing.")
        return 1

    # 4. Embed + store (only new chunks cost money)
    try:
        embeddings = None if args.dry_run else build_embeddings(settings)
        indexer = ChromaIndexer(settings, embeddings)
        if args.reset and not args.dry_run:
            indexer.reset()
        indexer.sync(chunks, dry_run=args.dry_run)
    except (BudgetExceededError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1

    log.info("Ingestion finished in %.1fs", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
