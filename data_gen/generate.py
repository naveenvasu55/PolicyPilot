"""
Command-line entry point for the document generator.

Run from the project root:
    python -m data_gen.generate
    python -m data_gen.generate --seed 7 --policies-per-domain 6   # smaller test PDF

Outputs:
    data/raw/halcyon_policy_compendium.pdf   the ~500-page document
    data/raw/corpus_manifest.json            list of policies + their metadata
    data/eval/golden_qa.json                 evaluation questions with known answers
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from dataclasses import replace

from .config import GeneratorConfig
from .golden_cases import GoldenCasePlanter
from .pdf_renderer import render_pdf
from .policy_builder import PolicyBuilder
from .text_factory import TextFactory

log = logging.getLogger("data_gen")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the synthetic policy compendium PDF.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default from config).")
    parser.add_argument("--policies-per-domain", type=int, default=None,
                        help="Standard policies per domain, 1-12 (default 12).")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    # Start from the defaults and override only what was passed on the command line.
    cfg = GeneratorConfig()
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if args.policies_per_domain is not None:
        cfg = replace(cfg, policies_per_domain=max(1, min(12, args.policies_per_domain)))

    started = time.perf_counter()

    # Step 1: build the content as Python objects
    tf = TextFactory(cfg.seed)
    builder = PolicyBuilder(cfg, tf)
    corpus = builder.build_corpus()
    log.info("Built %d standard policies across %d domains",
             len(corpus.all_policies()), len(corpus.domains))

    # Step 2: plant the hard cases and collect golden Q&A
    golden = GoldenCasePlanter(corpus, builder).plant_all(cfg.table_fact_questions)
    log.info("Planted hard cases; %d golden questions created", len(golden))

    # Step 3: render the PDF (slowest step: ReportLab lays out every page)
    log.info("Rendering PDF to %s ...", cfg.pdf_path)
    pages = render_pdf(corpus, cfg, cfg.pdf_path)
    log.info("PDF written: %d pages", pages)

    # Step 4: save the manifest. Ingestion can use it to check every policy was loaded.
    manifest = {
        "company": cfg.company_name,
        "document": cfg.pdf_filename,
        "seed": cfg.seed,
        "pages": pages,
        "policies": [
            {"policy_id": p.policy_id, "title": p.title, "domain": p.domain_code,
             "version": p.version, "status": p.status, "effective_date": p.effective_date,
             "owner": p.owner}
            for p in corpus.all_policies()
        ],
    }
    cfg.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Step 5: save the golden Q&A for evaluation in LangSmith later
    cfg.golden_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.golden_path.write_text(json.dumps([g.to_dict() for g in golden], indent=2), encoding="utf-8")

    by_category = Counter(g.category for g in golden)
    log.info("Golden questions by category: %s", dict(by_category))
    log.info("Done in %.1fs. Manifest: %s | Golden Q&A: %s",
             time.perf_counter() - started, cfg.manifest_path, cfg.golden_path)


if __name__ == "__main__":
    main()
