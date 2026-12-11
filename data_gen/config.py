"""
Settings for the document generator.

All "knobs" live here so you never have to hunt through the code to change
the company name, the random seed or where files are written.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Project root = the folder that contains data_gen/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class GeneratorConfig:
    # Same seed -> exactly the same document every run. This matters: your
    # evaluation answers (golden_qa.json) must always match the PDF.
    seed: int = 42

    # The company is fictional on purpose. Never use a real company name.
    company_name: str = "Halcyon Freight & Logistics Ltd."
    document_title: str = "Corporate Policy and Procedures Compendium"
    edition: str = "December 2026 Edition"

    # Size controls. With the defaults the PDF comes out at about 500 pages.
    policies_per_domain: int = 12          # max 12 (topics available per domain)
    rules_per_policy: tuple[int, int] = (9, 13)   # min/max numbered rules
    table_fact_questions: int = 25         # auto-made eval questions from tables

    # Output locations
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"    # documents go here
    eval_dir: Path = PROJECT_ROOT / "data" / "eval"  # golden Q&A goes here
    pdf_filename: str = "halcyon_policy_compendium.pdf"
    manifest_filename: str = "corpus_manifest.json"
    golden_filename: str = "golden_qa.json"

    @property
    def pdf_path(self) -> Path:
        return self.raw_dir / self.pdf_filename

    @property
    def manifest_path(self) -> Path:
        return self.raw_dir / self.manifest_filename

    @property
    def golden_path(self) -> Path:
        return self.eval_dir / self.golden_filename
