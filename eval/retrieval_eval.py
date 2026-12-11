"""
Retrieval evaluation: does the right policy show up in the top-k chunks?

Why test retrieval on its own, before any LLM:
    If the right chunk is not retrieved, no prompt can fix the answer.
    Measuring retrieval first is cheap (no LLM calls) and tells you
    whether a bad answer later is a retrieval problem or a generation problem.

Metrics (answerable golden questions only):
    hit@k        at least one expected policy is in the top k
    full@k       ALL expected policies are in the top k (matters when the
                 answer needs two documents, e.g. TRV-014 + FIN-013)
    MRR          mean reciprocal rank: 1.0 if the first result is right,
                 0.5 if second ... rewards putting the answer near the top
    leak         % of questions where a SUPERSEDED chunk got into the top k
                 (should be 0: that is what the version filter is for)

Run from the project root:
    python -m eval.retrieval_eval --modes bm25           # free, no API key
    python -m eval.retrieval_eval                        # bm25, vector, hybrid
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from statistics import mean

from core.settings import get_settings
from retrieval import build_retriever

log = logging.getLogger("eval.retrieval")


def evaluate_question(retriever, qa: dict, mode: str, k: int) -> dict:
    results = retriever.retrieve(qa["question"], k=k, mode=mode)
    ids = [r.doc.metadata["policy_id"] for r in results]
    expected = set(qa["source_policy_ids"])

    first_rank = next((i for i, pid in enumerate(ids, start=1) if pid in expected), None)
    return {
        "qa_id": qa["qa_id"],
        "category": qa["category"],
        "question": qa["question"],
        "expected": sorted(expected),
        "retrieved": [f"{r.doc.metadata['policy_id']} v{r.doc.metadata['version']} "
                      f"s{r.doc.metadata['section_number']}" for r in results],
        "hit": first_rank is not None,
        "full": expected.issubset(ids),
        "rr": 1 / first_rank if first_rank else 0.0,
        "leak": any(r.doc.metadata.get("status") == "Superseded" for r in results),
    }


def summarise(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "hit": mean(r["hit"] for r in rows),
        "full": mean(r["full"] for r in rows),
        "mrr": mean(r["rr"] for r in rows),
        "leak": mean(r["leak"] for r in rows),
    }


def print_table(title: str, summaries: dict[str, dict]) -> None:
    print(f"\n{title}")
    print(f"{'':26}{'n':>4}{'hit@k':>8}{'full@k':>8}{'MRR':>7}{'leak':>7}")
    for name, s in summaries.items():
        print(f"{name:26}{s['n']:>4}{s['hit']:>8.0%}{s['full']:>8.0%}{s['mrr']:>7.2f}{s['leak']:>7.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval against golden questions.")
    parser.add_argument("--modes", nargs="+", default=["bm25", "vector", "hybrid"],
                        choices=["bm25", "vector", "hybrid"])
    parser.add_argument("--k", type=int, default=None, help="Top-k (default RETRIEVAL_K).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = get_settings()
    k = args.k or settings.retrieval_k
    needs_vectors = any(m in ("vector", "hybrid") for m in args.modes)
    retriever = build_retriever(settings, with_vectors=needs_vectors)

    golden = json.loads(settings.golden_path.read_text(encoding="utf-8"))
    answerable = [q for q in golden if q["answerable"]]
    log.info("Evaluating %d answerable golden questions at k=%d", len(answerable), k)

    report = {"k": k, "modes": {}}
    overall = {}
    for mode in args.modes:
        rows = [evaluate_question(retriever, qa, mode, k) for qa in answerable]
        by_cat = defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r)
        cat_summary = {cat: summarise(rs) for cat, rs in sorted(by_cat.items())}
        overall[mode] = summarise(rows)
        print_table(f"=== {mode.upper()} (k={k}) by category ===", cat_summary)
        report["modes"][mode] = {"overall": overall[mode], "by_category": cat_summary,
                                 "misses": [r for r in rows if not r["full"]]}

    print_table(f"=== OVERALL (k={k}) ===", overall)

    # Show what went wrong for the last mode evaluated (usually hybrid)
    last = args.modes[-1]
    misses = report["modes"][last]["misses"]
    if misses:
        print(f"\nQuestions where {last} missed an expected policy:")
        for m in misses:
            print(f"  {m['qa_id']} [{m['category']}] {m['question']}")
            print(f"      expected {m['expected']} | got {m['retrieved'][:4]}")

    out = settings.golden_path.parent / "retrieval_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Full report saved to %s", out)


if __name__ == "__main__":
    main()
