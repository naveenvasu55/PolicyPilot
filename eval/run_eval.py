"""
End-to-end evaluation of the whole graph with LangSmith.

What it does:
    1. Uploads data/eval/golden_qa.json to LangSmith as a DATASET (once).
    2. Runs every question through the real graph (the TARGET).
    3. Scores each run with the evaluators (evaluators.py).
    4. Saves it all as an EXPERIMENT in LangSmith, and prints a summary table.

Each experiment is tagged with the prompt version and model. Change a prompt,
run again, and LangSmith's "Compare experiments" view shows exactly which
questions got better or worse. That comparison is your resume evidence.

Run from the project root:
    python -m eval.run_eval --limit 5                 # small trial first (recommended)
    python -m eval.run_eval                           # all 50 questions
    python -m eval.run_eval --categories paraphrase footnote
    python -m eval.run_eval --local --limit 5         # no LangSmith account needed
    python -m eval.run_eval --no-faithfulness         # 1 judge call per question instead of 2
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langsmith import Client, evaluate, tracing_context
from langsmith.schemas import Example

from core.settings import Settings, get_settings
from core.tracing import configure_tracing, run_config
from graph import build_graph
from graph.llm import build_llm
from graph.nodes import format_sources
from graph.prompts import PROMPT_VERSION

from .evaluators import RULE_EVALUATORS, make_llm_judges

log = logging.getLogger("eval.e2e")

# Fixed namespace -> the same golden question always gets the same example ID
_NAMESPACE = uuid.UUID("6f1c7a52-3d0e-4b8a-9a54-0c5e2f1b7d10")
GRAPH_CALLS_PER_QUESTION = 4   # route, grade, generate, check (normal path)
METRICS = ["correctness", "faithfulness", "abstention", "citation_precision", "citation_recall"]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def to_example_fields(qa: dict) -> dict:
    """Golden Q&A -> the inputs/outputs/metadata shape LangSmith stores."""
    return {
        "inputs": {"question": qa["question"]},
        "outputs": {"answer": qa["expected_answer"], "source_policy_ids": qa["source_policy_ids"],
                    "answerable": qa["answerable"]},
        "metadata": {"qa_id": qa["qa_id"], "category": qa["category"]},
    }


def local_examples(golden: list[dict]) -> list[Example]:
    """Examples built in memory, for --local runs (nothing uploaded)."""
    dataset_id = uuid.uuid5(_NAMESPACE, "local-dataset")
    return [Example(id=uuid.uuid5(_NAMESPACE, qa["qa_id"]), dataset_id=dataset_id,
                    created_at=datetime.now(timezone.utc), **to_example_fields(qa))
            for qa in golden]


def sync_dataset(client: Client, name: str, golden: list[dict], recreate: bool) -> None:
    """Create the LangSmith dataset once; reuse it on later runs."""
    if recreate and client.has_dataset(dataset_name=name):
        client.delete_dataset(dataset_name=name)
        log.warning("Deleted dataset '%s' (--recreate-dataset)", name)
    if client.has_dataset(dataset_name=name):
        count = sum(1 for _ in client.list_examples(dataset_name=name))
        if count != len(golden):
            log.warning("Dataset '%s' has %d examples but golden_qa.json has %d. "
                        "Use --recreate-dataset to re-upload.", name, count, len(golden))
        return
    dataset = client.create_dataset(name, description="PolicyPilot golden Q&A (synthetic, fictional company)")
    client.create_examples(
        dataset_id=dataset.id,
        examples=[{"id": uuid.uuid5(_NAMESPACE, qa["qa_id"]), **to_example_fields(qa)}
                  for qa in golden],
    )
    log.info("Uploaded %d examples to dataset '%s'", len(golden), name)


def remote_examples(client: Client, name: str, qa_ids: set[str]) -> list[Example]:
    return [e for e in client.list_examples(dataset_name=name) if e.metadata.get("qa_id") in qa_ids]


# ---------------------------------------------------------------------------
# Target: run ONE question through the graph
# ---------------------------------------------------------------------------
def make_target(graph, settings: Settings, trace: bool = True):
    def target(inputs: dict) -> dict:
        thread_id = str(uuid.uuid4())     # fresh conversation per question: no memory leakage
        # evaluate() turns tracing on inside its worker threads, so for --local
        # we switch it off again here, around the graph run itself.
        with tracing_context(enabled=trace), get_usage_metadata_callback() as usage:
            state = graph.invoke({"messages": [HumanMessage(inputs["question"])]},
                                 run_config(settings, thread_id, source="eval"))
        totals = usage.usage_metadata.values()
        return {
            "answer": state["answer"],
            "outcome": state["outcome"],
            "cited_policy_ids": sorted({c["policy_id"] for c in state.get("citations", [])}),
            "context": format_sources(state.get("documents", [])),
            "tokens_in": sum(u.get("input_tokens", 0) for u in totals),
            "tokens_out": sum(u.get("output_tokens", 0) for u in totals),
        }
    return target


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarise(results) -> dict[str, Any]:
    """Average every metric overall and per category (None scores are skipped)."""
    per_cat: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    tokens: list[int] = []
    rows = []
    for row in results:
        cat = row["example"].metadata["category"]
        scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
        for key in METRICS:
            if scores.get(key) is not None:
                per_cat[cat][key].append(scores[key])
                per_cat["OVERALL"][key].append(scores[key])
        tokens.append(int(scores.get("total_tokens") or 0))
        rows.append({"qa_id": row["example"].metadata["qa_id"], "category": cat,
                     "question": row["example"].inputs["question"],
                     "answer": row["run"].outputs.get("answer") if row["run"].outputs else None,
                     "outcome": row["run"].outputs.get("outcome") if row["run"].outputs else "error",
                     "scores": scores})
    table = {cat: {k: (mean(v) if v else None) for k, v in metrics.items()}
             for cat, metrics in per_cat.items()}
    return {"table": table, "avg_tokens_per_question": mean(tokens) if tokens else 0, "rows": rows}


def print_summary(summary: dict) -> None:
    header = f"{'category':26}" + "".join(f"{m[:12]:>13}" for m in METRICS)
    print("\n" + header + "\n" + "-" * len(header))
    for cat in sorted(summary["table"], key=lambda c: (c == "OVERALL", c)):
        cells = "".join(
            f"{summary['table'][cat].get(m):>13.0%}" if summary["table"][cat].get(m) is not None
            else f"{'-':>13}" for m in METRICS)
        print(f"{cat:26}{cells}")
    print(f"\nAverage graph tokens per question: {summary['avg_tokens_per_question']:.0f}")
    failed = [r for r in summary["rows"] if r["scores"].get("correctness") == 0]
    if failed:
        print("\nIncorrect answers:")
        for r in failed:
            print(f"  {r['qa_id']} [{r['category']}] {r['question']}\n      -> {r['outcome']}: {(r['answer'] or '')[:150]}")


# ---------------------------------------------------------------------------
def run_experiment(settings: Settings, golden: list[dict], *, local: bool,
                   full_golden: list[dict] | None = None,
                   graph=None, judge_llm: BaseChatModel | None = None,
                   include_faithfulness: bool = True, recreate_dataset: bool = False,
                   experiment_prefix: str | None = None) -> dict:
    """
    Run the experiment on `golden` (the selected questions).
    `full_golden` is the WHOLE golden set: the LangSmith dataset always holds
    all of it, even when --limit/--categories pick a subset to run.
    graph/judge_llm can be injected (tests use fakes).
    """
    graph = graph or build_graph(settings)
    judge_llm = judge_llm or build_llm(
        settings.model_copy(update={"llm_model": settings.judge_model or settings.llm_model}))

    if local:
        examples, client = local_examples(golden), None
    else:
        client = Client()
        sync_dataset(client, settings.eval_dataset_name, full_golden or golden, recreate_dataset)
        examples = remote_examples(client, settings.eval_dataset_name, {q["qa_id"] for q in golden})

    # In --local mode, tracing_context(enabled=False) makes sure NOTHING is sent
    # to LangSmith: upload_runs=False alone still traces the evaluator calls.
    with tracing_context(enabled=not local):
        results = evaluate(
            make_target(graph, settings, trace=not local),
            data=examples,
            evaluators=[*RULE_EVALUATORS, *make_llm_judges(judge_llm, include_faithfulness)],
            experiment_prefix=experiment_prefix or f"policypilot-{PROMPT_VERSION}",
            metadata={"prompt_version": PROMPT_VERSION, "llm_model": settings.llm_model,
                      "judge_model": settings.judge_model or settings.llm_model,
                      "retrieval_k": settings.retrieval_k, "questions": len(examples)},
            max_concurrency=settings.eval_max_concurrency,
            client=client,
            upload_runs=not local,
            disable_evaluator_tracing=local,
        )
        summary = summarise(results)   # iterating results must happen inside the context too
    summary["experiment"] = None if local else results.experiment_name
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PolicyPilot end to end with LangSmith.")
    parser.add_argument("--limit", type=int, help="Only the first N questions (after filtering).")
    parser.add_argument("--categories", nargs="+", help="Only these golden categories.")
    parser.add_argument("--local", action="store_true", help="Run without uploading to LangSmith.")
    parser.add_argument("--no-faithfulness", action="store_true", help="Skip the faithfulness judge.")
    parser.add_argument("--recreate-dataset", action="store_true", help="Re-upload golden_qa.json.")
    parser.add_argument("--yes", action="store_true", help="Skip the cost confirmation prompt.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "openai", "langsmith", "graph.nodes", "retrieval"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = get_settings()
    if args.local:
        settings = settings.model_copy(update={"langsmith_tracing": False})
    elif settings.langsmith_api_key is None:
        log.error("LANGSMITH_API_KEY is not set. Add it to .env, or use --local.")
        return 1
    configure_tracing(settings)

    full_golden = json.loads(settings.golden_path.read_text(encoding="utf-8"))
    golden = full_golden
    if args.categories:
        golden = [q for q in golden if q["category"] in args.categories]
    golden = golden[: args.limit] if args.limit else golden
    if not golden:
        log.error("No questions selected.")
        return 1

    # --- Cost guard: show what will happen before spending anything ---
    judges = 1 if args.no_faithfulness else 2
    calls = len(golden) * (GRAPH_CALLS_PER_QUESTION + judges)
    print(f"\nAbout to evaluate {len(golden)} questions with {settings.llm_model}: "
          f"about {calls} LLM calls ({GRAPH_CALLS_PER_QUESTION} graph + {judges} judge per question, "
          f"more if the graph rewrites or retries).")
    print("Tip: run with --limit 5 first and check the tokens per question.")
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return 0

    started = time.perf_counter()
    summary = run_experiment(settings, golden, local=args.local, full_golden=full_golden,
                             include_faithfulness=not args.no_faithfulness,
                             recreate_dataset=args.recreate_dataset)
    print_summary(summary)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = settings.golden_path.parent / f"e2e_report_{stamp}.json"
    out.write_text(json.dumps({"prompt_version": PROMPT_VERSION, "llm_model": settings.llm_model,
                               "experiment": summary["experiment"], **summary}, indent=2, default=str),
                   encoding="utf-8")
    log.info("Finished in %.0fs. Report saved to %s", time.perf_counter() - started, out)
    if summary["experiment"]:
        log.info("Open LangSmith > Datasets & Experiments > %s > experiment '%s'",
                 settings.eval_dataset_name, summary["experiment"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
