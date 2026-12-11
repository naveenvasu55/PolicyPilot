"""
Chat with PolicyPilot in the terminal.

Run from the project root:
    python -m graph.cli "What is the minimum password length?"   # one question
    python -m graph.cli                                          # interactive chat (memory on)
    python -m graph.cli --show-graph                             # print the graph as Mermaid

After every answer it prints the path the graph took, the citations and
the tokens used, so you can see exactly what each question cost.
"""

from __future__ import annotations

import argparse
import logging
import uuid

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from core.settings import Settings, get_settings
from core.tracing import configure_tracing, run_config

from .builder import build_graph


def ask(graph, question: str, thread_id: str, settings: Settings) -> None:
    # thread_id for memory + tags/metadata that show up in LangSmith traces
    config = run_config(settings, thread_id, source="cli")
    path: list[str] = []

    # get_usage_metadata_callback adds up tokens from every LLM call in the run
    with get_usage_metadata_callback() as usage_cb:
        # stream_mode="updates" yields {node_name: changes} after each node,
        # which lets us print the route the graph took
        for update in graph.stream({"messages": [HumanMessage(question)]}, config,
                                   stream_mode="updates"):
            path.extend(update.keys())
    state = graph.get_state(config).values

    print(f"\n{state['answer']}\n")
    for c in state.get("citations", []):
        print(f"  [{c['ref']}] {c['policy_id']} {c['policy_title']} v{c['version']} ({c['status']}), "
              f"section {c['section']}, page {c['pages']}")
    print(f"\n  path: {' -> '.join(path)} | outcome: {state['outcome']}")

    tokens_in = sum(u.get("input_tokens", 0) for u in usage_cb.usage_metadata.values())
    tokens_out = sum(u.get("output_tokens", 0) for u in usage_cb.usage_metadata.values())
    line = f"  tokens: {tokens_in} in / {tokens_out} out"
    if settings.llm_input_price_per_million_usd and settings.llm_output_price_per_million_usd:
        cost = (tokens_in * settings.llm_input_price_per_million_usd
                + tokens_out * settings.llm_output_price_per_million_usd) / 1_000_000
        line += f" | est. ${cost:.5f}"
    print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask PolicyPilot a question.")
    parser.add_argument("question", nargs="?", help="Ask one question and exit.")
    parser.add_argument("--show-graph", action="store_true", help="Print the graph as Mermaid.")
    parser.add_argument("--verbose", action="store_true", help="Log every node's decisions.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = get_settings()
    if configure_tracing(settings):
        print(f"(LangSmith tracing on: project '{settings.langsmith_project}')")
    # InMemorySaver = memory for this terminal session only. The server step
    # will swap in a persistent checkpointer.
    graph = build_graph(settings, checkpointer=InMemorySaver())

    if args.show_graph:
        print(graph.get_graph().draw_mermaid())
        return

    thread_id = str(uuid.uuid4())   # one conversation = one thread
    if args.question:
        ask(graph, args.question, thread_id, settings)
        return

    print("PolicyPilot - ask about company policies. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            ask(graph, question, thread_id, settings)


if __name__ == "__main__":
    main()
