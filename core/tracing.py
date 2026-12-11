"""
LangSmith tracing setup.

How tracing works:
    LangChain and LangGraph trace automatically when these environment
    variables are set: LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT.
    No code inside the graph changes: every node, LLM call, retriever call,
    token count and latency is recorded as a tree in the LangSmith UI.

    pydantic-settings reads .env into our Settings object, but it does NOT
    put values into os.environ, and that's where the LangSmith SDK looks.
    configure_tracing() copies them across once at start-up.

run_config() builds the per-run config: thread_id for memory, plus tags and
metadata (prompt version, model) that you can filter and group by in the UI.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from core.settings import Settings

log = logging.getLogger(__name__)


def configure_tracing(settings: Settings) -> bool:
    """Turn LangSmith tracing on or off from settings. Returns True if on."""
    enabled = settings.langsmith_tracing and settings.langsmith_api_key is not None
    if settings.langsmith_tracing and settings.langsmith_api_key is None:
        log.warning("LANGSMITH_TRACING=true but LANGSMITH_API_KEY is missing: tracing is off.")

    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    if enabled:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        if settings.langsmith_endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
        log.info("LangSmith tracing on (project: %s)", settings.langsmith_project)
    return enabled


def run_config(settings: Settings, thread_id: str, *, source: str,
               extra_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Config passed to graph.invoke/stream.
    source: where the run came from ("cli", "api", "eval"), used as a tag.
    """
    from graph.prompts import PROMPT_VERSION   # local import avoids a cycle

    return {
        "configurable": {"thread_id": thread_id},
        "run_name": "PolicyPilot",
        "tags": [source, f"prompt:{PROMPT_VERSION}"],
        "metadata": {
            "prompt_version": PROMPT_VERSION,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "retrieval_k": settings.retrieval_k,
            "thread_id": thread_id,
            **(extra_metadata or {}),
        },
    }
