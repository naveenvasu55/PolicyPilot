"""
Backends for the Streamlit UI. Both give the UI the same stream of events,
so the page doesn't care where the answer comes from:

    Event("step",   {"node": "retrieve"})          progress, one per graph step
    Event("answer", {...same JSON as POST /chat})  the final answer + citations

ApiBackend    calls the FastAPI server (POST /chat/stream). Used locally and in
              Docker: shows a real front-end / back-end split.
LocalBackend  runs the LangGraph graph inside the Streamlit process. Used on
              Streamlit Community Cloud, where there is no separate API server.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage

from core.settings import Settings
from core.tracing import run_config

# Friendly labels for each graph node, shown while the answer is being prepared
STEP_LABELS = {
    "route": "Understanding your question",
    "respond_direct": "Replying",
    "retrieve": "Searching the policy documents",
    "grade": "Checking which passages are relevant",
    "rewrite": "Rephrasing the search",
    "generate": "Writing the answer",
    "check": "Fact-checking the answer against the sources",
    "finalize": "Preparing citations",
}


@dataclass
class Event:
    kind: str              # "step" | "answer"
    data: dict[str, Any]


@dataclass
class Status:
    ok: bool
    chunks: int
    vectors: int
    detail: str


class BackendError(RuntimeError):
    """A problem the user should see as a friendly message (not a stack trace)."""


# ---------------------------------------------------------------------------
# API mode: talk to the FastAPI server
# ---------------------------------------------------------------------------
class ApiBackend:
    name = "API"

    def __init__(self, base_url: str, api_key: str | None, timeout: float = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-API-Key": api_key} if api_key else {}
        self.timeout = timeout

    def status(self) -> Status:
        try:
            r = httpx.get(f"{self.base_url}/ready", timeout=5)
            body = r.json()
            return Status(r.status_code == 200, body["chunks"], body["vectors"],
                          f"API at {self.base_url}")
        except (httpx.HTTPError, ValueError, KeyError):
            return Status(False, 0, 0, f"API not reachable at {self.base_url}")

    def ask(self, question: str, thread_id: str) -> Iterator[Event]:
        """Read the Server-Sent Events stream from POST /chat/stream."""
        payload = {"question": question, "thread_id": thread_id}
        try:
            with httpx.stream("POST", f"{self.base_url}/chat/stream", json=payload,
                              headers=self.headers, timeout=self.timeout) as r:
                if r.status_code == 401:
                    raise BackendError("The API rejected the API key (check API_KEY).")
                if r.status_code >= 400:
                    r.read()
                    raise BackendError(f"The API returned {r.status_code}: {r.text[:200]}")
                event = None
                # SSE format: "event: <name>" line, "data: <json>" line, blank line
                for line in r.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:].strip()
                    elif line.startswith("data: ") and event:
                        data = json.loads(line[6:])
                        if event == "error":
                            raise BackendError("The server hit an error while answering.")
                        yield Event(event, data)
        except httpx.HTTPError as exc:
            raise BackendError(f"Could not reach the API at {self.base_url} ({type(exc).__name__}).") from exc


# ---------------------------------------------------------------------------
# Local mode: run the graph in this process
# ---------------------------------------------------------------------------
class LocalBackend:
    name = "Local graph"

    def __init__(self, graph, settings: Settings, chunks: int, vectors: int) -> None:
        self.graph = graph
        self.settings = settings
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def create(cls, settings: Settings) -> LocalBackend:
        """Build retriever + graph once (the Streamlit app caches the result)."""
        from langgraph.checkpoint.memory import InMemorySaver

        from graph import build_graph
        from retrieval import build_retriever

        retriever = build_retriever(settings)
        graph = build_graph(settings, retriever=retriever, checkpointer=InMemorySaver())
        vectors = len(retriever.vector_store.get(include=[])["ids"])
        return cls(graph, settings, len(retriever.bm25.docs), vectors)

    def status(self) -> Status:
        ok = self.chunks > 0 and self.chunks == self.vectors
        return Status(ok, self.chunks, self.vectors, "Graph running inside the app")

    def ask(self, question: str, thread_id: str) -> Iterator[Event]:
        usage = UsageMetadataCallbackHandler()
        config = run_config(self.settings, thread_id, source="streamlit")
        config["callbacks"] = [usage]
        started = time.perf_counter()
        try:
            for update in self.graph.stream({"messages": [HumanMessage(question)]}, config,
                                            stream_mode="updates"):
                for node in update:
                    yield Event("step", {"node": node})
        except Exception as exc:
            if type(exc).__module__.startswith("openai"):
                raise BackendError("The language model is temporarily unavailable. Try again shortly.") from exc
            raise

        state = self.graph.get_state(config).values
        totals = usage.usage_metadata.values()
        yield Event("answer", {
            "thread_id": thread_id,
            "answer": state["answer"],
            "outcome": state["outcome"],
            "citations": state["citations"],
            "usage": {"input_tokens": sum(u.get("input_tokens", 0) for u in totals),
                      "output_tokens": sum(u.get("output_tokens", 0) for u in totals)},
            "latency_ms": int((time.perf_counter() - started) * 1000),
        })


def new_thread_id() -> str:
    return str(uuid.uuid4())
