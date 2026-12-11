"""
Shared test setup.

Golden rule of this test suite: NO network, NO cost. Tests never call OpenAI
or LangSmith. The LLM is replaced by fakes (tests/fakes.py), retrieval runs
on BM25 (no embeddings), and anything that touches Chroma uses a temporary
copy so the real data/chroma is never modified.

The environment variables below are set BEFORE any project module is imported,
and they override a developer's .env (real environment variables beat .env).
"""

import os

os.environ["OPENAI_API_KEY"] = "sk-test-not-a-real-key"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["UI_BACKEND"] = "local"
os.environ["LOG_LEVEL"] = "WARNING"

import json  # noqa: E402
import shutil  # noqa: E402

import pytest  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from core.settings import get_settings  # noqa: E402
from retrieval import build_retriever  # noqa: E402
from tests.fakes import SmartFake  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    get_settings.cache_clear()
    s = get_settings()
    assert not s.langsmith_tracing, "tests must never send traces"
    return s


@pytest.fixture(scope="session")
def bm25_retriever(settings):
    """Keyword-only retriever over the committed chunks.jsonl (no API key needed)."""
    return build_retriever(settings, with_vectors=False)


@pytest.fixture(scope="session")
def chunks(settings):
    return [json.loads(line) for line in settings.chunks_path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="session")
def golden(settings):
    return json.loads(settings.golden_path.read_text(encoding="utf-8"))


@pytest.fixture
def fake_graph(settings, bm25_retriever):
    """The real LangGraph workflow with a fake LLM: every node runs, nothing is paid for."""
    from graph import build_graph
    return build_graph(settings, llm=SmartFake(), retriever=bm25_retriever,
                       checkpointer=InMemorySaver())


@pytest.fixture
def chroma_copy(settings, tmp_path):
    """
    A throwaway copy of data/chroma. Chroma writes to its SQLite file even
    when you only read from it, so tests never open the real one.
    """
    if not settings.chroma_dir.exists():
        pytest.skip("data/chroma not present (run `python -m ingestion.run`)")
    target = tmp_path / "chroma"
    shutil.copytree(settings.chroma_dir, target)
    return target
