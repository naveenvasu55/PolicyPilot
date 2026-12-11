"""
Project-wide settings, read from environment variables or a .env file.

Why a shared settings module:
    ingestion/, graph/ and server/ all need the same values (API key, model
    names, where Chroma lives). Reading them in ONE place means a typo in
    .env fails fast at startup instead of somewhere deep in the code.

pydantic-settings does the work: every field below can be overridden by an
environment variable with the same name in upper case, e.g.
    EMBEDDING_MODEL=text-embedding-3-small
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",   # load values from .env if it exists
        env_file_encoding="utf-8",
        extra="ignore",                   # ignore unrelated variables in .env
        env_ignore_empty=True,            # "API_KEY=" (blank) means "not set", not ""
    )

    # --- OpenAI ---------------------------------------------------------------
    # SecretStr hides the key when settings are printed or logged.
    openai_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-5.4-mini-2026-03-17"          # used from the graph/ step onward

    # --- Cost guard -------------------------------------------------------------
    # Price per 1M tokens for the embedding model. Check OpenAI's pricing page.
    embedding_price_per_million_usd: float = 0.02
    # Ingestion refuses to run if the estimated embedding cost is above this.
    max_embedding_cost_usd: float = 0.05

    # --- Input files (made by data_gen) ---------------------------------------
    pdf_path: Path = PROJECT_ROOT / "data" / "raw" / "halcyon_policy_compendium.pdf"
    manifest_path: Path = PROJECT_ROOT / "data" / "raw" / "corpus_manifest.json"

    # --- Chunking ----------------------------------------------------------------
    chunk_max_tokens: int = Field(default=600, ge=100, le=2000)
    chunk_overlap_tokens: int = Field(default=80, ge=0, le=400)
    tokenizer_encoding: str = "cl100k_base"   # the tokenizer text-embedding-3-* uses

    # --- Outputs -------------------------------------------------------------------
    chunks_path: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    chroma_collection: str = "policy_compendium"
    embed_batch_size: int = Field(default=100, ge=1, le=2048)

    # --- Retrieval -------------------------------------------------------------------
    retrieval_k: int = Field(default=6, ge=1, le=20)          # chunks given to the LLM
    retrieval_candidates: int = Field(default=20, ge=5, le=100)  # per retriever, before fusion
    rrf_k: int = Field(default=60, ge=1)       # Reciprocal Rank Fusion constant (60 is the usual)
    bm25_weight: float = Field(default=1.0, ge=0)
    vector_weight: float = Field(default=1.0, ge=0)
    golden_path: Path = PROJECT_ROOT / "data" / "eval" / "golden_qa.json"

    # --- LLM / graph -------------------------------------------------------------------
    # gpt-5 family models are reasoning models: they don't accept `temperature`,
    # and their hidden "reasoning tokens" are billed as output tokens.
    # "low" keeps those small. Set LLM_REASONING_EFFORT= (empty) to omit it if
    # your model rejects the parameter.
    llm_reasoning_effort: str | None = "low"
    # Hard cap on output tokens per call (includes reasoning tokens): cost guard.
    llm_max_output_tokens: int = Field(default=2000, ge=256, le=16000)
    llm_timeout_seconds: int = 60
    max_rewrites: int = Field(default=1, ge=0, le=3)            # retrieve -> rewrite loops
    max_generation_attempts: int = Field(default=2, ge=1, le=3)  # generate -> check loops
    chat_history_turns: int = Field(default=4, ge=0, le=20)     # past turns used for follow-ups
    # Optional: prices per 1M tokens, to print a cost per question.
    # Fill in from OpenAI's pricing page; left empty, only token counts are shown.
    llm_input_price_per_million_usd: float | None = None
    llm_output_price_per_million_usd: float | None = None

    # --- LangSmith (tracing + evaluation) -------------------------------------------
    # Get a key at smith.langchain.com (free Developer plan is enough).
    langsmith_api_key: SecretStr | None = None
    langsmith_tracing: bool = False          # set LANGSMITH_TRACING=true to send traces
    langsmith_project: str = "policypilot"   # traces are grouped under this project
    langsmith_endpoint: str | None = None    # only for EU / self-hosted LangSmith
    eval_dataset_name: str = "policypilot-golden"
    eval_max_concurrency: int = Field(default=4, ge=1, le=16)
    # Judge model for correctness/faithfulness. Defaults to LLM_MODEL.
    judge_model: str | None = None

    # --- API server -------------------------------------------------------------------
    # If set, every /chat request must send header  X-API-Key: <this value>.
    # Leave empty for local development only.
    api_key: SecretStr | None = None
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8501"]
    max_question_chars: int = Field(default=1000, ge=50, le=5000)
    # LangServe playground UI at /policypilot/playground/ (handy for demos).
    # It is protected by API_KEY too, so turn it off in production.
    enable_playground: bool = True
    log_level: str = "INFO"

    # --- Streamlit UI -------------------------------------------------------------------
    # "api":   the UI calls the FastAPI server at API_URL (sends API_KEY if set)
    # "local": the UI runs the LangGraph graph itself (used on Streamlit Community Cloud)
    ui_backend: Literal["api", "local"] = "api"
    api_url: str = "http://localhost:8000"
    # If set, the UI asks for this password before showing the chat.
    # ALWAYS set it for a public deployment: every question spends your OpenAI credits.
    app_password: SecretStr | None = None
    max_questions_per_session: int = Field(default=20, ge=1, le=500)


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere."""
    return Settings()
