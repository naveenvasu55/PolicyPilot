"""
Request and response models for the API.

FastAPI uses these Pydantic models to:
    - validate incoming JSON (wrong types or a 50 KB question -> 422 error,
      before any LLM call is made, so bad requests cost nothing)
    - generate the OpenAPI docs at /docs automatically
"""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field

Outcome = Literal["answered", "not_found", "unverified", "chitchat", "out_of_scope"]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000,
                          examples=["How many weeks of parental leave does a primary caregiver get?"])
    # Same thread_id across requests = the assistant remembers the conversation.
    # Omit it to start a new conversation; the response returns the new id.
    thread_id: uuid.UUID | None = None


class Citation(BaseModel):
    ref: int            # matches the [n] marker in the answer text
    policy_id: str
    policy_title: str
    version: str
    status: str
    section: str
    pages: str


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    thread_id: uuid.UUID
    answer: str
    outcome: Outcome
    citations: list[Citation]
    usage: Usage
    latency_ms: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    chunks: int
    vectors: int
    prompt_version: str
    llm_model: str


# --- LangServe playground: one question in, answer out (no memory) ---
class PlaygroundInput(BaseModel):
    question: str = Field(description="A question about Halcyon's company policies")


class PlaygroundOutput(BaseModel):
    answer: str
    outcome: str
    citations: list[Citation]
