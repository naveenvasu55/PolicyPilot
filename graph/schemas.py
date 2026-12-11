"""
Structured outputs: the exact JSON shape each LLM call must return.

Why structured output instead of free text?
    The graph has to make decisions from the LLM's reply ("is this chunk
    relevant?", "is the answer grounded?"). Parsing free text like
    "Yes, I think chunks 1 and 3..." is fragile. With
    llm.with_structured_output(Schema), OpenAI is forced to return JSON
    that matches the Pydantic model, and we get a typed Python object.

Keep the descriptions short and clear: the model reads them as instructions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Router output: what kind of message is this, and what is the standalone question?"""
    route: Literal["policy", "chitchat", "out_of_scope"] = Field(
        description="policy: about company rules, procedures, benefits, HR, IT, travel, "
                    "finance, legal, safety, privacy, operations or customer service. "
                    "chitchat: greetings, thanks, small talk. "
                    "out_of_scope: anything unrelated to the company's policies.")
    standalone_question: str = Field(
        description="The user's latest message rewritten as a complete question that makes "
                    "sense without the chat history. Keep the user's meaning exactly.")


class GradeResult(BaseModel):
    """Grader output: which retrieved chunks help answer the question."""
    relevant_sources: list[int] = Field(
        description="Numbers of the sources that contain information useful for answering "
                    "the question. Empty list if none are useful.")


class RewrittenQuery(BaseModel):
    """Rewriter output: a better search query."""
    query: str = Field(
        description="A search query using the formal wording a company policy document "
                    "would use (e.g. 'parental leave entitlement' instead of 'time off for "
                    "my baby'). Include key terms, no filler words.")


class GeneratedAnswer(BaseModel):
    """Generator output: the answer and which sources it used."""
    found: bool = Field(description="False if the sources do not contain the answer.")
    answer: str = Field(description="The answer, with [n] citations after each claim.")
    cited_sources: list[int] = Field(description="Numbers of all sources cited in the answer.")


class GroundingCheck(BaseModel):
    """Checker output: is every claim in the answer supported by the sources?"""
    grounded: bool = Field(description="True only if EVERY claim is supported by the sources.")
    unsupported_claims: list[str] = Field(
        description="Claims in the answer that the sources do not support. Empty if grounded.")
