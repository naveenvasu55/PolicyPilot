"""
Creates the chat model (gpt-5.4-mini) from settings.

Everything that talks to OpenAI goes through this one function, so model,
timeouts, retries and cost limits are set in exactly one place.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from core.settings import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")

    kwargs = {}
    if settings.llm_reasoning_effort:
        kwargs["reasoning_effort"] = settings.llm_reasoning_effort

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        max_tokens=settings.llm_max_output_tokens,   # cost cap per call
        timeout=settings.llm_timeout_seconds,
        max_retries=3,                               # backoff on rate limits / 5xx
        # No temperature: gpt-5 family reasoning models only accept the default.
        **kwargs,
    )
