"""
Version-aware filtering: decide whether superseded policies may be returned.

Default: NO. If an employee asks "what is the minimum password length?",
the answer must come from the current version only. Returning the old v2.0
chunk is how RAG systems give confidently wrong answers.

Exception: the question is ABOUT older versions ("what changed from v2.0?",
"what did the previous policy say?"). Then superseded chunks are needed.
"""

from __future__ import annotations

import re

SUPERSEDED = "Superseded"

# Phrases that mean the user is asking about history, not current rules.
_HISTORY_PATTERN = re.compile(
    r"\b(v\d+(\.\d+)?|version\s+\d+(\.\d+)?|previous|older|old version|superseded|"
    r"what changed|changes? between|used to|history|archived)\b",
    re.IGNORECASE,
)


def wants_history(query: str) -> bool:
    """True if the question is about older or superseded versions."""
    return bool(_HISTORY_PATTERN.search(query))


def resolve_include_superseded(query: str, include_superseded: bool | None) -> bool:
    """Explicit True/False from the caller wins; None means 'decide from the question'."""
    return wants_history(query) if include_superseded is None else include_superseded


def chroma_filter(include_superseded: bool) -> dict | None:
    """
    Chroma 'where' filter. We use "status != Superseded" rather than
    "status == Current" so non-policy chunks (Part overviews, About page,
    which have status "") are still searchable.
    """
    return None if include_superseded else {"status": {"$ne": SUPERSEDED}}


def is_allowed(metadata: dict, include_superseded: bool) -> bool:
    """Same rule as chroma_filter, for retrievers that filter in Python (BM25)."""
    return include_superseded or metadata.get("status") != SUPERSEDED
