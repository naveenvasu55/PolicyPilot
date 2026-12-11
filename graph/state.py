"""
The graph's shared state.

In LangGraph every node receives the current state and returns ONLY the
fields it changed; LangGraph merges them in. This TypedDict lists every
field any node can read or write.

`messages` uses the add_messages reducer: new messages are APPENDED rather
than replacing the list. Together with a checkpointer this gives the
assistant memory across turns, so follow-ups like "and for grade G6?" work.
All other fields describe the current question only, and the router node
resets them at the start of every turn.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class GraphState(TypedDict, total=False):
    # --- conversation (kept across turns) ---
    messages: Annotated[list[AnyMessage], add_messages]

    # --- current turn ---
    question: str                 # standalone version of the user's latest question
    route: str                    # "policy" | "chitchat" | "out_of_scope"
    search_query: str             # what we send to the retriever (may be rewritten)
    documents: list[Document]     # chunks kept after grading
    rewrites: int                 # how many times the search query was rewritten
    generation: dict[str, Any]    # {"answer", "cited_sources", "found"}
    attempts: int                 # how many answers have been generated
    feedback: str                 # grounding-check feedback for the next attempt
    grounded: bool                # did the last answer pass the grounding check?

    # --- final output ---
    answer: str
    citations: list[dict[str, Any]]
    outcome: str                  # "answered" | "not_found" | "unverified" | "chitchat" | "out_of_scope"
