"""
Wires the nodes into a LangGraph StateGraph.

    START -> route --policy--------> retrieve -> grade --relevant--> generate -> check --grounded--> finalize -> END
               |                        ^          |                    ^   |        |
               |                        |          +--none--> rewrite   |   |        +--unsupported, retry left--+
               |                        +------------------------+      |   +--not found--> finalize
               +--chitchat / off-topic--> respond_direct -> END         +-----------------------------------------+
                                                                         (regenerate with the checker's feedback)

Why LangGraph instead of one LangChain chain?
    A chain runs the same steps in a straight line every time. Here the path
    depends on what happens: skip retrieval for "hi", loop back to rewrite
    the query when nothing relevant is found, regenerate when the fact-check
    fails. LangGraph gives us those branches and loops, plus a checkpointer
    for conversation memory, and every node shows up as a step in LangSmith.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from core.settings import Settings, get_settings
from retrieval import build_retriever
from retrieval.hybrid import HybridRetriever

from .llm import build_llm
from .nodes import PolicyNodes
from .state import GraphState


def build_graph(settings: Settings | None = None,
                llm: BaseChatModel | None = None,
                retriever: HybridRetriever | None = None,
                checkpointer: BaseCheckpointSaver | None = None):
    """
    Build and compile the graph. llm and retriever can be injected (tests use
    fakes); otherwise they are created from settings.
    Pass a checkpointer (e.g. InMemorySaver) to enable conversation memory.
    """
    settings = settings or get_settings()
    nodes = PolicyNodes(llm or build_llm(settings), retriever or build_retriever(settings), settings)

    g = StateGraph(GraphState)
    g.add_node("route", nodes.route)
    g.add_node("respond_direct", nodes.respond_direct)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("grade", nodes.grade)
    g.add_node("rewrite", nodes.rewrite)
    g.add_node("generate", nodes.generate)
    g.add_node("check", nodes.check)
    g.add_node("finalize", nodes.finalize)

    g.add_edge(START, "route")
    g.add_conditional_edges("route", nodes.after_route, ["retrieve", "respond_direct"])
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", nodes.after_grade, ["generate", "rewrite", "finalize"])
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("generate", nodes.after_generate, ["check", "finalize"])
    g.add_conditional_edges("check", nodes.after_check, ["finalize", "generate"])
    g.add_edge("respond_direct", END)
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer, name="PolicyPilot")
