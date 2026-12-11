"""
The graph's nodes: each one is a single step of the workflow.

A node is a function: (state) -> dict of the fields it changes.
LLM calls per policy question (normal path): route, grade, generate, check
= 4 calls. A rewrite or a regenerate adds 1 call each, and both are capped
in settings (MAX_REWRITES, MAX_GENERATION_ATTEMPTS) so cost stays bounded.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from core.settings import Settings
from retrieval.filters import wants_history
from retrieval.hybrid import HybridRetriever

from . import prompts
from .schemas import GeneratedAnswer, GradeResult, GroundingCheck, RewrittenQuery, RouteDecision
from .state import GraphState

log = logging.getLogger(__name__)


def format_sources(docs: list[Document]) -> str:
    """Number the chunks [1]..[n] so the LLM can cite them by number."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata
        pages = f"p.{m['page_start']}" if m["page_start"] == m["page_end"] \
            else f"pp.{m['page_start']}-{m['page_end']}"
        blocks.append(f"[{i}] ({pages})\n{doc.page_content}")
    return "\n\n".join(blocks)


def to_citation(doc: Document, ref: int) -> dict:
    """
    Citation built from metadata by CODE, never written by the LLM.
    `ref` is the source number the answer uses, so "[2]" in the text matches
    the citation labelled [2] in the UI.
    """
    m = doc.metadata
    return {
        "ref": ref,
        "policy_id": m["policy_id"], "policy_title": m["policy_title"], "version": m["version"],
        "status": m["status"], "section": f"{m['section_number']}. {m['section_title']}",
        "pages": f"{m['page_start']}" if m["page_start"] == m["page_end"]
        else f"{m['page_start']}-{m['page_end']}",
        "chunk_id": doc.id,
    }


class PolicyNodes:
    def __init__(self, llm: BaseChatModel, retriever: HybridRetriever, settings: Settings) -> None:
        self.retriever = retriever
        self.settings = settings
        # prompt | model-with-structured-output = a "chain" (LangChain LCEL)
        self.router = prompts.ROUTER_PROMPT | llm.with_structured_output(RouteDecision)
        self.grader = prompts.GRADER_PROMPT | llm.with_structured_output(GradeResult)
        self.rewriter = prompts.REWRITE_PROMPT | llm.with_structured_output(RewrittenQuery)
        self.generator = prompts.GENERATE_PROMPT | llm.with_structured_output(GeneratedAnswer)
        self.checker = prompts.GROUNDING_PROMPT | llm.with_structured_output(GroundingCheck)

    # ------------------------------------------------------------------
    # 1. Route: is this a policy question? Also resolve follow-ups.
    # ------------------------------------------------------------------
    def route(self, state: GraphState) -> dict:
        messages = state["messages"]
        history = messages[:-1][-2 * self.settings.chat_history_turns:] \
            if self.settings.chat_history_turns else []
        decision: RouteDecision = self.router.invoke(
            {"question": messages[-1].content, "history": history})
        log.info("route=%s | question=%r", decision.route, decision.standalone_question)
        # Reset every per-turn field (the checkpointer keeps the last turn's values)
        return {
            "route": decision.route,
            "question": decision.standalone_question,
            "search_query": decision.standalone_question,
            "documents": [], "rewrites": 0, "attempts": 0, "feedback": "",
            "generation": {}, "grounded": False, "answer": "", "citations": [], "outcome": "",
        }

    # ------------------------------------------------------------------
    # 2. Direct reply for chit-chat / off-topic (no retrieval, no LLM)
    # ------------------------------------------------------------------
    def respond_direct(self, state: GraphState) -> dict:
        reply = prompts.CHITCHAT_REPLY if state["route"] == "chitchat" else prompts.OUT_OF_SCOPE_REPLY
        return {"answer": reply, "citations": [], "outcome": state["route"],
                "messages": [AIMessage(reply)]}

    # ------------------------------------------------------------------
    # 3. Retrieve: hybrid search (BM25 + vectors)
    # ------------------------------------------------------------------
    def retrieve(self, state: GraphState) -> dict:
        # Decide on superseded versions from the user's question, not the
        # rewritten query (a rewrite could drop words like "previous version").
        results = self.retriever.retrieve(
            state["search_query"], include_superseded=wants_history(state["question"]))
        docs = [r.doc for r in results]
        log.info("retrieved %d chunks: %s", len(docs),
                 [f"{d.metadata['policy_id']} s{d.metadata['section_number']}" for d in docs])
        return {"documents": docs}

    # ------------------------------------------------------------------
    # 4. Grade: keep only chunks that help (ONE call for all chunks)
    # ------------------------------------------------------------------
    def grade(self, state: GraphState) -> dict:
        docs = state["documents"]
        if not docs:
            return {"documents": []}
        result: GradeResult = self.grader.invoke(
            {"question": state["question"], "sources": format_sources(docs)})
        keep = [docs[i - 1] for i in sorted(set(result.relevant_sources)) if 1 <= i <= len(docs)]
        log.info("grader kept %d of %d chunks", len(keep), len(docs))
        return {"documents": keep}

    # ------------------------------------------------------------------
    # 5. Rewrite: nothing relevant found -> try a better search query
    # ------------------------------------------------------------------
    def rewrite(self, state: GraphState) -> dict:
        result: RewrittenQuery = self.rewriter.invoke(
            {"question": state["question"], "query": state["search_query"]})
        log.info("rewrote query: %r -> %r", state["search_query"], result.query)
        return {"search_query": result.query, "rewrites": state.get("rewrites", 0) + 1}

    # ------------------------------------------------------------------
    # 6. Generate: answer with [n] citations
    # ------------------------------------------------------------------
    def generate(self, state: GraphState) -> dict:
        docs = state["documents"]
        feedback = ""
        if state.get("feedback"):
            feedback = ("\nIMPORTANT: your previous answer contained claims the sources do not "
                        f"support: {state['feedback']}. Remove or correct them.")
        result: GeneratedAnswer = self.generator.invoke(
            {"question": state["question"], "sources": format_sources(docs), "feedback": feedback})
        # Drop citation numbers that don't exist (defensive: never trust model output blindly)
        cited = [i for i in dict.fromkeys(result.cited_sources) if 1 <= i <= len(docs)]
        return {"generation": {"answer": result.answer, "found": result.found, "cited_sources": cited},
                "attempts": state.get("attempts", 0) + 1}

    # ------------------------------------------------------------------
    # 7. Check grounding: is every claim supported by the sources?
    # ------------------------------------------------------------------
    def check(self, state: GraphState) -> dict:
        result: GroundingCheck = self.checker.invoke(
            {"question": state["question"],
             "sources": format_sources(state["documents"]),
             "answer": state["generation"]["answer"]})
        log.info("grounded=%s unsupported=%s", result.grounded, result.unsupported_claims)
        return {"grounded": result.grounded, "feedback": "; ".join(result.unsupported_claims)}

    # ------------------------------------------------------------------
    # 8. Finalize: build the reply + real citations
    # ------------------------------------------------------------------
    def finalize(self, state: GraphState) -> dict:
        gen = state.get("generation") or {}
        docs = state.get("documents", [])

        if not docs or not gen.get("found", False):
            answer, outcome, cites = prompts.NOT_FOUND_REPLY, "not_found", []
        elif state.get("grounded"):
            answer, outcome = gen["answer"], "answered"
            cites = [to_citation(docs[i - 1], ref=i) for i in gen["cited_sources"]]
        else:
            # Still ungrounded after the allowed attempts: don't show a possibly
            # made-up answer; point the user to the sources instead.
            answer, outcome = prompts.UNVERIFIED_REPLY, "unverified"
            cites = [to_citation(d, ref=n) for n, d in enumerate(docs, start=1)]

        return {"answer": answer, "citations": cites, "outcome": outcome,
                "messages": [AIMessage(answer)]}

    # ------------------------------------------------------------------
    # Conditional edges: functions that pick the next node
    # ------------------------------------------------------------------
    @staticmethod
    def after_route(state: GraphState) -> str:
        return "retrieve" if state["route"] == "policy" else "respond_direct"

    def after_grade(self, state: GraphState) -> str:
        if state["documents"]:
            return "generate"
        if state.get("rewrites", 0) < self.settings.max_rewrites:
            return "rewrite"
        return "finalize"                     # nothing relevant even after rewriting

    @staticmethod
    def after_generate(state: GraphState) -> str:
        # A "not found" answer has no claims to check
        return "check" if state["generation"]["found"] else "finalize"

    def after_check(self, state: GraphState) -> str:
        if state["grounded"] or state["attempts"] >= self.settings.max_generation_attempts:
            return "finalize"
        return "generate"                     # retry with the checker's feedback
