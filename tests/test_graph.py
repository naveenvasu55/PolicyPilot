"""
Every path through the LangGraph workflow, forced with a scripted fake LLM.
The retriever is real (BM25 over the committed chunks).
"""

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from graph import build_graph
from graph.schemas import GeneratedAnswer, GradeResult, GroundingCheck, RewrittenQuery, RouteDecision
from tests.fakes import ScriptedLLM

PASSWORD_Q = "What is the minimum password length?"


@pytest.fixture
def run(settings, bm25_retriever):
    """run(script, *questions) -> (final state, path of the last turn, the fake llm)"""
    def _run(script, *questions):
        llm = ScriptedLLM(script)
        graph = build_graph(settings, llm=llm, retriever=bm25_retriever, checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "test"}}
        for q in questions:
            path = [node for update in graph.stream({"messages": [HumanMessage(q)]}, config,
                                                    stream_mode="updates") for node in update]
        assert llm.unused() == {}, f"scripted outputs left over: {llm.unused()}"
        return graph.get_state(config).values, path, llm
    return _run


def route(question, kind="policy"):
    return RouteDecision(route=kind, standalone_question=question)


def test_normal_answer_with_code_built_citations(run):
    state, path, _ = run({
        "RouteDecision": [route(PASSWORD_Q)],
        "GradeResult": [GradeResult(relevant_sources=[1, 2])],
        "GeneratedAnswer": [GeneratedAnswer(found=True, answer="14 characters [1].", cited_sources=[1, 9])],
        "GroundingCheck": [GroundingCheck(grounded=True, unsupported_claims=[])],
    }, PASSWORD_Q)
    assert path == ["route", "retrieve", "grade", "generate", "check", "finalize"]
    assert state["outcome"] == "answered"
    # [9] does not exist: it must be dropped, not turned into a made-up citation
    assert [c["ref"] for c in state["citations"]] == [1]
    cite = state["citations"][0]
    assert cite["policy_id"] == "ITS-013" and cite["status"] == "Current"   # superseded v2.0 filtered out


def test_small_talk_skips_retrieval(run):
    state, path, llm = run({"RouteDecision": [route("hi", "chitchat")]}, "hi")
    assert path == ["route", "respond_direct"]
    assert state["outcome"] == "chitchat"
    assert set(llm.calls) == {"RouteDecision"}        # one cheap LLM call only


def test_nothing_relevant_rewrites_once_then_says_not_found(run):
    q = "Does the company provide pet insurance?"
    state, path, _ = run({
        "RouteDecision": [route(q)],
        "GradeResult": [GradeResult(relevant_sources=[]), GradeResult(relevant_sources=[])],
        "RewrittenQuery": [RewrittenQuery(query="employee benefits pet insurance")],
    }, q)
    assert path.count("rewrite") == 1                  # capped by max_rewrites
    assert state["outcome"] == "not_found"
    assert state["citations"] == []


def test_ungrounded_answer_is_retried_then_marked_unverified(run):
    state, path, llm = run({
        "RouteDecision": [route(PASSWORD_Q)],
        "GradeResult": [GradeResult(relevant_sources=[1])],
        "GeneratedAnswer": [GeneratedAnswer(found=True, answer="12 characters [1].", cited_sources=[1])] * 2,
        "GroundingCheck": [GroundingCheck(grounded=False, unsupported_claims=["12 characters"])] * 2,
    }, PASSWORD_Q)
    assert path.count("generate") == 2                 # capped by max_generation_attempts
    assert state["outcome"] == "unverified"
    assert "12 characters" not in state["answer"]      # the unsupported claim is never shown
    assert "12 characters" in str(llm.calls["GeneratedAnswer"][1])   # retry got the checker's feedback


def test_follow_up_question_sees_conversation_history(run):
    state, _, llm = run({
        "RouteDecision": [route(PASSWORD_Q), route("How many failed login attempts lock an account?")],
        "GradeResult": [GradeResult(relevant_sources=[1])] * 2,
        "GeneratedAnswer": [GeneratedAnswer(found=True, answer="14 characters [1].", cited_sources=[1]),
                            GeneratedAnswer(found=True, answer="8 attempts [1].", cited_sources=[1])],
        "GroundingCheck": [GroundingCheck(grounded=True, unsupported_claims=[])] * 2,
    }, PASSWORD_Q, "and how many wrong tries before lockout?")
    second_router_prompt = llm.calls["RouteDecision"][1].to_messages()
    assert any("14 characters" in m.content for m in second_router_prompt)   # saw the previous answer
    assert len(state["messages"]) == 4                                       # 2 turns x (question + answer)
