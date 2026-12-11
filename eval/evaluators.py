"""
Evaluators: functions that score ONE run of the graph against ONE golden example.

LangSmith calls each evaluator as  fn(inputs, outputs, reference_outputs)
    inputs             -> {"question": ...}                  (from the dataset)
    outputs            -> what our target function returned   (answer, citations ...)
    reference_outputs  -> {"answer", "source_policy_ids", "answerable"} (golden)
and records the returned {"key", "score", "comment"} as feedback on that run.
score=None means "not applicable" and is left out of the averages.

Two kinds of evaluator (worth explaining in an interview):
    RULE-BASED (free, exact, deterministic)
        abstention, citation_precision, citation_recall, total_tokens
    LLM-AS-JUDGE (1 LLM call each, for things code can't check)
        correctness   - same meaning as the reference answer?
        faithfulness  - every claim supported by the retrieved chunks?
    Known limitation: the judge is the same model family as the app, which can
    be biased toward its own style. The rule-based checks don't have that bias,
    which is why we report both.
"""

from __future__ import annotations

from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

ABSTAIN_OUTCOMES = {"not_found", "out_of_scope"}


# ---------------------------------------------------------------------------
# Rule-based evaluators
# ---------------------------------------------------------------------------
def abstention(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """
    Did the app answer when it should, and refuse when it should?
    Answerable question -> must be "answered". Unanswerable -> must abstain.
    """
    abstained = outputs["outcome"] in ABSTAIN_OUTCOMES
    correct = abstained if not reference_outputs["answerable"] else outputs["outcome"] == "answered"
    return {"key": "abstention", "score": int(correct),
            "comment": f"outcome={outputs['outcome']}, answerable={reference_outputs['answerable']}"}


def _citation_sets(outputs: dict, reference_outputs: dict) -> tuple[set, set] | None:
    if not reference_outputs["answerable"] or outputs["outcome"] != "answered":
        return None   # nothing to score
    return set(outputs["cited_policy_ids"]), set(reference_outputs["source_policy_ids"])


def citation_precision(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Of the policies the answer cited, what fraction are the right ones?"""
    sets = _citation_sets(outputs, reference_outputs)
    if sets is None:
        return {"key": "citation_precision", "score": None}
    cited, expected = sets
    score = len(cited & expected) / len(cited) if cited else 0.0
    return {"key": "citation_precision", "score": score,
            "comment": f"cited={sorted(cited)} expected={sorted(expected)}"}


def citation_recall(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Of the policies the answer NEEDED, what fraction did it cite? (TRV-014 + FIN-013 cases)"""
    sets = _citation_sets(outputs, reference_outputs)
    if sets is None:
        return {"key": "citation_recall", "score": None}
    cited, expected = sets
    return {"key": "citation_recall", "score": len(cited & expected) / len(expected),
            "comment": f"cited={sorted(cited)} expected={sorted(expected)}"}


def total_tokens(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Tokens the graph used for this question (cost tracking per experiment)."""
    return {"key": "total_tokens", "score": outputs["tokens_in"] + outputs["tokens_out"]}


# ---------------------------------------------------------------------------
# LLM-as-judge evaluators
# ---------------------------------------------------------------------------
class Verdict(BaseModel):
    reasoning: str = Field(description="One or two sentences explaining the verdict.")
    passed: bool = Field(description="True if the answer passes the check.")


CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You grade answers from a company policy assistant against a reference answer. "
     "PASS if the answer gives the same key facts as the reference (numbers, roles, "
     "yes/no, conditions). Extra correct detail is fine, and so is mentioning that an "
     "older rule was superseded. FAIL if a key fact is missing, different or contradicted. "
     "Ignore citation markers like [1] and wording differences."),
    ("human", "QUESTION: {question}\n\nREFERENCE ANSWER: {reference}\n\nANSWER TO GRADE: {answer}"),
])

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether an answer is fully supported by the retrieved context. "
     "PASS only if every factual claim about company policy is stated in, or follows "
     "directly from, the CONTEXT. Facts the user states about themselves in the QUESTION "
     "are accepted premises. FAIL if any policy claim is not in the context."),
    ("human", "QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER: {answer}"),
])


def make_llm_judges(judge_llm: BaseChatModel, include_faithfulness: bool = True) -> list[Callable]:
    """Build the judge evaluators around one chat model."""
    correctness_chain = CORRECTNESS_PROMPT | judge_llm.with_structured_output(Verdict)
    faithfulness_chain = FAITHFULNESS_PROMPT | judge_llm.with_structured_output(Verdict)

    def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        if not reference_outputs["answerable"]:
            # No LLM needed: correct means "the app said it's not covered"
            ok = outputs["outcome"] in ABSTAIN_OUTCOMES
            return {"key": "correctness", "score": int(ok), "comment": "unanswerable question"}
        if outputs["outcome"] != "answered":
            return {"key": "correctness", "score": 0,
                    "comment": f"no answer given (outcome={outputs['outcome']})"}
        v: Verdict = correctness_chain.invoke({
            "question": inputs["question"], "reference": reference_outputs["answer"],
            "answer": outputs["answer"]})
        return {"key": "correctness", "score": int(v.passed), "comment": v.reasoning}

    def faithfulness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        if outputs["outcome"] != "answered":
            return {"key": "faithfulness", "score": None, "comment": "no answer to check"}
        v: Verdict = faithfulness_chain.invoke({
            "question": inputs["question"], "context": outputs["context"],
            "answer": outputs["answer"]})
        return {"key": "faithfulness", "score": int(v.passed), "comment": v.reasoning}

    return [correctness, faithfulness] if include_faithfulness else [correctness]


RULE_EVALUATORS = [abstention, citation_precision, citation_recall, total_tokens]
