"""
Fake LLMs for tests. They implement the one method the graph uses,
`with_structured_output(schema)`, and return Pydantic objects directly.
"""

from collections import defaultdict, deque

from langchain_core.runnables import RunnableLambda

from graph.schemas import (
    GeneratedAnswer,
    GradeResult,
    GroundingCheck,
    RewrittenQuery,
    RouteDecision,
)

UNANSWERABLE_HINTS = ("pet insurance", "Wi-Fi", "stock options", "revenue target", "gym")


class ScriptedLLM:
    """
    Returns pre-written outputs in order, per schema, and records every prompt
    it receives. Used to force the graph down one exact path.
    """

    def __init__(self, script: dict[str, list]):
        self.script = {name: deque(items) for name, items in script.items()}
        self.calls: dict[str, list] = defaultdict(list)

    def with_structured_output(self, schema):
        def run(prompt_value):
            self.calls[schema.__name__].append(prompt_value)
            return self.script[schema.__name__].popleft()
        return RunnableLambda(run)

    def unused(self) -> dict[str, int]:
        return {name: len(items) for name, items in self.script.items() if items}


class SmartFake:
    """
    Gives plausible outputs for ANY question by reading the prompt text.
    Used where the test cares about plumbing (API, UI), not one exact path.
    """

    def with_structured_output(self, schema):
        def run(prompt_value):
            text = prompt_value.to_string()
            name = schema.__name__
            if name == "RouteDecision":
                question = prompt_value.to_messages()[-1].content
                return RouteDecision(route="policy", standalone_question=question)
            if name == "GradeResult":
                unanswerable = any(hint in text for hint in UNANSWERABLE_HINTS)
                return GradeResult(relevant_sources=[] if unanswerable else [1, 2])
            if name == "RewrittenQuery":
                return RewrittenQuery(query="policy " + text.splitlines()[-1][:80])
            if name == "GeneratedAnswer":
                return GeneratedAnswer(found=True, answer="Per the policy [1].", cited_sources=[1])
            if name == "GroundingCheck":
                return GroundingCheck(grounded=True, unsupported_claims=[])
            raise AssertionError(f"Unexpected schema {name}")
        return RunnableLambda(run)
