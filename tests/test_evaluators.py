"""Rule-based evaluation metrics (the LLM judges are not unit-tested: they cost money)."""

from eval.evaluators import abstention, citation_precision, citation_recall

ANSWERABLE = {"answerable": True, "source_policy_ids": ["TRV-014", "FIN-013"]}
UNANSWERABLE = {"answerable": False, "source_policy_ids": []}


def out(outcome="answered", cited=()):
    return {"outcome": outcome, "cited_policy_ids": list(cited)}


def test_abstention_rewards_answering_answerable_and_refusing_unanswerable():
    assert abstention({}, out("answered"), ANSWERABLE)["score"] == 1
    assert abstention({}, out("not_found"), ANSWERABLE)["score"] == 0
    assert abstention({}, out("not_found"), UNANSWERABLE)["score"] == 1
    assert abstention({}, out("answered"), UNANSWERABLE)["score"] == 0
    assert abstention({}, out("unverified"), UNANSWERABLE)["score"] == 0   # "unverified" is not a refusal


def test_citation_precision_and_recall():
    one_of_two = out(cited=["FIN-013"])
    assert citation_precision({}, one_of_two, ANSWERABLE)["score"] == 1.0
    assert citation_recall({}, one_of_two, ANSWERABLE)["score"] == 0.5

    with_wrong = out(cited=["FIN-013", "HR-001"])
    assert citation_precision({}, with_wrong, ANSWERABLE)["score"] == 0.5


def test_citations_not_scored_when_there_is_no_answer():
    assert citation_precision({}, out("not_found"), ANSWERABLE)["score"] is None
    assert citation_recall({}, out(cited=["X"]), UNANSWERABLE)["score"] is None
