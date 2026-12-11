"""Version filter: superseded policies are hidden unless the user asks about history."""

import pytest

from retrieval.filters import chroma_filter, is_allowed, resolve_include_superseded, wants_history


@pytest.mark.parametrize("question", [
    "What did v2.0 of the password policy say?",
    "What changed between version 2 and version 3?",
    "What was the previous rule?",
    "What used to be the meal allowance?",
])
def test_history_questions_include_superseded(question):
    assert wants_history(question)


@pytest.mark.parametrize("question", [
    "What is the minimum password length?",
    "How many weeks of parental leave do I get?",
    "Who approves a purchase of $50,000?",
])
def test_normal_questions_exclude_superseded(question):
    assert not wants_history(question)


def test_explicit_caller_choice_wins():
    assert resolve_include_superseded("What is the password length?", True) is True
    assert resolve_include_superseded("What did the previous version say?", False) is False


def test_chroma_and_python_filters_agree():
    assert chroma_filter(include_superseded=True) is None
    assert chroma_filter(include_superseded=False) == {"status": {"$ne": "Superseded"}}
    assert not is_allowed({"status": "Superseded"}, include_superseded=False)
    assert is_allowed({"status": "Current"}, include_superseded=False)
    assert is_allowed({"status": ""}, include_superseded=False)   # non-policy pages stay searchable
    assert is_allowed({"status": "Superseded"}, include_superseded=True)
