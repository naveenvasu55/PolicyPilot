"""
Streamlit UI, driven headlessly with streamlit.testing.AppTest.
Both backends are tested: local (graph in-process) and API (via FastAPI's TestClient).
"""

import types
from pathlib import Path

import httpx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import ui.backend as backend
from core.settings import get_settings
from server.app import create_app

APP = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")
QUESTION = "Can a G5 employee fly business class on a 12-hour flight?"


@pytest.fixture
def app(monkeypatch, fake_graph):
    """Returns start(**env) -> a running AppTest. Local backend uses the fake graph."""
    monkeypatch.setattr(backend.LocalBackend, "create",
                        classmethod(lambda cls, s: cls(fake_graph, s, 1630, 1630)))

    def start(**env):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        get_settings.cache_clear()
        st.cache_resource.clear()            # the backend is cached per process
        return AppTest.from_file(APP, default_timeout=60).run()

    yield start
    get_settings.cache_clear()
    st.cache_resource.clear()


def ask(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_local_mode_answers_with_citations(app):
    at = ask(app(UI_BACKEND="local"), QUESTION)
    assert "Local graph" in at.sidebar.caption[0].value
    assert len(at.chat_message) == 2
    assert at.expander[0].label == "Sources (1)"
    assert "[1] TRV-013" in at.expander[0].markdown[0].value


def test_api_mode_talks_to_fastapi(app, monkeypatch, settings, fake_graph):
    # Route the UI's HTTP calls into the FastAPI app (no real server or port needed)
    api = TestClient(create_app(settings, graph=fake_graph, counts=(1630, 1630)))
    monkeypatch.setattr(backend, "httpx", types.SimpleNamespace(
        get=api.get, stream=api.stream, HTTPError=httpx.HTTPError))

    at = ask(app(UI_BACKEND="api", API_URL="http://testserver"), QUESTION)
    assert "API at http://testserver" in at.sidebar.caption[0].value
    assert "[1] TRV-013" in at.expander[0].markdown[0].value


def test_example_button_and_memory(app):
    at = ask(app(UI_BACKEND="local"), QUESTION)
    thread = at.session_state["thread_id"]
    [button] = [b for b in at.sidebar.button if b.label.startswith("Who approves")]
    button.click().run()
    assert len(at.chat_message) == 4
    assert at.session_state["thread_id"] == thread          # same conversation


def test_password_gate(app):
    at = app(UI_BACKEND="local", APP_PASSWORD="letmein")
    assert len(at.chat_input) == 0                           # chat hidden until login
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert at.error[0].value == "Wrong password."
    at.text_input[0].input("letmein")
    at.button[0].click().run()
    assert len(at.chat_input) == 1


def test_question_cap(app):
    at = ask(app(UI_BACKEND="local", MAX_QUESTIONS_PER_SESSION="1"), QUESTION)
    ask(at, "What is the minimum password length?")
    assert "question limit" in at.warning[0].value
    assert len(at.chat_message) == 2                         # second question never sent
