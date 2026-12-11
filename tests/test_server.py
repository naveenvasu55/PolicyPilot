"""FastAPI + LangServe endpoints, with the fake-LLM graph."""

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from server.app import create_app


@pytest.fixture
def client(settings, fake_graph):
    return TestClient(create_app(settings, graph=fake_graph, counts=(1630, 1630)))


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["chunks"] == ready.json()["vectors"] == 1630


def test_ready_reports_degraded_when_vectors_missing(settings, fake_graph):
    client = TestClient(create_app(settings, graph=fake_graph, counts=(1630, 0)))
    assert client.get("/ready").status_code == 503


def test_chat_returns_answer_citations_and_request_id(client):
    res = client.post("/chat", json={"question": "Can a G5 employee fly business class on a 12-hour flight?"})
    assert res.status_code == 200
    body = res.json()
    assert body["outcome"] == "answered"
    assert body["citations"][0]["policy_id"] == "TRV-013"
    assert body["citations"][0]["ref"] == 1
    assert "X-Request-ID" in res.headers


def test_chat_remembers_the_thread(client, fake_graph):
    first = client.post("/chat", json={"question": "What is the minimum password length?"}).json()
    client.post("/chat", json={"question": "and the lockout limit?", "thread_id": first["thread_id"]})
    state = fake_graph.get_state({"configurable": {"thread_id": first["thread_id"]}}).values
    assert len(state["messages"]) == 4


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "x" * 5000}, {}, {"question": "hi", "thread_id": "not-a-uuid"}])
def test_bad_input_is_rejected_with_422(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_stream_sends_steps_then_answer(client):
    with client.stream("POST", "/chat/stream", json={"question": "Who approves a purchase of $50,000?"}) as res:
        body = "".join(res.iter_text())
    events = [line.split(": ", 1)[1] for line in body.splitlines() if line.startswith("event: ")]
    assert events[-1] == "answer"
    assert events.count("step") >= 5 and "error" not in events


def test_api_key_is_enforced_everywhere(settings, fake_graph):
    secured = settings.model_copy(update={"api_key": SecretStr("secret-123")})
    client = TestClient(create_app(secured, graph=fake_graph, counts=(1, 1)))
    q = {"question": "hi"}
    assert client.post("/chat", json=q).status_code == 401
    assert client.post("/chat", json=q, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/chat", json=q, headers={"X-API-Key": "secret-123"}).status_code == 200
    assert client.post("/policypilot/invoke", json={"input": q}).status_code == 401


def test_llm_outage_becomes_503_not_500(settings):
    class BrokenGraph:
        def invoke(self, *args, **kwargs):
            raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))

    client = TestClient(create_app(settings, graph=BrokenGraph(), counts=(1, 1)), raise_server_exceptions=False)
    res = client.post("/chat", json={"question": "hi"})
    assert res.status_code == 503
    assert "request_id" in res.json()


def test_langserve_playground_and_invoke(client):
    assert client.get("/policypilot/playground/").status_code == 200
    res = client.post("/policypilot/invoke", json={"input": {"question": "What is the minimum password length?"}})
    assert res.status_code == 200
    assert res.json()["output"]["outcome"] == "answered"
