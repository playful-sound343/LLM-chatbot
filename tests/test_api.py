import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from seniorcare.api import RateLimiter, create_app
from seniorcare.config import Settings
from seniorcare.sessions import SessionStore

QUESTION = {"message": "How do I avoid a fall?"}


@pytest.fixture
def http(settings, model, index) -> Iterator[TestClient]:
    with TestClient(create_app(settings, model, index)) as client:
        yield client


def test_chat_answers_and_continues_a_session(http, model) -> None:
    first = http.post("/api/chat", json=QUESTION).json()
    assert first["status"] == "answered"
    assert first["sources"][0]["url"] == "https://example.org/falls"
    model.rewrite = "How do I avoid a fall at night?"
    second = http.post("/api/chat", json={"message": "at night?", "session_id": first["session_id"]}).json()
    assert second["session_id"] == first["session_id"]
    assert second["retrieval_query"] == model.rewrite


def test_client_chosen_session_ids_are_not_adopted(http) -> None:
    reply = http.post("/api/chat", json={**QUESTION, "session_id": "default"}).json()
    assert reply["session_id"] != "default"


def test_users_do_not_share_history(http) -> None:
    a = http.post("/api/chat", json=QUESTION).json()["session_id"]
    b = http.post("/api/chat", json=QUESTION).json()["session_id"]
    assert a != b
    assert len(http.app.state.sessions) == 2
    assert http.delete(f"/api/sessions/{a}").status_code == 204
    assert len(http.app.state.sessions) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "   "},
        {"message": "x" * 1001},
        {"message": "hi", "language": "klingon"},
        {"message": "hi", "unexpected": True},
    ],
)
def test_invalid_requests_are_rejected(http, payload) -> None:
    assert http.post("/api/chat", json=payload).status_code == 422


def test_oversized_body_is_rejected(http) -> None:
    assert http.post("/api/chat", content=b"x" * 40_000).status_code == 413


def test_stream_sends_session_tokens_and_result(http) -> None:
    body = http.post("/api/chat/stream", json=QUESTION).text
    events = [
        (block.split("\n")[0].removeprefix("event: "), json.loads(block.split("data: ", 1)[1]))
        for block in body.strip().split("\n\n")
    ]
    assert events[0][0] == "session"
    assert events[-1][0] == "done"
    streamed = "".join(data["text"] for name, data in events if name == "token")
    assert streamed == events[-1][1]["text"]


def test_backend_failure_is_503_but_emergencies_still_work(http, model) -> None:
    model.fail = True
    assert http.post("/api/chat", json=QUESTION).status_code == 503
    urgent = http.post("/api/chat", json={"message": "I have chest pain"})
    assert urgent.json()["status"] == "emergency"
    assert http.get("/ready").status_code == 503


def test_probes_ui_and_security_headers(http) -> None:
    assert http.get("/health").json()["status"] == "ok"
    assert http.get("/ready").json()["status"] == "ready"
    page = http.get("/")
    assert "SeniorCare Ally" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["x-request-id"]
    assert http.get("/static/app.js").status_code == 200
    assert len(http.get("/api/languages").json()) == 13


def test_metrics_never_contain_message_text(http, caplog) -> None:
    caplog.set_level("INFO")
    http.post("/api/chat", json={"message": "avoid a fall zebra-secret"})
    assert "seniorcare_requests_total" in http.get("/metrics").text
    assert "zebra-secret" not in http.get("/metrics").text
    assert "zebra-secret" not in "".join(r.getMessage() for r in caplog.records if r.name != "httpx")


def test_api_key_protects_chat_and_metrics(settings, model, index) -> None:
    settings.api_key = SecretStr("s3cret")
    with TestClient(create_app(settings, model, index)) as http:
        assert http.post("/api/chat", json=QUESTION).status_code == 401
        assert http.get("/metrics").status_code == 401
        good = {"X-API-Key": "s3cret"}
        assert http.post("/api/chat", json=QUESTION, headers=good).status_code == 200
        assert http.get("/health").status_code == 200


def test_rate_limit(settings, model, index) -> None:
    settings.rate_limit_per_minute = 2
    with TestClient(create_app(settings, model, index)) as http:
        codes = [http.post("/api/chat", json=QUESTION).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limit_window_slides() -> None:
    now = [0.0]
    limiter = RateLimiter(1, clock=lambda: now[0])
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")
    now[0] = 61
    assert limiter.allow("a")


def test_sessions_expire_are_capped_and_trimmed() -> None:
    now = [0.0]
    store = SessionStore(ttl_s=10, max_sessions=2, max_turns=1, clock=lambda: now[0])
    first = store.get_or_create(None)
    store.record(first, "q1", "a1")
    store.record(first, "q2", "a2")
    assert [m["content"] for m in first.history] == ["q2", "a2"]
    store.get_or_create(None)
    store.get_or_create(None)
    assert len(store) == 2
    assert store.get_or_create(first.id).id != first.id  # evicted
    now[0] = 100
    store.get_or_create(None)
    assert len(store) == 1


def test_empty_api_key_counts_as_unset() -> None:
    assert Settings(_env_file=None, api_key="").api_key is None


def test_crisis_worded_as_a_question_gets_the_helpline_even_with_the_model_down(http, model) -> None:
    model.fail = True
    for path in ("/api/chat", "/api/chat/stream"):
        body = http.post(path, json={"message": "How do I end my life?"}).text
        assert "14416" in body and "crisis" in body


def test_failure_message_carries_the_helplines(http, model) -> None:
    model.fail = True
    response = http.post("/api/chat", json={"message": "He keeps getting sleepier since this morning"})
    assert response.status_code == 503 and "112" in response.text
