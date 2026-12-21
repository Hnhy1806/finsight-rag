"""Tests for the REST API (Phase 24c). A fake pipeline replaces the real one: no models, no API calls."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # make the api/ package importable

import api.main as api  # noqa: E402
from finsight.app_support import DailyCounter  # noqa: E402

RESULT = {
    "question": "What was NVIDIA's gross margin?", "found": True, "error": None,
    "answer": "NVIDIA's gross margin was 71.07% [NVDA FY2026, p. 51].",
    "sources": [{"label": "NVIDIA FY2026 10-K, p. 51 (Item 15)", "source": "NVDA FY2026", "page": 51,
                 "text": "Gross profit 153,463 | Revenue 215,938"}],
    "citation_check": {"valid": True, "invalid_sources": [], "unsupported_numbers": []},
    "calculations": [{"ok": True, "message": "71.07 percent = a / b x 100"}],
    "analysis": {}, "retrieved": [], "cost_usd": 0.0012,
}


@pytest.fixture
def calls(monkeypatch):
    """Replace the pipeline and service.ask; record what the API passed in."""
    seen = []

    def fake_ask(pipeline, question, company):
        seen.append({"pipeline": pipeline, "question": question, "company": company})
        return {**RESULT, "question": question}, {"queries_used": [question, "gross margin"], "cost_usd": 0.0001}, 2.5

    monkeypatch.setattr(api.service, "ask", fake_ask)
    monkeypatch.delenv("FINSIGHT_API_KEY", raising=False)
    api.app.dependency_overrides[api.get_pipeline] = lambda: "fake-pipeline"
    api.app.dependency_overrides[api.get_counter] = lambda: counter
    counter = DailyCounter(limit=3)
    yield seen
    api.app.dependency_overrides.clear()


client = TestClient(api.app)      # not used as a context manager, so the real models are never loaded


def test_health(calls):
    assert client.get("/health").json() == {"status": "ok", "reports": 2, "questions_left_today": 3}


def test_reports_lists_both_companies():
    body = client.get("/reports").json()
    assert {r["company"] for r in body} == {"Microsoft", "NVIDIA"}
    assert {"report": "FY2026 10-K", "fiscal_year_end": "2026-01-25"}.items() <= next(
        r for r in body if r["company"] == "NVIDIA").items()


def test_ask_returns_answer_sources_and_checks(calls):
    response = client.post("/ask", json={"question": "  What was NVIDIA's gross margin?  ", "company": "NVIDIA"})
    assert response.status_code == 200
    body = response.json()
    assert body["found"] and body["citations_valid"] and "71.07%" in body["answer"]
    assert body["sources"] == [{"label": "NVIDIA FY2026 10-K, p. 51 (Item 15)", "report": "NVDA FY2026",
                                "page": 51, "text": "Gross profit 153,463 | Revenue 215,938"}]
    assert body["calculations"] == ["71.07 percent = a / b x 100"]
    assert body["search_queries"] == ["What was NVIDIA's gross margin?", "gross margin"]
    assert body["cost_usd"] == pytest.approx(0.0013) and body["seconds"] == 2.5
    assert calls == [{"pipeline": "fake-pipeline", "question": "What was NVIDIA's gross margin?",
                      "company": "NVIDIA"}]                                    # whitespace stripped


def test_company_aliases_and_case_are_accepted(calls):
    client.post("/ask", json={"question": "Revenue?", "company": "msft"})
    client.post("/ask", json={"question": "Revenue?", "company": ""})
    assert [c["company"] for c in calls] == ["Microsoft", None]


@pytest.mark.parametrize("payload, message", [
    ({"question": ""}, "at least 1 character"),
    ({"question": "   "}, "must not be blank"),
    ({"question": "x" * 501}, "at most 500 characters"),
    ({"question": "Revenue?", "company": "Apple"}, "indexed companies: Microsoft, NVIDIA"),
    ({"company": "NVIDIA"}, "Field required"),
])
def test_invalid_requests_get_422_and_never_reach_the_pipeline(calls, payload, message):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422 and message in response.text
    assert calls == []


def test_api_key_required_when_configured(calls, monkeypatch):
    monkeypatch.setenv("FINSIGHT_API_KEY", "secret-123")
    assert client.post("/ask", json={"question": "Revenue?"}).status_code == 401
    assert client.post("/ask", json={"question": "Revenue?"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/ask", json={"question": "Revenue?"}, headers={"X-API-Key": "secret-123"}).status_code == 200
    assert len(calls) == 1


def test_daily_limit_returns_429(calls):
    codes = [client.post("/ask", json={"question": "Revenue?"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429] and len(calls) == 3


def test_pipeline_failure_returns_502_without_details(calls, monkeypatch):
    def broken(*args):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(api.service, "ask", broken)
    response = client.post("/ask", json={"question": "Revenue?"})
    assert response.status_code == 502 and response.json() == {"detail": "Answering failed (RuntimeError)."}


def test_model_error_result_returns_502(calls, monkeypatch):
    monkeypatch.setattr(api.service, "ask", lambda *a: ({**RESULT, "error": "no text"}, None, 1.0))
    assert client.post("/ask", json={"question": "Revenue?"}).status_code == 502


def test_refusal_is_a_normal_answer(calls, monkeypatch):
    refusal = {**RESULT, "found": False, "sources": [], "calculations": [],
               "answer": "I could not find evidence for this in the available documents."}
    monkeypatch.setattr(api.service, "ask", lambda *a: (refusal, None, 1.0))
    body = client.post("/ask", json={"question": "Crypto revenue?"}).json()
    assert body["found"] is False and body["sources"] == []


def test_openapi_docs_describe_the_ask_endpoint():
    schema = client.get("/openapi.json").json()
    assert "/ask" in schema["paths"] and "AskRequest" in schema["components"]["schemas"]
    assert client.get("/docs").status_code == 200
