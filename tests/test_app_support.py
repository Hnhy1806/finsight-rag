"""Tests for the app helpers. No Streamlit, no models, no API calls."""
from datetime import date, timedelta

from finsight.app_support import (
    SAMPLE_QUESTIONS, DailyCounter, load_samples, save_samples, to_payload, validate_question,
)


def test_daily_counter_stops_at_the_limit_and_resets_the_next_day():
    day = [date(2026, 12, 17)]
    counter = DailyCounter(limit=2, today=lambda: day[0])
    assert counter.try_consume() and counter.try_consume()
    assert not counter.try_consume() and counter.remaining == 0
    day[0] += timedelta(days=1)
    assert counter.remaining == 2 and counter.try_consume()


def test_validate_question():
    assert validate_question("  ") == "Please type a question."
    assert "under 10 characters" in validate_question("x" * 11, max_chars=10)
    assert validate_question("What was revenue?") is None


RESULT = {
    "question": "Revenue?", "answer": "Revenue was $331,839 million [MSFT FY2026, p. 50].", "found": True,
    "error": None,
    "sources": [{"label": "Microsoft FY2026 10-K, p. 50 (Item 8)", "source": "MSFT FY2026", "page": 50,
                 "chunk_ids": ["c1"], "text": "Revenue 331,839"}],
    "citation_check": {"valid": True, "invalid_sources": [], "unsupported_numbers": []},
    "calculations": [{"ok": True, "message": "growth_rate = 17.79%"}, {"ok": False, "message": "refused"}],
    "analysis": {"reasons": ["company chosen: Microsoft"]},
    "retrieved": [{"rank": 1, "company": "Microsoft", "page": 50, "item": "Item 8", "score": 0.8,
                   "rerank_score": 0.9, "chunk_id": "c1", "text": "Revenue 331,839" * 30}],
    "cost_usd": 0.001,
}


def test_payload_keeps_what_the_app_shows_and_adds_the_rewrite_cost():
    payload = to_payload(RESULT, rewrite={"queries_used": ["Revenue?", "total revenue"], "cost_usd": 0.0001},
                         seconds=2.345)
    assert payload["sources"][0]["label"].startswith("Microsoft FY2026 10-K, p. 50")
    assert payload["calculations"] == ["growth_rate = 17.79%"]           # refused calculations left out
    assert len(payload["retrieved"][0]["preview"]) == 200
    assert payload["search_queries"] == ["Revenue?", "total revenue"]
    assert abs(payload["cost_usd"] - 0.0011) < 1e-9 and payload["seconds"] == 2.3


def test_sample_answers_round_trip(tmp_path):
    payloads = {"Revenue?": to_payload(RESULT)}
    save_samples(payloads, tmp_path / "samples.json")
    assert load_samples(tmp_path / "samples.json") == payloads
    assert load_samples(tmp_path / "missing.json") == {}


def test_sample_questions_are_complete():
    assert len(SAMPLE_QUESTIONS) == 6
    assert all({"label", "question", "company"} <= set(s) for s in SAMPLE_QUESTIONS)
