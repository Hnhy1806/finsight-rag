"""Plain-Python helpers for the Streamlit app (Phase 23), kept out of app.py so they can be tested.

- usage limits that protect the API budget (a daily cap shared by everyone, a per-session cap)
- question validation
- turning a pipeline result into a small, JSON-friendly payload for display and for
  pre-computed sample answers
"""
from __future__ import annotations

import json
import os
import threading
from datetime import date
from pathlib import Path

DAILY_LIMIT = int(os.getenv("FINSIGHT_DAILY_LIMIT", "200"))       # questions per day, whole app
SESSION_LIMIT = int(os.getenv("FINSIGHT_SESSION_LIMIT", "15"))    # questions per visitor session
MAX_QUESTION_CHARS = int(os.getenv("FINSIGHT_MAX_QUESTION_CHARS", "500"))

COMPANY_CHOICES = {"Both companies": None, "Microsoft": "Microsoft", "NVIDIA": "NVIDIA"}

# Sample questions shown as buttons. Their answers are pre-computed once
# (scripts/build_sample_answers.py) so clicking them costs nothing.
SAMPLE_QUESTIONS = [
    {"label": "Microsoft revenue", "question": "What was Microsoft's total revenue in fiscal year 2026?",
     "company": "Microsoft"},
    {"label": "Operating margin (calculated)", "question": "What was Microsoft's operating margin in fiscal year 2026?",
     "company": "Microsoft"},
    {"label": "Compare revenue growth",
     "question": "Which company had faster revenue growth in fiscal year 2026, Microsoft or NVIDIA?", "company": None},
    {"label": "NVIDIA export-control risks",
     "question": "What risks does NVIDIA describe related to export controls on sales to China?", "company": "NVIDIA"},
    {"label": "Trap: unnamed customers", "question": "Which companies are NVIDIA's two largest customers?",
     "company": "NVIDIA"},
    {"label": "Not in the reports", "question": "What was Microsoft's cryptocurrency revenue?",
     "company": "Microsoft"},
]


class DailyCounter:
    """A question counter shared by all visitors, reset every day. Thread-safe."""

    def __init__(self, limit: int = DAILY_LIMIT, today=date.today):
        self.limit, self._today = limit, today
        self._day, self._count = today(), 0
        self._lock = threading.Lock()

    def try_consume(self) -> bool:
        """Count one question if the daily limit allows it; False when the limit is reached."""
        with self._lock:
            if self._today() != self._day:
                self._day, self._count = self._today(), 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True

    @property
    def remaining(self) -> int:
        with self._lock:
            return self.limit if self._today() != self._day else max(self.limit - self._count, 0)


def validate_question(question: str, max_chars: int = MAX_QUESTION_CHARS) -> str | None:
    """An error message for an unusable question, or None if it can be asked."""
    if not question or not question.strip():
        return "Please type a question."
    if len(question) > max_chars:
        return f"Please keep questions under {max_chars} characters (this one has {len(question)})."
    return None


def to_payload(result: dict, rewrite: dict | None = None, seconds: float | None = None) -> dict:
    """The parts of a pipeline result the app shows, small enough to save as JSON."""
    check = result.get("citation_check") or {}
    return {
        "question": result["question"],
        "answer": result["answer"],
        "found": result["found"],
        "error": result.get("error"),
        "sources": [{"label": s["label"], "source": s.get("source"), "page": s["page"], "text": s["text"]}
                    for s in result.get("sources", [])],
        "citations_valid": check.get("valid"),
        "citation_issues": {
            "invalid_sources": check.get("invalid_sources", []),
            "unsupported_numbers": [{"number": u["number"], "sentence": u["sentence"]}
                                    for u in check.get("unsupported_numbers", [])],
        },
        "calculations": [c.get("message") for c in result.get("calculations", []) if c.get("ok")],
        "analysis": result.get("analysis"),
        "retrieved": [{"rank": r.get("rank"), "company": r.get("company"), "page": r.get("page"),
                       "item": r.get("item"), "score": r.get("score"), "rerank_score": r.get("rerank_score"),
                       "chunk_id": r.get("chunk_id"), "preview": (r.get("text") or "")[:200]}
                      for r in result.get("retrieved", [])],
        "search_queries": (rewrite or {}).get("queries_used", []),
        "cost_usd": result.get("cost_usd", 0.0) + ((rewrite or {}).get("cost_usd") or 0.0),
        "seconds": round(seconds, 1) if seconds is not None else None,
    }


def save_samples(payloads: dict[str, dict], path: str | Path) -> None:
    Path(path).write_text(json.dumps(payloads, indent=1), encoding="utf-8")


def load_samples(path: str | Path) -> dict[str, dict]:
    """Pre-computed sample answers keyed by question; empty if the file does not exist."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
