"""FinSight REST API (Phase 24c): the evaluated pipeline, for programs instead of people.

Run locally from the project root:

    uvicorn api.main:app --reload

then open http://localhost:8000/docs for interactive documentation.

The API adds no RAG logic of its own: like the Streamlit app, it calls finsight.service,
so both interfaces answer with the exact system evaluated in eval/README.md.

    Streamlit app (people) ──┐
                             ├── finsight.service ── pipeline (src/finsight)
    FastAPI (programs)    ───┘
"""
from __future__ import annotations

import logging
import os
import secrets
import sys
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without `pip install -e .`

from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from finsight import service  # noqa: E402
from finsight.app_support import DAILY_LIMIT, MAX_QUESTION_CHARS, DailyCounter, to_payload  # noqa: E402
from finsight.config import DOCUMENTS  # noqa: E402

logger = logging.getLogger("finsight.api")

# Company names and aliases (e.g. "MSFT") that callers may pass, mapped to the indexed name
COMPANY_NAMES = {name.lower(): doc["company"]
                 for doc in DOCUMENTS for name in [doc["company"], *doc.get("aliases", [])]}


# --- request and response shapes (Pydantic checks every request against these) -----------

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS,
                          examples=["What was NVIDIA's gross margin in fiscal year 2026?"])
    company: str | None = Field(default=None, examples=["NVIDIA"],
                                description="Restrict the search to one company. Leave empty to let the "
                                            "question decide (comparisons search each company separately).")

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()

    @field_validator("company")
    @classmethod
    def known_company(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        try:
            return COMPANY_NAMES[value.strip().lower()]
        except KeyError:
            known = sorted({doc["company"] for doc in DOCUMENTS})
            raise ValueError(f"unknown company {value!r}; indexed companies: {', '.join(known)}") from None


class Source(BaseModel):
    label: str = Field(examples=["NVIDIA FY2026 10-K, p. 51 (Item 15)"])
    report: str | None = Field(examples=["NVDA FY2026"])
    page: int = Field(examples=[51])
    text: str = Field(description="The passage the answer used, so the caller can verify it.")


class AskResponse(BaseModel):
    question: str
    answer: str
    found: bool = Field(description="False when the reports don't contain the answer (the system refused).")
    sources: list[Source]
    citations_valid: bool | None = Field(description="Every cited page was retrieved and every number in the "
                                                     "answer appears on its cited page.")
    calculations: list[str] = Field(description="Calculations done in Python by the calculator tool.")
    search_queries: list[str] = Field(description="The question plus the rewritten search queries.")
    cost_usd: float
    seconds: float | None


class Report(BaseModel):
    company: str
    report: str
    fiscal_year: int
    fiscal_year_end: str
    aliases: list[str]


# --- shared resources, provided as dependencies so tests can replace them ----------------

@lru_cache(maxsize=1)
def get_pipeline():
    """Load the models and index once per server process (the API version of st.cache_resource)."""
    return service.build_pipeline()


_counter = DailyCounter(DAILY_LIMIT)
_pipeline_lock = threading.Lock()    # one question at a time: the pipeline keeps per-question state


def get_counter() -> DailyCounter:
    return _counter


def require_api_key(x_api_key: str | None = Header(default=None, description="Needed only if the server "
                                                                              "sets FINSIGHT_API_KEY")) -> None:
    """If FINSIGHT_API_KEY is set, callers must send the same value in the X-API-Key header."""
    expected = os.getenv("FINSIGHT_API_KEY")
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models when the server starts, so the first caller doesn't wait for it.
    # Tests use TestClient without `with`, which skips this and swaps in a fake pipeline.
    get_pipeline()
    yield


app = FastAPI(
    title="FinSight RAG API",
    version="1.0.0",
    description="Questions about Microsoft's and NVIDIA's FY2026 10-K reports, answered only from the "
                "reports, with page-level citations and an automatic citation check.",
    lifespan=lifespan,
)


# --- endpoints -----------------------------------------------------------------------------

@app.get("/health")
def health(counter: DailyCounter = Depends(get_counter)) -> dict:
    """Is the server up? Monitoring tools and hosts call this."""
    return {"status": "ok", "reports": len(DOCUMENTS), "questions_left_today": counter.remaining}


@app.get("/reports", response_model=list[Report])
def reports() -> list[dict]:
    """The reports in the index: what callers can ask about."""
    return [{"company": d["company"], "report": f"FY{d['fiscal_year']} {d['doc_type']}",
             "fiscal_year": d["fiscal_year"], "fiscal_year_end": d["period_end"],
             "aliases": d.get("aliases", [])} for d in DOCUMENTS]


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)],
          responses={401: {"description": "Missing or invalid API key"},
                     429: {"description": "Daily question limit reached"},
                     502: {"description": "The language model call failed"}})
def ask(request: AskRequest, pipeline=Depends(get_pipeline),
        counter: DailyCounter = Depends(get_counter)) -> dict:
    """Answer one question with citations. Costs about $0.001 per question."""
    if not counter.try_consume():
        raise HTTPException(status_code=429, detail="The daily question limit has been reached.")
    try:
        with _pipeline_lock:
            result, rewrite, seconds = service.ask(pipeline, request.question, request.company)
    except Exception as exc:  # noqa: BLE001 - log the traceback, return a short error to the caller
        logger.exception("Answering failed for %r", request.question)
        raise HTTPException(status_code=502, detail=f"Answering failed ({type(exc).__name__}).") from exc

    payload = to_payload(result, rewrite, seconds)
    if payload.get("error"):
        raise HTTPException(status_code=502, detail="The model returned no usable answer.")
    return {
        "question": payload["question"],
        "answer": payload["answer"],
        "found": payload["found"],
        "sources": [{"label": s["label"], "report": s["source"], "page": s["page"], "text": s["text"]}
                    for s in payload["sources"]],
        "citations_valid": payload["citations_valid"],
        "calculations": payload["calculations"],
        "search_queries": payload["search_queries"],
        "cost_usd": payload["cost_usd"],
        "seconds": payload["seconds"],
    }
