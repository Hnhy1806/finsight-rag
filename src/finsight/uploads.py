"""Phase 24d: answer questions about a 10-K the user uploads, for that session only.

Flow (the app drives it; every step is a plain function so it can be tested):

    error = validate_upload(data)                    # size and "is it a PDF?"
    report = check_upload(data)                      # quality gate (Phase 24a) on a temporary copy
    spec = upload_spec(company, ticker, year, end)   # what the user confirmed
    store = build_upload_store(report, spec, model)  # relabel chunks, embed, in-memory FAISS index
    rag = upload_pipeline(base_rag, store, spec)     # the evaluated pipeline, pointed at that index

Privacy: the PDF is written to a temporary file only while the gate reads it and is deleted
straight away. The index lives in the visitor's session memory and is never saved or shared;
it disappears when the session ends.
"""
from __future__ import annotations

import copy
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from finsight.app_support import DailyCounter
from finsight.config import DOCUMENTS
from finsight.quality import QualityReport, check_report

MAX_UPLOAD_MB = float(os.getenv("FINSIGHT_MAX_UPLOAD_MB", "20"))
MAX_UPLOAD_PAGES = int(os.getenv("FINSIGHT_MAX_UPLOAD_PAGES", "250"))
UPLOADS_PER_SESSION = int(os.getenv("FINSIGHT_UPLOADS_PER_SESSION", "2"))
DAILY_UPLOAD_LIMIT = int(os.getenv("FINSIGHT_DAILY_UPLOAD_LIMIT", "20"))

TICKER_RE = re.compile(r"^[A-Z]{2,6}$")          # citation codes are 2-6 capital letters ("AAPL FY2026")
BUILT_IN_COMPANIES = tuple(d["company"] for d in DOCUMENTS)


def validate_upload(data: bytes, max_mb: float = MAX_UPLOAD_MB) -> str | None:
    """An error message for a file that can't be processed, or None."""
    if not data:
        return "The file is empty."
    if len(data) > max_mb * 1024 * 1024:
        return f"The file is {len(data) / 1024 / 1024:.1f} MB; the limit is {max_mb:g} MB."
    if not data[:1024].lstrip().startswith(b"%PDF"):
        return "This doesn't look like a PDF file."
    return None


def check_upload(data: bytes, max_pages: int = MAX_UPLOAD_PAGES) -> QualityReport:
    """Run the quality gate on an uploaded PDF. The temporary copy is deleted afterwards."""
    with tempfile.TemporaryDirectory(prefix="finsight_upload_") as directory:
        path = Path(directory) / "UPLOAD_FY0_10K.pdf"
        path.write_bytes(data)
        return check_report(path, max_pages=max_pages)


def suggest_ticker(company: str | None) -> str:
    """A default citation code from the company name ('Apple' -> 'APPLE', 'Coca-Cola' -> 'COCACO').
    The user should replace it with the real ticker."""
    letters = re.sub(r"[^A-Za-z]", "", company or "").upper()
    return (letters[:6] if len(letters) >= 2 else "DOC")


def iso_date(text: str | None) -> str | None:
    """'September 27, 2026' -> '2026-09-27'; None if it can't be read."""
    if not text:
        return None
    for fmt in ("%B %d, %Y", "%b. %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(" ".join(text.split()), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def upload_spec(company: str, ticker: str, fiscal_year: int, fiscal_year_end: str | None) -> dict:
    """The uploaded report's entry, in the same shape as config.DOCUMENTS. Raises ValueError on bad input."""
    company, ticker = company.strip(), ticker.strip().upper()
    if not company:
        raise ValueError("Please enter the company name.")
    if not TICKER_RE.match(ticker):
        raise ValueError("The ticker must be 2-6 letters (used in citations such as [AAPL FY2026, p. 12]).")
    if company.lower() in {c.lower() for c in BUILT_IN_COMPANIES}:
        raise ValueError(f"{company} is already built in; choose it in 'Ask about' instead.")
    if not 1990 <= int(fiscal_year) <= 2100:
        raise ValueError("Please enter the fiscal year as a four-digit year.")
    return {"pdf": f"{ticker}_FY{int(fiscal_year)}_10K.pdf", "company": company, "fiscal_year": int(fiscal_year),
            "doc_type": "10-K", "period_end": iso_date(fiscal_year_end) or fiscal_year_end, "aliases": [ticker]}


def relabel_chunks(chunks: list[dict], spec: dict) -> list[dict]:
    """Copies of the gate's chunks carrying the confirmed company, year and file name.

    The file name matters: citation codes ("AAPL FY2026") and chunk ids are derived from it.
    """
    new_stem = Path(spec["pdf"]).stem
    relabelled = []
    for chunk in chunks:
        old_stem = Path(chunk["document"]).stem
        relabelled.append({**chunk, "document": spec["pdf"], "company": spec["company"],
                           "fiscal_year": spec["fiscal_year"], "period_end": spec["period_end"],
                           "chunk_id": chunk["chunk_id"].replace(old_stem, new_stem, 1)})
    return relabelled


def build_upload_store(report: QualityReport, spec: dict, model, progress=None, batch_size: int = 32):
    """Embed the uploaded report's chunks into an in-memory VectorStore.

    progress: optional callback(done, total), so the app can show a progress bar.
    """
    import numpy as np

    from finsight.embeddings import DEFAULT_MODEL, embed_texts
    from finsight.vector_store import VectorStore

    chunks = relabel_chunks(report.text_chunks + report.table_chunks, spec)
    if not chunks:
        raise ValueError("The report produced no text chunks.")
    vectors = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors.append(embed_texts(model, [c["text"] for c in batch]))
        if progress:
            progress(min(start + batch_size, len(chunks)), len(chunks))
    return VectorStore.build(np.vstack(vectors), chunks, DEFAULT_MODEL)


def upload_pipeline(base_rag, store, spec: dict):
    """The evaluated pipeline with the same models and settings, searching only the uploaded report.

    The embedding model, reranker, query rewriter and API client are shared with the main
    pipeline, so nothing is loaded twice.
    """
    from finsight.query_analysis import make_analyzer
    from finsight.retriever import Retriever

    rag = copy.copy(base_rag)
    retriever = copy.copy(base_rag.retriever)                 # RewritingRetriever: rewriter + reranker
    inner = base_rag.retriever.retriever
    retriever.retriever = Retriever(inner.model, store, mode=inner.mode)
    retriever.last_rewrite = None
    rag.retriever = retriever
    rag.analyzer = make_analyzer(store.chunks, documents=[spec], other_companies=BUILT_IN_COMPANIES)
    return rag


def new_upload_counter() -> DailyCounter:
    return DailyCounter(DAILY_UPLOAD_LIMIT)
