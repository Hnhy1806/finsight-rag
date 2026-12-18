"""Load a PDF into one record per page, keeping the metadata needed for citations."""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_pdf(
    pdf_path: str | Path,
    company: str,
    fiscal_year: int,
    doc_type: str = "10-K",
) -> list[dict]:
    """Extract raw text from every page of a PDF.

    Returns one record per page. `page` is the 1-based PDF page number,
    which is what we cite. No cleaning or filtering happens here.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    import pymupdf  # imported here so modules that only need the JSONL helpers (e.g. the app) don't need it

    records = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            text = page.get_text("text")
            records.append({
                "document": pdf_path.name,
                "company": company,
                "fiscal_year": fiscal_year,
                "doc_type": doc_type,
                "page": page.number + 1,          # PyMuPDF is 0-based
                "text": text,
                "char_count": len(text.strip()),
            })

    empty = sum(1 for r in records if r["char_count"] == 0)
    logger.info("Loaded %d pages from %s (%d empty)", len(records), pdf_path.name, empty)
    return records


def save_jsonl(records: list[dict], out_path: str | Path) -> None:
    """Write records to JSON Lines: one JSON object per line."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    """Read records back from a JSON Lines file."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]