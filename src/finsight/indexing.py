"""Index several reports into one vector store: PDF -> pages -> chunks -> embeddings.

The same steps as Phases 3-7 and 13, run per document and then combined:

    for each report:  load_pdf -> clean_pages -> chunk_pages + build_table_chunks
    all reports:      embed every chunk -> one FAISS store (chunk ids stay unique,
                      because they start with the document name)
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from finsight.chunking import chunk_pages
from finsight.config import DOCUMENTS, PROCESSED_DIR, RAW_DIR
from finsight.document_loader import load_pdf, save_jsonl
from finsight.tables import build_table_chunks
from finsight.text_cleaning import clean_pages

logger = logging.getLogger(__name__)


def process_document(spec: dict, raw_dir: Path = RAW_DIR, out_dir: Path | None = PROCESSED_DIR,
                     chunk_size: int = 1000, overlap: int = 150) -> dict:
    """Pages, text chunks and table chunks for one report, with its metadata on every record.

    chunk_size / overlap apply to text chunks only; table chunks are one labelled row
    group each and stay the same (Phase 21 varies text chunks only).
    """
    pdf = Path(raw_dir) / spec["pdf"]
    records = load_pdf(pdf, spec["company"], spec["fiscal_year"], spec.get("doc_type", "10-K"))
    for record in records:
        record["period_end"] = spec.get("period_end")
    pages = clean_pages(records)
    text_chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    table_chunks = build_table_chunks(pdf, pages)
    if out_dir is not None:
        stem = pdf.stem
        save_jsonl(pages, Path(out_dir) / f"{stem}_clean.jsonl")
        save_jsonl(text_chunks, Path(out_dir) / f"{stem}_chunks.jsonl")
        save_jsonl(table_chunks, Path(out_dir) / f"{stem}_table_chunks.jsonl")
    logger.info("%s: %d pages, %d text chunks, %d table chunks",
                pdf.name, len(pages), len(text_chunks), len(table_chunks))
    return {"spec": spec, "pages": pages, "text_chunks": text_chunks, "table_chunks": table_chunks}


def summary(documents: list[dict]) -> list[dict]:
    """One row per report, for checking the result before embedding."""
    rows = []
    for doc in documents:
        chunks = doc["text_chunks"] + doc["table_chunks"]
        items = Counter(c["item"] for c in chunks)
        rows.append({
            "pdf": doc["spec"]["pdf"],
            "pages": len(doc["pages"]),
            "text_chunks": len(doc["text_chunks"]),
            "table_chunks": len(doc["table_chunks"]),
            "pages_without_item": sum(1 for p in doc["pages"] if not p["item"]),
            "risk_factor_chunks": items.get("Item 1A", 0),
        })
    return rows


def build_combined_store(model, model_name: str | None = None, documents: list[dict] | None = None,
                         specs: list[dict] = DOCUMENTS):
    """Embed all chunks of all reports into one VectorStore."""
    from finsight.embeddings import DEFAULT_MODEL, embed_texts
    from finsight.vector_store import VectorStore

    documents = documents or [process_document(spec) for spec in specs]
    chunks = [c for doc in documents for c in doc["text_chunks"] + doc["table_chunks"]]
    ids = [c["chunk_id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids across documents")
    embeddings = embed_texts(model, [c["text"] for c in chunks])
    return VectorStore.build(embeddings, chunks, model_name or DEFAULT_MODEL)
