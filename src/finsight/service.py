"""Build the evaluated FinSight pipeline in one call, for the app and scripts.

Every setting comes from config.py, i.e. the measured choices of Phases 15-22:
hybrid search, bge reranking, LLM query rewriting, 1,000/150 chunks, bge-small
embeddings, company detection and prompt A.
"""
from __future__ import annotations

import time
from pathlib import Path

from finsight.config import (
    COMBINED_STORE, DOCUMENTS, PROJECT_ROOT, QUERY_REWRITER, RERANKER_MODEL, RETRIEVAL_MODE, VECTOR_STORE_DIR,
)

# The deployed app ships its own copy of the vector store (data/ is not in git).
APP_STORE_DIR = PROJECT_ROOT / "app" / "store"


def store_dir() -> Path:
    """The app's bundled store if present, otherwise the one built in data/."""
    return APP_STORE_DIR if (APP_STORE_DIR / "index.faiss").exists() else VECTOR_STORE_DIR / COMBINED_STORE


def build_pipeline(client=None, reranker_model: str | None = RERANKER_MODEL):
    """The full answering pipeline plus its retriever (which records the search queries used)."""
    from finsight.embeddings import DEFAULT_MODEL, load_model
    from finsight.query_analysis import make_analyzer
    from finsight.query_rewriting import RewritingRetriever, glossary_rewrite, make_llm_rewriter, no_rewrite
    from finsight.rag_pipeline import RAGPipeline, get_client
    from finsight.reranker import load_reranker
    from finsight.retriever import Retriever
    from finsight.vector_store import VectorStore

    client = client or get_client()
    store = VectorStore.load(store_dir(), expected_model=DEFAULT_MODEL)
    rewriter = {"llm": lambda: make_llm_rewriter(client), "glossary": lambda: glossary_rewrite,
                "none": lambda: no_rewrite}[QUERY_REWRITER]()
    retriever = RewritingRetriever(
        Retriever(load_model(), store, mode=RETRIEVAL_MODE), rewriter,
        reranker_model=load_reranker(reranker_model) if reranker_model else None,
    )
    rag = RAGPipeline(retriever, client, analyzer=make_analyzer(store.chunks), prompt="A")
    return rag


def ask(rag, question: str, company: str | None = None) -> tuple[dict, dict | None, float]:
    """Answer one question; also return the search queries used and the time taken."""
    retriever = rag.retriever
    if hasattr(retriever, "last_rewrite"):
        retriever.last_rewrite = None
    start = time.perf_counter()
    result = rag.answer(question, company=company) if company else rag.answer(question)
    return result, getattr(retriever, "last_rewrite", None), time.perf_counter() - start


def documents_table() -> list[dict]:
    """The reports in the index, for the app's sidebar."""
    return [{"Company": d["company"], "Report": f"FY{d['fiscal_year']} {d['doc_type']}",
             "Fiscal year ended": d["period_end"]} for d in DOCUMENTS]
