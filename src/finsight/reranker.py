"""Re-order retrieved chunks with a cross-encoder: retrieve broadly, then rank carefully.

The retriever (vector, BM25 or hybrid) scores each chunk without reading it together
with the question, which is fast but rough. A cross-encoder reads the pair
[question, chunk] as one input and outputs a relevance score. That is more accurate
but too slow for every chunk, so it only re-sorts the retriever's top candidates:

    question -> retriever: top 20 -> cross-encoder: 20 pairs -> top 5 -> LLM
"""
from __future__ import annotations

import logging

from finsight.config import RERANK_CANDIDATES

logger = logging.getLogger(__name__)

RERANKERS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",   # ~90 MB, fast
    "bge": "BAAI/bge-reranker-base",                    # ~1.1 GB, slower
}
DEFAULT_RERANKER = RERANKERS["bge"]       # the Phase 16 winner


def load_reranker(model_name: str = DEFAULT_RERANKER):
    """Load a cross-encoder (downloaded once, then cached by Hugging Face)."""
    from sentence_transformers import CrossEncoder   # heavy import, only when needed
    logger.info("Loading reranker %s", model_name)
    return CrossEncoder(model_name)


def rerank(model, question: str, chunks: list[dict], top_k: int | None = None) -> list[dict]:
    """Score every (question, chunk) pair and return the chunks best first.

    Each returned chunk gets `rerank_score` (higher = more relevant; the scale depends
    on the model, so only compare scores from the same model) and keeps its old rank
    as `retrieval_rank`, so you can see what the reranker moved. Input is not modified.
    """
    if not chunks:
        return []
    scores = model.predict([(question, c["text"]) for c in chunks])
    reranked = [{**c, "retrieval_rank": c.get("rank"), "rerank_score": float(s)}
                for c, s in zip(chunks, scores)]
    reranked.sort(key=lambda c: -c["rerank_score"])          # stable: ties keep retrieval order
    reranked = reranked[:top_k] if top_k else reranked
    for rank, chunk in enumerate(reranked, start=1):
        chunk["rank"] = rank
    return reranked


class RerankingRetriever:
    """Wraps a Retriever: same retrieve() interface, so the RAG pipeline needs no change.

    Filters, fallback, min_score and mode are passed through to the inner retriever,
    which returns `candidates` chunks; the reranker then keeps the best top_k.
    """

    def __init__(self, retriever, model, candidates: int = RERANK_CANDIDATES):
        self.retriever = retriever
        self.model = model
        self.candidates = candidates

    def retrieve(self, question: str, top_k: int = 5, **kwargs) -> list[dict]:
        pool = self.retriever.retrieve(question, top_k=max(self.candidates, top_k), **kwargs)
        results = rerank(self.model, question, pool, top_k)
        logger.info("Reranked %d candidates to %d for %r", len(pool), len(results), question)
        return results
