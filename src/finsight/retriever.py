"""Turn a question into ranked, filtered evidence chunks. No LLM here."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from finsight.embeddings import DEFAULT_MODEL, embed_query, load_model
from finsight.lexical import BM25, reciprocal_rank_fusion
from finsight.vector_store import VectorStore

logger = logging.getLogger(__name__)

# A filter maps a metadata field to: one value, a list of allowed values,
# or a function that returns True for values to keep.
Filters = dict[str, Any]

# Filters the fallback never drops: a question about one company must not be
# answered with another company's evidence.
HARD_FILTERS = ("company",)

EXCLUDE_EXHIBITS: Filters = {"item": lambda item: not str(item).startswith("Exhibit")}

# Retrieval score below which a chunk is treated as off-topic junk.
# Calibrated in Phase 8 on 13 questions: answerable 0.682-0.786, unanswerable 0.511-0.719.
# The ranges overlap, so this does NOT detect unanswerable questions; the prompt does.
RETRIEVAL_MIN_SCORE = 0.65

# Retrieval modes (Phase 15):
#   vector - semantic search only (the Phase 8 behaviour, unchanged)
#   bm25   - keyword search only
#   hybrid - top candidates from both, merged with reciprocal rank fusion
MODES = ("vector", "bm25", "hybrid")
HYBRID_CANDIDATES = 20   # how many chunks each method contributes to the fusion
RRF_K = 60


def matches_filters(chunk: dict, filters: Filters | None) -> bool:
    """True if the chunk passes every condition in `filters`."""
    for field, condition in (filters or {}).items():
        value = chunk.get(field)
        if callable(condition):
            ok = condition(value)
        elif isinstance(condition, (list, tuple, set)):
            ok = value in condition
        else:
            ok = value == condition
        if not ok:
            return False
    return True


class Retriever:
    """Question -> top_k evidence chunks, with optional metadata filters and score threshold."""

    def __init__(self, model, store: VectorStore, mode: str = "vector"):
        self.model = model
        self.store = store
        self.mode = self._check_mode(mode)
        self._bm25: BM25 | None = None

    @classmethod
    def from_saved(cls, store_dir: str | Path, model_name: str = DEFAULT_MODEL,
                   mode: str = "vector") -> "Retriever":
        """Load the embedding model and a saved vector store built with that same model."""
        return cls(load_model(model_name), VectorStore.load(store_dir, expected_model=model_name),
                   mode=mode)

    @staticmethod
    def _check_mode(mode: str) -> str:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        return mode

    @property
    def bm25(self) -> BM25:
        """Keyword index over the same chunks, built on first use (milliseconds at our size)."""
        if self._bm25 is None:
            self._bm25 = BM25([c["text"] for c in self.store.chunks])
        return self._bm25

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        min_score: float | None = None,
        filters: Filters | None = None,
        fallback: bool = False,
        mode: str | None = None,
    ) -> list[dict]:
        """Return up to top_k chunks, best first, each with `rank` and `score` added.

        `score` is always the cosine similarity, whatever the mode. In "bm25" and
        "hybrid" mode each chunk also gets bm25_score, vector_rank, bm25_rank and
        rrf_score, so you can see which method found it. min_score is a cosine
        threshold, so it only applies to the vector side: a chunk found by keywords
        is kept even if its cosine score is low.

        With fallback=True, if the filters leave fewer than top_k chunks, the free
        places are filled from an unfiltered search, so a wrong filter costs
        relevance instead of removing the answer. Filled chunks get filtered=False.
        """
        if not question.strip():
            raise ValueError("question is empty")
        mode = self._check_mode(mode or self.mode)

        if mode == "vector":
            results = self._vector_search(question, top_k, min_score, filters)
        else:
            results = self._keyword_or_hybrid_search(question, top_k, min_score, filters, mode)
        for r in results:
            r["filtered"] = bool(filters)

        # The company is a hard constraint (Phase 18): the fallback relaxes the other
        # filters (e.g. Item 1A) but never fills places with another company's chunks.
        relaxed = {k: v for k, v in (filters or {}).items() if k in HARD_FILTERS} or None
        if fallback and filters and relaxed != filters and len(results) < top_k:
            seen = {r["chunk_id"] for r in results}
            for extra in self.retrieve(question, top_k, min_score, filters=relaxed, mode=mode):
                if len(results) >= top_k:
                    break
                if extra["chunk_id"] not in seen:
                    results.append({**extra, "filtered": False})

        for rank, result in enumerate(results, start=1):
            result["rank"] = rank
        logger.info("Retrieved %d chunks for %r (mode=%s, filters=%s, min_score=%s)",
                    len(results), question, mode, list((filters or {}).keys()), min_score)
        return results

    def _vector_search(self, question, top_k, min_score, filters) -> list[dict]:
        # Post-filtering: with filters, rank ALL chunks first (cheap at our size),
        # otherwise a filter could remove every one of a small candidate set.
        pool = self.store.index.ntotal if filters else top_k
        candidates = self.store.search(embed_query(self.model, question), top_k=pool)
        results = [c for c in candidates if matches_filters(c, filters)]
        if min_score is not None:
            results = [r for r in results if r["score"] >= min_score]
        return results[:top_k]

    def _keyword_or_hybrid_search(self, question, top_k, min_score, filters, mode) -> list[dict]:
        chunks = self.store.chunks
        by_id = {c["chunk_id"]: c for c in chunks}

        # Vector side: rank every chunk, so every chunk has a cosine score to show.
        vector_hits = self.store.search(embed_query(self.model, question), top_k=len(chunks))
        cosine = {h["chunk_id"]: h["score"] for h in vector_hits}
        vector_ids = [h["chunk_id"] for h in vector_hits
                      if matches_filters(h, filters) and (min_score is None or h["score"] >= min_score)]

        # Keyword side: only chunks sharing at least one word with the question.
        keyword_hits = [(chunks[i]["chunk_id"], s) for i, s in self.bm25.search(question)
                        if matches_filters(chunks[i], filters)]
        bm25_score = dict(keyword_hits)
        keyword_ids = [cid for cid, _ in keyword_hits]

        if mode == "bm25":
            fused = {}
            order = keyword_ids[:top_k]
        else:
            fused = reciprocal_rank_fusion(
                [vector_ids[:HYBRID_CANDIDATES], keyword_ids[:HYBRID_CANDIDATES]], k=RRF_K)
            order = sorted(fused, key=lambda cid: -fused[cid])[:top_k]

        vector_rank = {cid: i for i, cid in enumerate(vector_ids, start=1)}
        keyword_rank = {cid: i for i, cid in enumerate(keyword_ids, start=1)}
        return [
            {
                **by_id[cid],
                "score": cosine[cid],
                "bm25_score": bm25_score.get(cid, 0.0),
                "vector_rank": vector_rank.get(cid),
                "bm25_rank": keyword_rank.get(cid),
                "rrf_score": fused.get(cid),
            }
            for cid in order
        ]


def results_table(results: list[dict], snippet_chars: int = 90) -> pd.DataFrame:
    """A readable table of retrieval results for notebooks and debugging."""
    rows = []
    for r in results:
        row = {"rank": r["rank"], "score": round(r["score"], 3)}
        if "bm25_score" in r:                       # bm25 / hybrid mode
            row.update({"bm25": round(r["bm25_score"], 2),
                        "vec_rank": r["vector_rank"], "bm25_rank": r["bm25_rank"]})
        row.update({"page": r["page"], "item": r.get("item"), "chunk_id": r["chunk_id"],
                    "snippet": r["text"][:snippet_chars].replace("\n", " ")})
        rows.append(row)
    return pd.DataFrame(rows)
