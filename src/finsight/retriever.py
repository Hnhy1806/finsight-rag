"""Turn a question into ranked, filtered evidence chunks. No LLM here."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from finsight.embeddings import DEFAULT_MODEL, embed_query, load_model
from finsight.vector_store import VectorStore

logger = logging.getLogger(__name__)

# A filter maps a metadata field to: one value, a list of allowed values,
# or a function that returns True for values to keep.
Filters = dict[str, Any]

EXCLUDE_EXHIBITS: Filters = {"item": lambda item: not str(item).startswith("Exhibit")}

# Retrieval score below which a chunk is treated as off-topic junk.
# Calibrated in Phase 8 on 13 questions: answerable 0.682-0.786, unanswerable 0.511-0.719.
# The ranges overlap, so this does NOT detect unanswerable questions; the prompt does.
RETRIEVAL_MIN_SCORE = 0.65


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

    def __init__(self, model, store: VectorStore):
        self.model = model
        self.store = store

    @classmethod
    def from_saved(cls, store_dir: str | Path, model_name: str = DEFAULT_MODEL) -> "Retriever":
        """Load the embedding model and a saved vector store built with that same model."""
        return cls(load_model(model_name), VectorStore.load(store_dir, expected_model=model_name))

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        min_score: float | None = None,
        filters: Filters | None = None,
        fallback: bool = False,
    ) -> list[dict]:
        """Return up to top_k chunks, best first, each with `rank` and `score` added.

        With fallback=True, if the filters leave fewer than top_k chunks, the free
        places are filled from an unfiltered search, so a wrong filter costs
        relevance instead of removing the answer. Filled chunks get filtered=False.
        """
        if not question.strip():
            raise ValueError("question is empty")

        # Post-filtering: with filters, rank ALL chunks first (cheap at our size),
        # otherwise a filter could remove every one of a small candidate set.
        pool = self.store.index.ntotal if filters else top_k
        candidates = self.store.search(embed_query(self.model, question), top_k=pool)

        results = [c for c in candidates if matches_filters(c, filters)]
        if min_score is not None:
            results = [r for r in results if r["score"] >= min_score]
        results = results[:top_k]
        for r in results:
            r["filtered"] = bool(filters)

        if fallback and filters and len(results) < top_k:
            seen = {r["chunk_id"] for r in results}
            for extra in self.retrieve(question, top_k, min_score, filters=None):
                if len(results) >= top_k:
                    break
                if extra["chunk_id"] not in seen:
                    results.append({**extra, "filtered": False})

        for rank, result in enumerate(results, start=1):
            result["rank"] = rank
        logger.info("Retrieved %d chunks for %r (filters=%s, min_score=%s)",
                    len(results), question, list((filters or {}).keys()), min_score)
        return results


def results_table(results: list[dict], snippet_chars: int = 90) -> pd.DataFrame:
    """A readable table of retrieval results for notebooks and debugging."""
    return pd.DataFrame([
        {
            "rank": r["rank"],
            "score": round(r["score"], 3),
            "page": r["page"],
            "item": r["item"],
            "chunk_id": r["chunk_id"],
            "snippet": r["text"][:snippet_chars].replace("\n", " "),
        }
        for r in results
    ])