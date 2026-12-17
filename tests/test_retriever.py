"""Tests for the retriever. Run with: pytest -v"""
import numpy as np
import pytest

from finsight.embeddings import embed_texts
from finsight.retriever import EXCLUDE_EXHIBITS, Retriever, matches_filters, results_table
from finsight.vector_store import VectorStore


class FakeModel:
    """Maps a few words to fixed directions so results are predictable."""
    VOCAB = {"revenue": [1, 0, 0, 0], "risk": [0, 1, 0, 0], "cash": [0, 0, 1, 0], "policy": [0, 0, 0, 1]}

    def encode(self, text, **kwargs):
        texts = [text] if isinstance(text, str) else text
        vecs = np.array([sum((np.array(v, float) for w, v in self.VOCAB.items() if w in t.lower()),
                             np.full(4, 0.01)) for t in texts])
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs[0] if isinstance(text, str) else vecs


CHUNKS = [
    {"chunk_id": "a", "page": 37, "item": "Item 7", "fiscal_year": 2026, "text": "Revenue increased 18%"},
    {"chunk_id": "b", "page": 39, "item": "Item 7", "fiscal_year": 2026, "text": "Segment revenue grew"},
    {"chunk_id": "c", "page": 21, "item": "Item 1A", "fiscal_year": 2026, "text": "AI risk factors"},
    {"chunk_id": "d", "page": 53, "item": "Item 8", "fiscal_year": 2026, "text": "Cash from operations"},
    {"chunk_id": "e", "page": 102, "item": "Exhibit 19.1", "fiscal_year": 2026, "text": "Trading policy risk"},
]


@pytest.fixture
def retriever():
    model = FakeModel()
    store = VectorStore.build(embed_texts(model, [c["text"] for c in CHUNKS]), CHUNKS, "fake")
    return Retriever(model, store)


# --- matches_filters ---

def test_filter_by_single_value():
    assert matches_filters(CHUNKS[2], {"item": "Item 1A"})
    assert not matches_filters(CHUNKS[0], {"item": "Item 1A"})


def test_filter_by_list_and_function():
    assert matches_filters(CHUNKS[0], {"item": ["Item 7", "Item 8"], "fiscal_year": 2026})
    assert not matches_filters(CHUNKS[4], EXCLUDE_EXHIBITS)


def test_missing_field_does_not_match():
    assert not matches_filters({"chunk_id": "x"}, {"item": "Item 7"})


# --- Retriever ---

def test_ranks_and_scores(retriever):
    results = retriever.retrieve("Why did revenue increase?", top_k=2)
    assert [r["chunk_id"] for r in results][0] in {"a", "b"}
    assert [r["rank"] for r in results] == [1, 2]
    assert results[0]["score"] >= results[1]["score"]


def test_filters_apply_before_top_k(retriever):
    # The best "risk" matches are chunks c and e. Filtering to Item 8 must still
    # find chunk d, even though it ranks near the bottom without the filter.
    results = retriever.retrieve("risk", top_k=1, filters={"item": "Item 8"})
    assert [r["chunk_id"] for r in results] == ["d"]


def test_exclude_exhibits(retriever):
    results = retriever.retrieve("risk policy", top_k=5, filters=EXCLUDE_EXHIBITS)
    assert all(not r["item"].startswith("Exhibit") for r in results)
    assert len(results) == 4


def test_min_score_can_return_nothing(retriever):
    assert retriever.retrieve("revenue", top_k=5, min_score=1.01) == []


def test_empty_question_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_results_table(retriever):
    table = results_table(retriever.retrieve("cash", top_k=3))
    assert list(table.columns) == ["rank", "score", "page", "item", "chunk_id", "snippet"]
    assert table.iloc[0]["page"] == 53

# --- fallback for filters ---

def test_without_fallback_a_narrow_filter_returns_few_results(retriever):
    results = retriever.retrieve("revenue", top_k=3, filters={"item": "Item 8"})
    assert [r["chunk_id"] for r in results] == ["d"]


def test_fallback_fills_free_places_from_unfiltered_search(retriever):
    results = retriever.retrieve("revenue", top_k=3, filters={"item": "Item 8"}, fallback=True)
    assert len(results) == 3
    assert results[0]["chunk_id"] == "d" and results[0]["filtered"]
    assert all(not r["filtered"] for r in results[1:])
    assert {r["chunk_id"] for r in results[1:]} <= {"a", "b"}       # the revenue chunks
    assert [r["rank"] for r in results] == [1, 2, 3]


# --- keyword and hybrid modes (Phase 15) ---

def test_invalid_mode_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("revenue", mode="magic")
    with pytest.raises(ValueError):
        Retriever(retriever.model, retriever.store, mode="magic")


def test_bm25_finds_a_word_the_embedding_model_ignores(retriever):
    # FakeModel has no direction for "segment", so vector search can't tell chunks apart.
    results = retriever.retrieve("segment", top_k=1, mode="bm25")
    assert [r["chunk_id"] for r in results] == ["b"]


def test_hybrid_results_show_both_ranks(retriever):
    results = retriever.retrieve("cash from operations", top_k=3, mode="hybrid")
    top = results[0]
    assert top["chunk_id"] == "d"                   # first in both lists
    assert top["vector_rank"] == 1 and top["bm25_rank"] == 1
    assert top["rrf_score"] > results[1]["rrf_score"]
    assert top["score"] == pytest.approx(1.0, abs=1e-3)   # score stays the cosine similarity


def test_min_score_only_applies_to_the_vector_side(retriever):
    # No chunk reaches cosine 0.99, but chunk e contains the words "trading policy".
    assert retriever.retrieve("trading policy", min_score=0.99) == []
    results = retriever.retrieve("trading policy", top_k=3, min_score=0.99, mode="hybrid")
    assert [r["chunk_id"] for r in results] == ["e"]
    assert results[0]["vector_rank"] is None


def test_filters_apply_in_hybrid_mode(retriever):
    results = retriever.retrieve("revenue risk cash", top_k=5, mode="hybrid",
                                 filters={"item": "Item 7"})
    assert {r["chunk_id"] for r in results} == {"a", "b"}
    assert all(r["filtered"] for r in results)


def test_default_mode_comes_from_constructor(retriever):
    hybrid = Retriever(retriever.model, retriever.store, mode="hybrid")
    assert "rrf_score" in hybrid.retrieve("revenue", top_k=1)[0]
    assert "rrf_score" not in retriever.retrieve("revenue", top_k=1)[0]


def test_results_table_shows_keyword_columns_in_hybrid_mode(retriever):
    table = results_table(retriever.retrieve("cash", top_k=2, mode="hybrid"))
    assert {"bm25", "vec_rank", "bm25_rank"} <= set(table.columns)


# --- the company filter is never relaxed (Phase 18) ---

def test_fallback_keeps_the_company_filter():
    model = FakeModel()
    chunks = [{**c, "company": "Microsoft" if c["chunk_id"] in "ab" else "NVIDIA"} for c in CHUNKS]
    store = VectorStore.build(embed_texts(model, [c["text"] for c in chunks]), chunks, "fake")
    retriever = Retriever(model, store)
    # Item 8 + Microsoft matches nothing: fill from Microsoft only, never from NVIDIA
    results = retriever.retrieve("revenue", top_k=3, filters={"company": "Microsoft", "item": "Item 8"}, fallback=True)
    assert {r["company"] for r in results} == {"Microsoft"} and len(results) == 2
    # Only a company filter: nothing to relax, so no NVIDIA chunks either
    results = retriever.retrieve("risk cash", top_k=5, filters={"company": "Microsoft"}, fallback=True)
    assert {r["company"] for r in results} == {"Microsoft"}
