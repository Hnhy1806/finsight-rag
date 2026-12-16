"""Tests for the reranker. A fake cross-encoder means no model download."""
import pytest

from finsight.reranker import RerankingRetriever, rerank


class FakeCrossEncoder:
    """Scores a pair by how many question words appear in the chunk text."""
    def __init__(self):
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        return [sum(w in text.lower() for w in q.lower().split()) for q, text in pairs]


CHUNKS = [
    {"chunk_id": "a", "page": 38, "rank": 1, "text": "Operating expenses table"},
    {"chunk_id": "b", "page": 40, "rank": 2, "text": "Sales and marketing expenses"},
    {"chunk_id": "c", "page": 37, "rank": 3, "text": "Operating expenses increased driven by AI investment"},
]


def test_rerank_reorders_and_keeps_retrieval_rank():
    results = rerank(FakeCrossEncoder(), "why operating expenses increased", CHUNKS)
    assert [r["chunk_id"] for r in results] == ["c", "a", "b"]
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert [r["retrieval_rank"] for r in results] == [3, 1, 2]
    assert results[0]["rerank_score"] > results[1]["rerank_score"]


def test_rerank_cuts_to_top_k_and_does_not_modify_input():
    results = rerank(FakeCrossEncoder(), "operating expenses increased", CHUNKS, top_k=1)
    assert [r["chunk_id"] for r in results] == ["c"]
    assert CHUNKS[2]["rank"] == 3 and "rerank_score" not in CHUNKS[2]


def test_ties_keep_retrieval_order():
    results = rerank(FakeCrossEncoder(), "cryptocurrency", CHUNKS)     # all score 0
    assert [r["chunk_id"] for r in results] == ["a", "b", "c"]


def test_rerank_of_nothing_is_nothing():
    model = FakeCrossEncoder()
    assert rerank(model, "anything", []) == []
    assert model.calls == 0                       # no pointless model call


class FakeRetriever:
    def __init__(self):
        self.kwargs = None

    def retrieve(self, question, top_k=5, **kwargs):
        self.kwargs = {"top_k": top_k, **kwargs}
        return [dict(c) for c in CHUNKS[:top_k]]


def test_reranking_retriever_asks_for_candidates_and_passes_options_through():
    inner = FakeRetriever()
    wrapped = RerankingRetriever(inner, FakeCrossEncoder(), candidates=20)
    results = wrapped.retrieve("operating expenses increased", top_k=2, min_score=0.65,
                               filters={"item": "Item 7"}, fallback=True, mode="hybrid")
    assert inner.kwargs == {"top_k": 20, "min_score": 0.65, "filters": {"item": "Item 7"},
                            "fallback": True, "mode": "hybrid"}
    assert [r["chunk_id"] for r in results] == ["c", "a"]


def test_reranking_retriever_never_asks_for_fewer_than_top_k():
    inner = FakeRetriever()
    RerankingRetriever(inner, FakeCrossEncoder(), candidates=2).retrieve("x", top_k=3)
    assert inner.kwargs["top_k"] == 3
