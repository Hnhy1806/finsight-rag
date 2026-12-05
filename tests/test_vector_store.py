"""Tests for the FAISS vector store. Run with: pytest -v"""
import numpy as np
import pytest

from finsight.embeddings import cosine_scores
from finsight.vector_store import VectorStore

MODEL = "BAAI/bge-small-en-v1.5"


def unit_vectors(n: int, dim: int = 384, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def store():
    emb = unit_vectors(50)
    chunks = [{"chunk_id": f"c{i:02d}", "page": i + 1, "text": f"chunk {i}"} for i in range(50)]
    return VectorStore.build(emb, chunks, MODEL), emb


def test_matches_numpy_search(store):
    vs, emb = store
    query = unit_vectors(1, seed=1)[0]
    scores = cosine_scores(query, emb)
    expected = np.argsort(-scores)[:5]

    results = vs.search(query, top_k=5)
    assert [r["chunk_id"] for r in results] == [f"c{i:02d}" for i in expected]
    assert np.allclose([r["score"] for r in results], scores[expected], atol=1e-5)


def test_scores_are_sorted(store):
    vs, _ = store
    scores = [r["score"] for r in vs.search(unit_vectors(1, seed=2)[0], top_k=10)]
    assert scores == sorted(scores, reverse=True)


def test_top_k_larger_than_index(store):
    vs, _ = store
    assert len(vs.search(unit_vectors(1, seed=3)[0], top_k=500)) == 50


def test_rejects_wrong_query_dimensions(store):
    vs, _ = store
    with pytest.raises(ValueError):
        vs.search(np.ones(128, dtype=np.float32))


def test_rejects_misaligned_chunks():
    with pytest.raises(ValueError):
        VectorStore.build(unit_vectors(5), [{"chunk_id": "only one"}], MODEL)


def test_save_and_reload_gives_same_results(store, tmp_path):
    vs, _ = store
    vs.save(tmp_path / "store")
    reloaded = VectorStore.load(tmp_path / "store", expected_model=MODEL)
    query = unit_vectors(1, seed=4)[0]
    assert vs.search(query) == reloaded.search(query)
    assert sorted(p.name for p in (tmp_path / "store").iterdir()) == [
        "chunks.jsonl", "index.faiss", "manifest.json"]


def test_load_refuses_other_model(store, tmp_path):
    vs, _ = store
    vs.save(tmp_path / "store")
    with pytest.raises(ValueError):
        VectorStore.load(tmp_path / "store", expected_model="some-other-model")