"""Tests for embeddings and semantic search. Run with: pytest -v"""
import numpy as np
import pytest

from finsight.embeddings import (
    cosine_scores, embed_texts, load_embeddings, load_model, save_embeddings, search,
)


class FakeModel:
    """Tiny stand-in for a real model: maps known words to fixed vectors."""
    VOCAB = {"revenue": [1, 0, 0], "risk": [0, 1, 0], "cash": [0, 0, 1]}

    def encode(self, text, **kwargs):
        texts = [text] if isinstance(text, str) else text
        vecs = np.array([sum((np.array(v, float) for w, v in self.VOCAB.items() if w in t.lower()),
                             np.zeros(3)) for t in texts])
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs[0] if isinstance(text, str) else vecs


CHUNKS = [
    {"chunk_id": "c0", "page": 37, "text": "Revenue increased 18%"},
    {"chunk_id": "c1", "page": 14, "text": "Risk factors"},
    {"chunk_id": "c2", "page": 42, "text": "Cash from operations"},
]


# --- Unit tests: no model download needed ---

def test_cosine_scores_on_unit_vectors():
    emb = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    assert np.allclose(cosine_scores(np.array([1, 0], dtype=np.float32), emb), [1, 0, 0.6])


def test_search_ranks_most_similar_first():
    model = FakeModel()
    emb = embed_texts(model, [c["text"] for c in CHUNKS])
    results = search("What drove revenue?", model, emb, CHUNKS, top_k=2)
    assert results[0]["page"] == 37
    assert results[0]["score"] >= results[1]["score"]
    assert len(results) == 2


def test_search_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        search("revenue", FakeModel(), np.zeros((2, 3), dtype=np.float32), CHUNKS)


def test_save_and_load_round_trip(tmp_path):
    emb = np.random.rand(3, 4).astype(np.float32)
    path = tmp_path / "emb.npz"
    save_embeddings(emb, [c["chunk_id"] for c in CHUNKS], path)
    assert np.array_equal(load_embeddings(path, CHUNKS), emb)


def test_load_detects_wrong_chunks(tmp_path):
    path = tmp_path / "emb.npz"
    save_embeddings(np.zeros((3, 4), dtype=np.float32), ["x", "y", "z"], path)
    with pytest.raises(ValueError):
        load_embeddings(path, CHUNKS)


# --- Integration tests: the real model (downloaded once, ~130 MB) ---

@pytest.fixture(scope="module")
def model():
    return load_model()


def test_real_embeddings_shape_and_norm(model):
    emb = embed_texts(model, ["Revenue increased 18%.", "Azure grew 41%."])
    assert emb.shape == (2, 384)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)


def test_real_model_understands_meaning(model):
    docs = embed_texts(model, [
        "Total revenue increased $50.1 billion driven by growth in Azure.",
        "Our board of directors declared a quarterly dividend.",
    ])
    results = search("Why did sales go up?", model, docs,
                     [{"chunk_id": "a"}, {"chunk_id": "b"}], top_k=2)
    assert results[0]["chunk_id"] == "a"   # "sales go up" ~ "revenue increased", no shared keywords

# --- API embeddings behind the same interface (Phase 22) ---

from types import SimpleNamespace  # noqa: E402

from finsight.embeddings import VoyageEmbedder, embed_query  # noqa: E402


class FakeVoyageClient:
    """Records calls; fails once with a rate-limit error if asked to."""
    def __init__(self, fail_once=False):
        self.calls, self.fail_once = [], fail_once

    def embed(self, texts, model, input_type):
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("429 rate limit exceeded")
        self.calls.append((len(texts), input_type))
        return SimpleNamespace(embeddings=[[3.0, 4.0]] * len(texts), total_tokens=10 * len(texts))


def test_voyage_documents_and_queries_use_their_own_input_type():
    client = FakeVoyageClient()
    model = VoyageEmbedder("voyage-finance-2", client=client, batch_size=2)
    vectors = embed_texts(model, ["a", "b", "c"])
    query = embed_query(model, "revenue?")
    assert vectors.shape == (3, 2) and np.allclose(vectors[0], [0.6, 0.8])     # normalized
    assert np.allclose(query, [0.6, 0.8])
    assert client.calls == [(2, "document"), (1, "document"), (1, "query")]
    assert model.tokens == 40


def test_voyage_retries_rate_limits(monkeypatch):
    import finsight.embeddings as emb
    monkeypatch.setattr(emb.time, "sleep", lambda s: None)
    client = FakeVoyageClient(fail_once=True)
    VoyageEmbedder("voyage-finance-2", client=client).embed_documents(["a"])
    assert client.calls == [(1, "document")]


def test_voyage_embeds_each_question_once():
    client = FakeVoyageClient()
    model = VoyageEmbedder("voyage-finance-2", client=client)
    embed_query(model, "revenue?"), embed_query(model, "revenue?")
    assert client.calls == [(1, "query")]
