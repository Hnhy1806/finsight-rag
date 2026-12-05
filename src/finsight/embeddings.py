"""Embed chunks with a local Sentence Transformers model and run semantic search with numpy."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# BGE models were trained with this instruction in front of *queries* (not documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model(model_name: str = DEFAULT_MODEL):
    """Load a Sentence Transformers model (downloads it on first use, then cached)."""
    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    logger.info("Loading embedding model %s", model_name)
    return SentenceTransformer(model_name, device="cpu")


def embed_texts(model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed documents. Returns a (n_texts, dim) float32 array of unit-length vectors."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,   # unit length -> dot product == cosine similarity
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return vectors.astype(np.float32)


def embed_query(model, query: str, prefix: str = QUERY_PREFIX) -> np.ndarray:
    """Embed one search query (with the model's query instruction). Returns shape (dim,)."""
    vector = model.encode(
        prefix + query, normalize_embeddings=True, convert_to_numpy=True
    )
    return vector.astype(np.float32)


def cosine_scores(query_vector: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query against every row. Assumes all vectors are normalized."""
    return embeddings @ query_vector


def search(
    query: str,
    model,
    embeddings: np.ndarray,
    chunks: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Return the top_k most similar chunks, each with a `score` field added."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings are not aligned")
    scores = cosine_scores(embed_query(model, query), embeddings)
    top = np.argsort(-scores)[:top_k]          # indices of the highest scores
    return [{**chunks[i], "score": float(scores[i])} for i in top]


def save_embeddings(embeddings: np.ndarray, chunk_ids: list[str], path: str | Path) -> None:
    """Save vectors together with their chunk_ids so the order can be verified on load."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, embeddings=embeddings, chunk_ids=np.array(chunk_ids))


def load_embeddings(path: str | Path, chunks: list[dict]) -> np.ndarray:
    """Load cached vectors and check they line up with `chunks` exactly."""
    data = np.load(path)
    if list(data["chunk_ids"]) != [c["chunk_id"] for c in chunks]:
        raise ValueError(f"{path} does not match these chunks; re-embed them")
    return data["embeddings"]