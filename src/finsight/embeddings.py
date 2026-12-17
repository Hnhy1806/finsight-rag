"""Embed chunks and queries, with a local Sentence Transformers model or the Voyage API.

Both kinds of model are used through the same two functions, embed_texts (documents)
and embed_query (questions), so the rest of the pipeline does not care which one it is.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# BGE models were trained with this instruction in front of *queries* (not documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# Phase 22: the models compared. Local ones run on your computer; API ones are called over the network.
EMBEDDING_MODELS = {
    "bge-small": "BAAI/bge-small-en-v1.5",     # local, 384 dimensions (the original choice)
    "bge-base": "BAAI/bge-base-en-v1.5",       # local, 768 dimensions, same family
    "voyage-finance": "voyage-finance-2",      # API, 1,024 dimensions, trained on financial text
}


class VoyageEmbedder:
    """Voyage AI embeddings behind the same interface as a local model.

    Voyage embeds documents and queries differently (input_type), which plays the
    role of the BGE query prefix. Rate-limit errors are retried with growing pauses,
    because new accounts can have low limits.
    """

    def __init__(self, model_name: str, client=None, batch_size: int = 32, max_retries: int = 12,
                 min_interval: float = 0.0):
        if client is None:
            import voyageai                                # only needed for API models
            from finsight.config import VOYAGE_API_KEY
            if not VOYAGE_API_KEY:
                raise RuntimeError("VOYAGE_API_KEY is not set. Add it to your .env file.")
            client = voyageai.Client(api_key=VOYAGE_API_KEY)
        self.client, self.model_name = client, model_name
        self.batch_size, self.max_retries = batch_size, max_retries
        self.min_interval = min_interval                   # seconds between requests (low rate limits)
        self.tokens = 0                                    # billed tokens, for the cost table
        self._last_call = 0.0
        self._query_cache: dict[str, np.ndarray] = {}      # the same question is embedded once

    def _embed(self, texts: list[str], input_type: str) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            for attempt in range(self.max_retries):
                pause = self.min_interval - (time.monotonic() - self._last_call)
                if pause > 0:
                    time.sleep(pause)
                try:
                    self._last_call = time.monotonic()
                    result = self.client.embed(batch, model=self.model_name, input_type=input_type)
                    break
                except Exception as exc:                   # noqa: BLE001
                    if "rate" not in str(exc).lower() and "429" not in str(exc):
                        raise
                    wait = min(2 ** attempt, 60)
                    logger.warning("Voyage rate limit; waiting %ss", wait)
                    time.sleep(wait)
            else:
                raise RuntimeError("Voyage rate limit: too many retries")
            vectors.extend(result.embeddings)
            self.tokens += getattr(result, "total_tokens", 0) or 0
        array = np.array(vectors, dtype=np.float32)
        return array / np.linalg.norm(array, axis=1, keepdims=True)   # unit length -> dot = cosine

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "document")

    def embed_query(self, query: str) -> np.ndarray:
        if query not in self._query_cache:
            self._query_cache[query] = self._embed([query], "query")[0]
        return self._query_cache[query]


def load_model(model_name: str = DEFAULT_MODEL):
    """Load an embedding model: a Voyage API model by name ("voyage-..."), otherwise a
    local Sentence Transformers model (downloaded on first use, then cached)."""
    if model_name.startswith("voyage"):
        logger.info("Using Voyage API model %s", model_name)
        return VoyageEmbedder(model_name)
    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    logger.info("Loading embedding model %s", model_name)
    return SentenceTransformer(model_name, device="cpu")


def embed_texts(model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed documents. Returns a (n_texts, dim) float32 array of unit-length vectors."""
    if hasattr(model, "embed_documents"):                  # API model
        return model.embed_documents(texts)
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
    if hasattr(model, "embed_query"):                      # API model: its own query mode
        return model.embed_query(query)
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