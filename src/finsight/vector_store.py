"""A small FAISS vector store: the index finds rows, our own JSONL holds the chunks."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

from finsight.document_loader import load_jsonl, save_jsonl

logger = logging.getLogger(__name__)


class VectorStore:
    """Exact cosine-similarity search over normalized embeddings.

    Row i of the FAISS index is chunk i of `chunks`. That alignment is the
    one thing that must never break, so build/load both check it.
    """

    def __init__(self, index: faiss.Index, chunks: list[dict], model_name: str):
        if index.ntotal != len(chunks):
            raise ValueError(f"index has {index.ntotal} vectors but there are {len(chunks)} chunks")
        self.index = index
        self.chunks = chunks
        self.model_name = model_name

    @classmethod
    def build(cls, embeddings: np.ndarray, chunks: list[dict], model_name: str) -> "VectorStore":
        """Create an exact inner-product index. With unit vectors, inner product = cosine."""
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        logger.info("Built index: %d vectors, %d dimensions", index.ntotal, index.d)
        return cls(index, chunks, model_name)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]:
        """Return the top_k chunks most similar to an already-embedded query."""
        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.index.d:
            raise ValueError(f"query has {query.shape[1]} dimensions, index has {self.index.d}")
        scores, rows = self.index.search(query, min(top_k, self.index.ntotal))
        return [
            {**self.chunks[row], "score": float(score)}
            for score, row in zip(scores[0], rows[0])
            if row != -1                                   # FAISS pads with -1 when short
        ]

    def save(self, directory: str | Path) -> None:
        """Write index.faiss, chunks.jsonl and manifest.json into one folder."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        save_jsonl(self.chunks, directory / "chunks.jsonl")
        manifest = {"model_name": self.model_name, "dimensions": self.index.d,
                    "num_vectors": self.index.ntotal, "index_type": type(self.index).__name__}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        logger.info("Saved vector store to %s", directory)

    @classmethod
    def load(cls, directory: str | Path, expected_model: str | None = None) -> "VectorStore":
        """Load a saved store. Refuses if it was built with a different embedding model."""
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        if expected_model and manifest["model_name"] != expected_model:
            raise ValueError(
                f"store was built with {manifest['model_name']}, not {expected_model}"
            )
        index = faiss.read_index(str(directory / "index.faiss"))
        chunks = load_jsonl(directory / "chunks.jsonl")
        return cls(index, chunks, manifest["model_name"])