"""Keyword search with BM25, written out so every part of the formula is visible.

BM25 scores a chunk for a query by adding, for each query word found in the chunk:

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_len / avg_len))

- tf: how often the word appears in the chunk. More is better, but with diminishing
  returns (k1 controls how fast it saturates).
- idf: how rare the word is across all chunks. "azure" is worth more than "revenue".
- chunk_len / avg_len: long chunks contain more words by chance, so they are
  penalised a little (b controls how much).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# Letters/digits, optionally joined by - . , inside a token: keeps "10-k", "1a",
# "17.95" and "245,122" whole. Trailing punctuation is not part of a token.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.,][a-z0-9]+)*")

# Short on purpose: only words that carry no meaning for finding evidence.
# Words like "revenue", "increase" or "not" are kept.
STOPWORDS = frozenset("""
a an and are as at be by did do does for from had has have how in is it its of on or
s that the this to was were what when which who why will with
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase, split into tokens, drop stopwords. Numbers and codes stay whole."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """A BM25 index over a list of texts (one per chunk, in store order)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        if not texts:
            raise ValueError("cannot build a BM25 index from no texts")
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(t)) for t in texts]       # tf per chunk
        self.lengths = np.array([sum(c.values()) for c in self.term_counts], dtype=float)
        self.avg_length = max(self.lengths.mean(), 1.0)
        self.n_docs = len(texts)
        doc_freq = Counter(term for counts in self.term_counts for term in counts)
        # "+ 1" inside the log keeps idf positive even for words in most chunks.
        self.idf = {term: math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
                    for term, df in doc_freq.items()}

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for the query (0 where no query word appears)."""
        scores = np.zeros(self.n_docs)
        length_norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg_length)
        for term in set(tokenize(query)):
            if term not in self.idf:
                continue                       # word never appears in the document
            tf = np.array([counts.get(term, 0) for counts in self.term_counts], dtype=float)
            scores += self.idf[term] * tf * (self.k1 + 1) / (tf + length_norm)
        return scores

    def search(self, query: str, top_k: int | None = None) -> list[tuple[int, float]]:
        """(chunk position, score) pairs, best first. Chunks with score 0 are left out."""
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")
        hits = [(int(i), float(scores[i])) for i in order if scores[i] > 0]
        return hits[:top_k] if top_k else hits


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Merge ranked lists of ids: each id gets the sum of 1 / (k + rank) over the lists.

    Only ranks are used, never raw scores, so lists with incomparable score scales
    (cosine 0-1, BM25 0-30) can be merged. k = 60 is the value from the original
    RRF paper; it stops the top rank of one list from dominating everything.
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (k + rank)
    return fused
