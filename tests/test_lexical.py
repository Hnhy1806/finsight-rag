"""Tests for BM25 keyword search and rank fusion. Run with: pytest -v"""
import math

import pytest

from finsight.lexical import BM25, reciprocal_rank_fusion, tokenize

TEXTS = ["Azure revenue grew", "Revenue revenue fell", "Cash flow"]


# --- tokenize ---

def test_tokenize_keeps_numbers_and_codes_whole():
    tokens = tokenize("Form 10-K, Item 1A: revenue was $245,122 million, up 17.95%.")
    for expected in ["form", "10-k", "item", "1a", "revenue", "245,122", "million", "up", "17.95"]:
        assert expected in tokens


def test_tokenize_drops_stopwords_and_possessive_s():
    assert tokenize("What was the revenue of Microsoft's cloud?") == ["revenue", "microsoft", "cloud"]


# --- BM25 ---

def test_score_matches_hand_calculation():
    # "azure" is in 1 of 3 chunks. Chunk lengths 3, 3, 2 -> average 8/3.
    idf = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1)
    length_norm = 1.5 * (1 - 0.75 + 0.75 * 3 / (8 / 3))
    expected = idf * 1 * (1.5 + 1) / (1 + length_norm)
    scores = BM25(TEXTS).scores("azure")
    assert scores[0] == pytest.approx(expected)
    assert scores[1] == scores[2] == 0


def test_rare_word_counts_more_than_common_word():
    index = BM25(["azure growth", "revenue growth", "revenue cash", "revenue margin"])
    assert index.idf["azure"] > index.idf["revenue"]


def test_repeated_word_helps_with_diminishing_returns():
    index = BM25(["revenue x y z", "revenue revenue y z", "cash x y z"])
    once, twice, _ = index.scores("revenue")
    assert once < twice < 2 * once


def test_search_orders_results_and_skips_zero_scores():
    hits = BM25(TEXTS).search("azure revenue")
    assert hits[0][0] == 0                          # has both words
    assert {i for i, _ in hits} == {0, 1}           # "Cash flow" shares no word
    assert hits[0][1] > hits[1][1]


def test_no_matching_words_returns_nothing():
    index = BM25(TEXTS)
    assert index.search("cryptocurrency") == []
    assert index.search("what was the") == []       # only stopwords


def test_empty_index_is_rejected():
    with pytest.raises(ValueError):
        BM25([])


# --- reciprocal rank fusion ---

def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d", "a"]], k=60)
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)
    assert max(fused, key=fused.get) == "a"         # in both lists beats top of one
