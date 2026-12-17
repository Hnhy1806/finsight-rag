"""Tests for the evaluation runner. A fake pipeline means no API calls."""
import pandas as pd
import pytest

from finsight.evaluation import (
    compare_modes, evaluate_one, evaluate_retrieval, first_hit_rank, judgment_sheet,
    load_eval_set, load_judgments, retrieval_metrics, run_eval, save_results, summarize_by_type,
)
from finsight.rag_pipeline import NOT_FOUND


class FakeRAG:
    """Returns a canned pipeline result per question."""
    def __init__(self, answers):
        self.answers = answers

    def answer(self, question):
        text, pages = self.answers[question]
        retrieved = [{"page": p, "rank": i, "chunk_id": f"DOC_p{p:03d}_c00", "score": 0.8 - i / 100}
                     for i, p in enumerate(pages, start=1)]
        return {"answer": text, "found": text != NOT_FOUND, "retrieved": retrieved,
                "citation_check": {"cited_pages": pages[:1], "valid": True, "invalid_pages": [],
                                   "unsupported_numbers": [], "uncited_sentences": []},
                "truncated": False, "error": None, "output_tokens": 100,
                "cost_usd": 0.0003, "model": "fake"}


ITEMS = [
    {"id": "fact_01", "type": "fact", "question": "Revenue?", "ground_truth": "$331,839 million",
     "expected_pages": [37, 50], "needs_calculation": False},
    {"id": "seg_02", "type": "segment", "question": "Azure growth?", "ground_truth": "41%",
     "expected_pages": [34], "needs_calculation": False},
    {"id": "una_03", "type": "unanswerable", "question": "Apple revenue?", "ground_truth": "NOT IN DOCUMENT",
     "expected_pages": [], "needs_calculation": False},
]
RAG = FakeRAG({
    "Revenue?": ("Revenue was $331,839 million [p. 50].", [38, 50, 85]),
    "Azure growth?": (NOT_FOUND, [38, 39, 85]),
    "Apple revenue?": (NOT_FOUND, [37]),
})


def test_first_hit_rank():
    retrieved = [{"page": 38, "rank": 1}, {"page": 50, "rank": 2}]
    assert first_hit_rank([37, 50], retrieved) == 2
    assert first_hit_rank([34], retrieved) is None


def test_answerable_hit_and_miss():
    hit, miss = evaluate_one(RAG, ITEMS[0]), evaluate_one(RAG, ITEMS[1])
    assert hit["retrieval_hit"] and hit["hit_rank"] == 2 and hit["found"]
    assert miss["retrieval_hit"] is False and miss["hit_rank"] is None and not miss["found"]
    assert hit["refused_correctly"] is None


def test_unanswerable_scored_by_refusal_not_retrieval():
    row = evaluate_one(RAG, ITEMS[2])
    assert row["retrieval_hit"] is None
    assert row["refused_correctly"] is True


def test_summary_by_type():
    summary = summarize_by_type(run_eval(RAG, ITEMS))
    assert summary.loc["fact", "retrieval_hit_rate"] == 1.0
    assert summary.loc["segment", "retrieval_hit_rate"] == 0.0
    assert summary.loc["unanswerable", "refused_correctly_rate"] == 1.0


def test_judgment_round_trip(tmp_path):
    rows = run_eval(RAG, ITEMS)
    path = judgment_sheet(rows, tmp_path / "judgments.csv")
    sheet = pd.read_csv(path, dtype=str)
    sheet.loc[sheet["id"] == "fact_01", "judgment"] = "Correct"
    sheet.loc[sheet["id"] == "seg_02", "judgment"] = "wrong"
    sheet.to_csv(path, index=False)
    judgments = load_judgments(path)
    assert judgments == {"fact_01": "correct", "seg_02": "wrong"}
    summary = summarize_by_type(rows, judgments)
    assert summary.loc["fact", "correct"] == 1 and summary.loc["segment", "wrong"] == 1


def test_invalid_judgment_rejected(tmp_path):
    path = judgment_sheet(run_eval(RAG, ITEMS[:1]), tmp_path / "j.csv")
    sheet = pd.read_csv(path, dtype=str)
    sheet["judgment"] = "maybe"
    sheet.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_judgments(path)


def test_save_and_load(tmp_path):
    rows = run_eval(RAG, ITEMS)
    path = save_results(rows, tmp_path, "fake")
    assert path.name.endswith("_fake.jsonl")
    assert [r["id"] for r in load_eval_set(path)] == ["fact_01", "seg_02", "una_03"]

def test_results_keep_citation_details():
    row = evaluate_one(RAG, ITEMS[0])
    assert row["invalid_pages"] == [] and row["unsupported_numbers"] == [] and row["uncited_sentences"] == []


def test_results_keep_retrieved_chunk_ids_and_scores():
    row = evaluate_one(RAG, ITEMS[0])
    assert row["retrieved_chunk_ids"] == ["DOC_p038_c00", "DOC_p050_c00", "DOC_p085_c00"]
    assert row["retrieved_scores"] == [0.79, 0.78, 0.77]


# --- retrieval-only evaluation (Phase 15) ---

class FakeRetriever:
    """Returns fixed pages per (question, mode) and records the calls."""
    PAGES = {("Revenue?", "vector"): [38, 50, 85], ("Revenue?", "hybrid"): [50, 38, 85],
             ("Azure growth?", "vector"): [38, 39, 85], ("Azure growth?", "hybrid"): [39, 34, 85]}

    def __init__(self):
        self.calls = []

    def retrieve(self, question, mode, **kwargs):
        self.calls.append((question, mode, kwargs))
        return [{"page": p, "rank": i, "chunk_id": f"DOC_p{p:03d}_c00"}
                for i, p in enumerate(self.PAGES[(question, mode)], start=1)]


def test_evaluate_retrieval_skips_unanswerable_questions():
    retriever = FakeRetriever()
    rows = evaluate_retrieval(retriever, ITEMS, mode="vector")
    assert [r["id"] for r in rows] == ["fact_01", "seg_02"]
    assert [r["hit_rank"] for r in rows] == [2, None]
    assert all(q != "Apple revenue?" for q, _, _ in retriever.calls)


def test_evaluate_retrieval_uses_analyzer_filters_with_fallback():
    retriever = FakeRetriever()
    analyzer = lambda q: {"filters": {"item": "Item 7"}, "reasons": ["x"], "unknown_company": None}
    evaluate_retrieval(retriever, ITEMS[:1], mode="vector", analyzer=analyzer)
    _, _, kwargs = retriever.calls[0]
    assert kwargs["filters"] == {"item": "Item 7"} and kwargs["fallback"] is True


def test_retrieval_metrics_and_mode_comparison():
    retriever = FakeRetriever()
    rows = (evaluate_retrieval(retriever, ITEMS, mode="vector")
            + evaluate_retrieval(retriever, ITEMS, mode="hybrid"))
    metrics = retrieval_metrics(rows)
    assert metrics.loc["vector", "hit_at_k"] == 0.5
    assert metrics.loc["vector", "mrr"] == pytest.approx((1 / 2 + 0) / 2)
    assert metrics.loc["hybrid", "hit_at_k"] == 1.0
    assert metrics.loc["hybrid", "mrr"] == pytest.approx((1 + 1 / 2) / 2)
    changed = compare_modes(rows, "vector", "hybrid")
    assert list(changed.index) == ["fact_01", "seg_02"]


def test_retrieval_rows_have_label_and_timing():
    rows = evaluate_retrieval(FakeRetriever(), ITEMS, mode="hybrid", label="hybrid+fake")
    assert {r["mode"] for r in rows} == {"hybrid+fake"}
    assert all(r["seconds"] >= 0 for r in rows)
    assert "avg_seconds" in retrieval_metrics(rows).columns


def test_answer_rows_do_not_carry_over_a_previous_rewrite():
    class RetrieverWithRewrite:
        last_rewrite = {"queries_used": ["an old question"]}
    rag = FakeRAG({"Revenue?": ("Revenue was $331,839 million [p. 50].", [50])})
    rag.retriever = RetrieverWithRewrite()
    assert evaluate_one(rag, ITEMS[0])["rewrite"] is None


# --- two reports (Phase 18) ---

def test_expected_page_can_name_its_report():
    from finsight.evaluation import first_hit_rank
    retrieved = [{"page": 37, "rank": 1, "document": "MSFT_FY2026_10K.pdf", "fiscal_year": 2026},
                 {"page": 37, "rank": 2, "document": "NVDA_FY2026_10K.pdf", "fiscal_year": 2026}]
    assert first_hit_rank(["NVDA FY2026 p. 37"], retrieved) == 2
    assert first_hit_rank([37], retrieved) == 1


def test_attribution_checks_the_companies_cited():
    from finsight.evaluation import cited_companies
    result = {"passages": [{"document": "MSFT_FY2026_10K.pdf", "fiscal_year": 2026, "company": "Microsoft"},
                           {"document": "NVDA_FY2026_10K.pdf", "fiscal_year": 2026, "company": "NVIDIA"}],
              "citation_check": {"cited_sources": ["NVDA FY2026 p. 40", "NVDA FY2026 p. 51"]}}
    assert cited_companies(result) == ["NVIDIA"]


# --- retrieval through the pipeline (Phase 21) ---

def test_evidence_hit_looks_for_the_reference_figures_in_the_chunk_text():
    from finsight.evaluation import evaluate_pipeline_retrieval, evidence_numbers
    assert evidence_numbers("$182,935 million (about $182.9 billion) in fiscal year 2026") == {182935.0, 182.9}

    class RetrievalOnly:
        def retrieve_only(self, question, company=None):
            return {"retrieved": [{"page": 53, "rank": 1, "chunk_id": "c1", "text": "Net cash from operations 182,935"},
                                  {"page": 53, "rank": 2, "chunk_id": "c2", "text": "Other lines 1,234"}],
                    "analysis": None, "unknown_company": False}
    items = [{"id": "f", "type": "fact", "question": "q", "ground_truth": "$182,935 million", "expected_pages": [53]},
             {"id": "g", "type": "fact", "question": "q", "ground_truth": "$99,999 million", "expected_pages": [53]},
             {"id": "u", "type": "unanswerable", "question": "q", "ground_truth": "NOT IN DOCUMENT", "expected_pages": []}]
    rows = evaluate_pipeline_retrieval(RetrievalOnly(), items, label="c1000")
    assert [(r["id"], r["hit"], r["evidence_hit"]) for r in rows] == [("f", True, True), ("g", True, False)]
    assert rows[0]["context_chars"] == len("Net cash from operations 182,935") + len("Other lines 1,234")
