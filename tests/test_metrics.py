"""Tests for the Phase 19 metrics. A fake judge client means no API calls."""
from types import SimpleNamespace

import pytest

from finsight.metrics import (
    agreement, failure_type, final_judgments, make_judge, parse_judge_reply, retrieval_scores,
)


def chunk(page, doc="MSFT_FY2026_10K.pdf"):
    return {"page": page, "document": doc, "fiscal_year": 2026, "text": f"text {page}"}


RETRIEVED = [chunk(38), chunk(37), chunk(85), chunk(12), chunk(50)]


def test_retrieval_scores_hand_calculated():
    # expected pages 37 and 50: both in the top 5, first at rank 2; 2 of 5 chunks on them
    scores = retrieval_scores([37, 50], RETRIEVED, k=5)
    assert scores == {"hit": 1.0, "recall": 1.0, "precision": 0.4, "reciprocal_rank": 0.5}
    top1 = retrieval_scores([37, 50], RETRIEVED, k=1)
    assert top1["hit"] == 0.0 and top1["recall"] == 0.0 and top1["reciprocal_rank"] == 0.5


def test_recall_counts_each_expected_page_once():
    scores = retrieval_scores([37, 99], [chunk(37), chunk(37)], k=2)
    assert scores["recall"] == 0.5 and scores["precision"] == 1.0


def test_expected_page_can_name_its_report():
    mixed = [chunk(37), chunk(37, "NVDA_FY2026_10K.pdf")]
    assert retrieval_scores(["NVDA FY2026 p. 37"], mixed, k=2)["reciprocal_rank"] == 0.5


def test_unanswerable_questions_have_no_retrieval_score():
    with pytest.raises(ValueError):
        retrieval_scores([], RETRIEVED, k=5)


def test_agreement_and_kappa():
    human = ["correct", "correct", "wrong", "partial"]
    judge = ["correct", "correct", "wrong", "wrong"]
    result = agreement(human, judge)
    assert result["n"] == 4 and result["exact"] == 0.75
    assert 0 < result["kappa"] < 1
    assert result["confusion"] == {"human partial / judge wrong": 1}
    assert agreement(["correct"] * 3, ["correct"] * 3)["kappa"] == 1.0


def test_parse_judge_reply_and_faithfulness_rule():
    reply = ('```json\n{"correctness": "correct", "unsupported_claims": ["Revenue was $1"], "faithful": true, '
             '"completeness": "complete", "relevant": true, "reason": "ok"}\n```')
    verdict = parse_judge_reply(reply)
    assert verdict["faithful"] is False          # a listed unsupported claim overrides "faithful": true
    with pytest.raises(ValueError):
        parse_judge_reply('{"correctness": "great", "completeness": "complete"}')


class FakeClient:
    def __init__(self, text):
        self.text, self.messages, self.requests = text, self, []

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)],
                               usage=SimpleNamespace(input_tokens=3000, output_tokens=300))


ROW = {"id": "fact_01", "question": "Revenue?", "ground_truth": "$331,839 million",
       "answer": "Revenue was $331,839 million [MSFT FY2026, p. 50].", "expected_pages": [50]}


def test_judge_sends_question_reference_answer_and_passages():
    client = FakeClient('{"correctness": "correct", "unsupported_claims": [], "faithful": true, '
                        '"completeness": "complete", "relevant": true, "reason": "matches"}')
    verdict = make_judge(client, model="claude-sonnet-5-5")(ROW, [chunk(50)])
    sent = client.requests[0]["messages"][0]["content"]
    assert "Reference answer: $331,839 million" in sent and "[MSFT FY2026 |" in sent and "| p. 50 |" in sent
    assert verdict["correctness"] == "correct" and verdict["faithful"] and verdict["cost_usd"] > 0


def test_judge_failure_is_recorded_not_raised():
    verdict = make_judge(FakeClient("no json"), model="claude-sonnet-5-5")(ROW, [])
    assert verdict["correctness"] is None and verdict["error"]


def test_failure_types():
    row = {"id": "x", "expected_pages": [37], "retrieval_hit": False, "found": True}
    assert failure_type(row, "correct") is None
    assert failure_type(row, "wrong") == "retrieval"
    assert failure_type({**row, "retrieval_hit": True, "found": False}, "wrong") == "over-cautious refusal"
    assert failure_type({**row, "retrieval_hit": True}, "partial") == "generation"
    assert failure_type(row, "wrong", label_issues={"x"}) == "label"
    assert failure_type({**row, "expected_pages": []}, "wrong") is None


def test_final_judgments_later_files_override(tmp_path):
    header = "id,judgment\n"
    (tmp_path / "judgments_v1_hybrid_bge.csv").write_text(header + "a,correct\nb,wrong\n")
    (tmp_path / "judgments_rewrite.csv").write_text("setup,id,judgment\nllm,b,partial\nnone,a,wrong\n")
    (tmp_path / "judgments_multi.csv").write_text("run,id,judgment\nmulti,c,correct\n")
    result = final_judgments(tmp_path)
    assert {k: v["judgment"] for k, v in result.items()} == {"a": "correct", "b": "partial", "c": "correct"}
    assert result["c"]["same_text"] and not result["a"]["same_text"]


def test_judge_sees_the_fiscal_year_end_like_the_answering_model():
    from finsight.metrics import _format_passages
    c = {**chunk(37), "company": "Microsoft", "doc_type": "10-K", "period_end": "2026-06-30", "item": "Item 7"}
    assert _format_passages([c]).startswith(
        "[MSFT FY2026 | Microsoft 10-K, fiscal year ended June 30, 2026 | p. 37 | Item 7]")


def test_judge_sees_long_chunks_in_full():
    # Phase 21: 2,000-character chunks were cut at 1,500 characters for the judge
    from finsight.metrics import _format_passages
    long_chunk = {**chunk(40), "text": "x" * 1990 + " END"}
    assert _format_passages([long_chunk]).endswith(" END")
