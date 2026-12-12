"""Tests for the RAG pipeline. A fake client means no API calls and no cost."""
from types import SimpleNamespace

import pytest

from finsight.rag_pipeline import (
    NOT_FOUND, SYSTEM_PROMPT, RAGPipeline, estimate_cost, format_context, merge_adjacent_chunks,
)


def chunk(page, index, text, rank, score=0.7):
    return {"chunk_id": f"DOC_p{page:03d}_c{index:02d}", "document": "DOC.pdf",
            "company": "Microsoft", "fiscal_year": 2026, "doc_type": "10-K",
            "page": page, "item": "Item 7", "chunk_index": index,
            "text": text, "rank": rank, "score": score}


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, question, top_k, min_score, filters):
        self.calls.append({"top_k": top_k, "min_score": min_score, "filters": filters})
        return [dict(r) for r in self.results]


class FakeClient:
    def __init__(self, reply="Revenue increased 18% [p. 37].", stop_reason="end_turn"):
        self.reply = reply
        self.stop_reason = stop_reason
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.reply)] if self.reply else [],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=2000, output_tokens=300),
        )


# --- merging overlapping neighbours ---

def test_merges_neighbours_without_repeating_overlap():
    a = chunk(37, 1, "Revenue increased 18%. Azure grew 41%.", rank=1)
    b = chunk(37, 2, "Azure grew 41%. Operating income rose.", rank=2)
    [passage] = merge_adjacent_chunks([a, b])
    assert passage["text"] == "Revenue increased 18%. Azure grew 41%. Operating income rose."
    assert passage["chunk_ids"] == [a["chunk_id"], b["chunk_id"]]
    assert passage["rank"] == 1


def test_does_not_merge_gaps_or_other_pages():
    results = [chunk(37, 1, "x", 1), chunk(37, 3, "y", 2), chunk(38, 2, "z", 3)]
    assert len(merge_adjacent_chunks(results)) == 3


def test_passages_sorted_by_best_rank():
    results = [chunk(50, 0, "table", 3), chunk(37, 1, "text", 1)]
    assert [p["page"] for p in merge_adjacent_chunks(results)] == [37, 50]


def test_context_labels_pages():
    context = format_context(merge_adjacent_chunks([chunk(37, 1, "Revenue increased.", 1)]))
    assert context.startswith("[Source 1 | Microsoft FY2026 10-K | p. 37 | Item 7]")


# --- pipeline ---

def test_no_evidence_skips_llm():
    client = FakeClient()
    result = RAGPipeline(FakeRetriever([]), client).answer("Crypto revenue?")
    assert result["answer"] == NOT_FOUND
    assert not result["found"] and not result["llm_called"]
    assert client.requests == []


def test_sends_grounding_prompt_and_sources():
    client = FakeClient()
    pipeline = RAGPipeline(FakeRetriever([chunk(37, 1, "Revenue increased 18%.", 1)]), client)
    result = pipeline.answer("Why did revenue increase?")
    request = client.requests[0]
    assert request["system"] == SYSTEM_PROMPT
    assert "p. 37" in request["messages"][0]["content"]
    assert "Question: Why did revenue increase?" in request["messages"][0]["content"]
    assert result["found"] and result["llm_called"]
    assert result["cost_usd"] == pytest.approx(estimate_cost(pipeline.model, 2000, 300))


def test_model_refusal_marks_not_found():
    client = FakeClient(reply=NOT_FOUND)
    result = RAGPipeline(FakeRetriever([chunk(39, 0, "Segment revenue.", 1)]), client).answer("Apple revenue?")
    assert not result["found"] and result["llm_called"]


def test_temperature_none_is_not_sent():
    client = FakeClient()
    RAGPipeline(FakeRetriever([chunk(37, 1, "x", 1)]), client, temperature=None).answer("q")
    assert "temperature" not in client.requests[0]


def test_unknown_model_cost_is_none():
    assert estimate_cost("some-other-model", 100, 100) is None


def test_result_includes_checked_sources():
    client = FakeClient(reply="Revenue increased 18% [p. 37].")
    result = RAGPipeline(FakeRetriever([chunk(37, 1, "Revenue increased 18%.", 1)]), client).answer("q")
    assert result["citation_check"]["valid"]
    assert [s["label"] for s in result["sources"]] == ["Microsoft FY2026 10-K, p. 37 (Item 7)"]


def test_empty_answer_is_an_error_not_found():
    client = FakeClient(reply="", stop_reason="max_tokens")
    result = RAGPipeline(FakeRetriever([chunk(37, 1, "x", 1)]), client).answer("Why?")
    assert not result["found"]
    assert result["truncated"]
    assert "empty answer" in result["error"]


def test_truncated_answer_is_flagged():
    client = FakeClient(reply="Revenue increased 18% [p. 37]. Also", stop_reason="max_tokens")
    result = RAGPipeline(FakeRetriever([chunk(37, 1, "Revenue increased 18%.", 1)]), client).answer("q")
    assert result["found"] and result["truncated"] and result["error"] is None


def test_max_tokens_comes_from_config():
    from finsight.config import LLM_MAX_TOKENS
    client = FakeClient()
    RAGPipeline(FakeRetriever([chunk(37, 1, "x", 1)]), client).answer("q")
    assert client.requests[0]["max_tokens"] == LLM_MAX_TOKENS