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

    def retrieve(self, question, top_k, min_score, filters, **kwargs):
        self.calls.append({"top_k": top_k, "min_score": min_score, "filters": filters, **kwargs})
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
    assert context.startswith("[Source 1 | DOC FY2026 | Microsoft 10-K | p. 37 | Item 7]")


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

# --- calculator tool loop ---

class FakeToolClient:
    """Plays back a scripted sequence of responses and records each request."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.responses.pop(0)


def tool_call(operation, a, b, call_id="toolu_1"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id=call_id, name="calculate",
                                 input={"operation": operation, "a": a, "b": b})],
        stop_reason="tool_use", usage=SimpleNamespace(input_tokens=2000, output_tokens=100))


def final(text):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                           stop_reason="end_turn", usage=SimpleNamespace(input_tokens=2100, output_tokens=150))


MARGIN_CHUNK = chunk(50, 0, "Total revenue\n331,839\nOperating income\n155,237", 1)
A = {"label": "Operating income", "value": 155237, "unit": "millions", "page": 50}
B = {"label": "Revenue", "value": 331839, "unit": "millions", "page": 50}


def test_tool_call_is_computed_and_answer_is_valid():
    client = FakeToolClient([
        tool_call("ratio", A, B),
        final("Operating margin was about 46.8% (155,237 / 331,839 x 100) [p. 50]."),
    ])
    result = RAGPipeline(FakeRetriever([MARGIN_CHUNK]), client).answer("Operating margin?")
    assert len(client.requests) == 2
    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    assert not tool_result["is_error"] and "46.78" in tool_result["content"]
    assert result["calculations"][0]["ok"]
    assert result["citation_check"]["valid"]          # 46.8 is a calculator result, so it is supported
    assert result["input_tokens"] == 4100 and result["output_tokens"] == 250


def test_wrong_input_is_sent_back_as_error():
    wrong = {**A, "value": 155000}
    client = FakeToolClient([tool_call("ratio", wrong, B), final(NOT_FOUND)])
    result = RAGPipeline(FakeRetriever([MARGIN_CHUNK]), client).answer("Operating margin?")
    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] and "does not appear on page 50" in tool_result["content"]
    assert not result["calculations"][0]["ok"]


def test_endless_tool_calls_stop_with_an_error():
    client = FakeToolClient([tool_call("ratio", A, B, f"toolu_{i}") for i in range(10)])
    result = RAGPipeline(FakeRetriever([MARGIN_CHUNK]), client).answer("Operating margin?")
    assert len(client.requests) == 4                  # 1 + MAX_TOOL_ROUNDS
    assert "rounds of calculations" in result["error"] and not result["found"]


def test_calculator_tool_is_offered():
    client = FakeClient()
    RAGPipeline(FakeRetriever([chunk(37, 1, "x", 1)]), client).answer("q")
    assert client.requests[0]["tools"][0]["name"] == "calculate"


def test_table_and_text_chunks_on_one_page_are_not_merged():
    text_chunk = chunk(50, 0, "ITEM 8 income statement text", 1)
    table_chunk = {**chunk(50, 1, "TABLE: INCOME STATEMENTS | Net income | 2026: 133,749", 2), "chunk_type": "table"}
    passages = merge_adjacent_chunks([text_chunk, table_chunk])
    assert len(passages) == 2
    assert {p["chunk_type"] for p in passages} == {"text", "table"}


# --- query analysis ---

def test_unknown_company_answers_not_found_without_retrieval_or_llm():
    from finsight.query_analysis import make_analyzer
    retriever, client = FakeRetriever([chunk(37, 1, "Revenue increased.", 1)]), FakeClient()
    pipeline = RAGPipeline(retriever, client, analyzer=make_analyzer([{"company": "Microsoft"}]))
    result = pipeline.answer("What was Apple's revenue in fiscal 2026?")
    assert result["answer"] == NOT_FOUND and not result["llm_called"]
    assert retriever.calls == [] and client.requests == []
    assert result["analysis"]["unknown_company"] == "Apple"


def test_analyzer_filters_are_used_with_fallback():
    from finsight.query_analysis import make_analyzer
    retriever = FakeRetriever([chunk(21, 0, "AI risks.", 1)])
    pipeline = RAGPipeline(retriever, FakeClient(), analyzer=make_analyzer([{"company": "Microsoft"}]))
    result = pipeline.answer("What risks did management identify about AI?")
    call = retriever.calls[0]
    assert call["fallback"] is True and call["filters"]["item"]("Item 1A")
    assert result["analysis"]["reasons"] == ["risk question -> Item 1A (Risk Factors)"]


def test_explicit_filters_skip_the_analyzer():
    from finsight.query_analysis import make_analyzer
    retriever = FakeRetriever([chunk(37, 1, "x", 1)])
    pipeline = RAGPipeline(retriever, FakeClient(), analyzer=make_analyzer([{"company": "Microsoft"}]))
    result = pipeline.answer("What risks?", filters={"item": "Item 7"})
    assert retriever.calls[0]["filters"] == {"item": "Item 7"} and "fallback" not in retriever.calls[0]
    assert result["analysis"] is None


def test_context_shows_fiscal_year_end_when_known():
    c = {**chunk(40, 0, "Revenue was $215,938 million.", 1), "document": "NVDA_FY2026_10K.pdf",
         "company": "NVIDIA", "period_end": "2026-01-25"}
    context = format_context(merge_adjacent_chunks([c]))
    assert context.startswith("[Source 1 | NVDA FY2026 | NVIDIA 10-K, fiscal year ended January 25, 2026 | p. 40")


# --- two companies (Phase 18) ---

class CompanyRetriever:
    """Returns chunks of the company in the filter (or of both without one)."""
    def __init__(self):
        self.calls = []

    def retrieve(self, question, top_k, min_score, filters=None, **kwargs):
        self.calls.append({"top_k": top_k, "filters": filters, **kwargs})
        companies = [filters["company"]] if filters and "company" in filters else ["Microsoft", "NVIDIA"]
        out = []
        for name in companies:
            doc = "MSFT_FY2026_10K.pdf" if name == "Microsoft" else "NVDA_FY2026_10K.pdf"
            out += [{**chunk(30 + i, i, f"{name} text {i}", i + 1), "company": name, "document": doc}
                    for i in range(top_k)]
        return out[:top_k]


def test_comparison_retrieves_each_company_separately_and_interleaves():
    from finsight.query_analysis import make_analyzer
    retriever = CompanyRetriever()
    chunks = [{"company": "Microsoft"}, {"company": "NVIDIA"}]
    pipeline = RAGPipeline(retriever, FakeClient("x [MSFT FY2026, p. 30]"), analyzer=make_analyzer(chunks),
                           top_k_per_company=3)
    result = pipeline.answer("Which company grew revenue faster?")
    assert [c["filters"]["company"] for c in retriever.calls] == ["Microsoft", "NVIDIA"]
    assert all(c["top_k"] == 3 for c in retriever.calls)
    assert [r["company"] for r in result["retrieved"]] == ["Microsoft", "NVIDIA"] * 3
    assert [r["rank"] for r in result["retrieved"]] == [1, 2, 3, 4, 5, 6]
    assert result["analysis"]["comparison"] is True


def test_chosen_company_limits_retrieval_even_without_a_name_in_the_question():
    from finsight.query_analysis import make_analyzer
    retriever = CompanyRetriever()
    chunks = [{"company": "Microsoft"}, {"company": "NVIDIA"}]
    pipeline = RAGPipeline(retriever, FakeClient(), analyzer=make_analyzer(chunks))
    pipeline.answer("What was diluted EPS in fiscal year 2025?", company="Microsoft")
    assert retriever.calls[0]["filters"] == {"company": "Microsoft"} and retriever.calls[0]["fallback"] is True


# --- prompt experiment (Phase 20) ---

def test_prompt_a_is_the_original_and_b_allows_partial_answers():
    from finsight.rag_pipeline import PROMPTS
    assert SYSTEM_PROMPT == PROMPTS["A"]
    assert "If the sources do not answer the question" in PROMPTS["A"]
    assert "answer only part of the question" in PROMPTS["B"] and "premise" in PROMPTS["B"]
    assert PROMPTS["A"].count(NOT_FOUND) == PROMPTS["B"].count(NOT_FOUND) == 1
    assert "{rule_5}" not in PROMPTS["A"] + PROMPTS["B"]


def test_pipeline_sends_the_chosen_prompt():
    from finsight.rag_pipeline import PROMPTS
    client = FakeClient()
    RAGPipeline(FakeRetriever([chunk(37, 1, "Revenue increased 18%.", 1)]), client, prompt="B").answer("Why?")
    assert client.requests[0]["system"] == PROMPTS["B"]
    with pytest.raises(ValueError):
        RAGPipeline(FakeRetriever([]), client, prompt="C")


# --- retrieval without the LLM (Phase 21) ---

def test_retrieve_only_does_not_call_the_llm():
    client = FakeClient()
    retrieved = [chunk(37, 1, "Revenue increased 18%.", 1)]
    found = RAGPipeline(FakeRetriever(retrieved), client).retrieve_only("Why did revenue grow?")
    assert [r["chunk_id"] for r in found["retrieved"]] == [r["chunk_id"] for r in retrieved]
    assert client.requests == [] and found["unknown_company"] is False
