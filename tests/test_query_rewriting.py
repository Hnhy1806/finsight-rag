"""Tests for query rewriting. A fake Claude client and fake retriever mean no API calls."""
from types import SimpleNamespace

import pytest

from finsight.query_rewriting import (
    RewritingRetriever, adds_facts, glossary_rewrite, make_llm_rewriter, no_rewrite,
)


# --- glossary ---

def test_glossary_maps_capex_to_report_wording():
    rewrite = glossary_rewrite("Was capex larger than cash flow from operations?")
    assert rewrite["queries"] == ["Was capex larger than cash flow from operations? "
                                  "additions to property and equipment net cash from operations"]
    assert rewrite["matched"] == ["capex", "cash flow from operations"]


def test_glossary_expands_fiscal_year_abbreviation():
    assert glossary_rewrite("capex FY26?")["queries"] == [
        "capex fiscal year 2026? additions to property and equipment"]


def test_glossary_leaves_report_wording_alone():
    assert glossary_rewrite("What was diluted earnings per share in fiscal year 2025?")["queries"] == []
    assert glossary_rewrite("Why did sales and marketing expenses increase?")["queries"] == []


# --- LLM rewriter ---

class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.messages = self
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.reply)],
                               usage=SimpleNamespace(input_tokens=200, output_tokens=50))


def test_llm_rewriter_reads_json_even_in_code_fences():
    client = FakeClient('```json\n{"queries": ["additions to property and equipment"], "ambiguous": false}\n```')
    rewrite = make_llm_rewriter(client, model="claude-haiku-5-5")("capex?")
    assert rewrite["queries"] == ["additions to property and equipment"]
    assert rewrite["ambiguous"] is False and rewrite["error"] is None
    assert rewrite["cost_usd"] > 0
    assert client.requests[0]["messages"][0]["content"] == "capex?"


def test_llm_rewrites_that_add_facts_are_dropped():
    reply = ('{"queries": ["Microsoft revenue 2026", "revenue of 331,839", "Apple revenue", '
             '"revenue growth drivers"], "ambiguous": false}')
    rewrite = make_llm_rewriter(FakeClient(reply), max_queries=5)("Why did revenue grow?")
    assert rewrite["queries"] == ["revenue growth drivers"]
    assert [d["reason"].split()[1] for d in rewrite["dropped"]] == ["years", "numbers", "company"]


def test_llm_rewriter_caps_queries_and_records_ambiguity():
    reply = '{"queries": ["a b", "c d", "e f", "g h"], "ambiguous": true}'
    rewrite = make_llm_rewriter(FakeClient(reply), max_queries=3)("Why was it down?")
    assert len(rewrite["queries"]) == 3 and rewrite["ambiguous"] is True


@pytest.mark.parametrize("reply", ["not json at all", RuntimeError("API down")])
def test_llm_rewriter_failure_means_no_rewrites(reply):
    rewrite = make_llm_rewriter(FakeClient(reply))("capex?")
    assert rewrite["queries"] == [] and rewrite["error"]


def test_fiscal_year_abbreviation_is_not_an_added_fact():
    assert adds_facts("capex FY26?", "additions to property and equipment fiscal year 2026") is None
    assert adds_facts("capex?", "additions to property and equipment fiscal year 2026") == "adds years ['2026']"


def test_company_check_uses_whole_words():
    # Bug found in the Phase 17 run: "Intelligent Cloud" was dropped as "Intel".
    assert adds_facts("How's Azure doing?", "Intelligent Cloud segment revenue") is None
    assert adds_facts("How's Azure doing?", "Intel chip supply") == "adds company Intel"


# --- RewritingRetriever ---

class FakeRetriever:
    """Each query returns its own fixed list of chunk ids."""
    RESULTS = {"q": ["a", "b", "c"], "rewrite one": ["d", "a", "e"]}

    def __init__(self):
        self.calls = []

    def retrieve(self, question, top_k=5, **kwargs):
        self.calls.append((question, top_k, kwargs))
        return [{"chunk_id": cid, "page": i, "rank": i, "text": cid}
                for i, cid in enumerate(self.RESULTS[question][:top_k], start=1)]


class RecordingReranker:
    """Prefers chunk 'd'; records which question it was given."""
    def __init__(self):
        self.questions = []

    def predict(self, pairs):
        self.questions += [q for q, _ in pairs]
        return [1.0 if text == "d" else 0.0 for _, text in pairs]


def test_without_rewrites_it_is_one_plain_retrieval():
    inner = FakeRetriever()
    wrapped = RewritingRetriever(inner, no_rewrite)
    results = wrapped.retrieve("q", top_k=2, min_score=0.65)
    assert [r["chunk_id"] for r in results] == ["a", "b"]
    assert inner.calls == [("q", 2, {"min_score": 0.65})]
    assert wrapped.last_rewrite["queries_used"] == ["q"]


def test_rewrites_add_candidates_and_reranker_sees_the_original_question():
    inner, reranker = FakeRetriever(), RecordingReranker()
    rewriter = lambda q: {"method": "test", "queries": ["rewrite one"], "cost_usd": 0.0}
    wrapped = RewritingRetriever(inner, rewriter, reranker_model=reranker, candidates=20)
    results = wrapped.retrieve("q", top_k=2, filters={"item": "Item 7"})
    assert [c[0] for c in inner.calls] == ["q", "rewrite one"]
    assert all(c[1] == 20 and c[2] == {"filters": {"item": "Item 7"}} for c in inner.calls)
    assert set(reranker.questions) == {"q"}                 # never the rewrite
    assert results[0]["chunk_id"] == "d"                     # only the rewrite found it
    assert wrapped.last_rewrite["queries_used"] == ["q", "rewrite one"]


def test_rrf_merge_without_reranker_prefers_chunks_found_by_both_queries():
    rewriter = lambda q: {"method": "test", "queries": ["rewrite one"], "cost_usd": 0.0}
    results = RewritingRetriever(FakeRetriever(), rewriter).retrieve("q", top_k=3)
    assert results[0]["chunk_id"] == "a" and results[0]["found_by_queries"] == [0, 1]
    assert [r["rank"] for r in results] == [1, 2, 3]


# --- cached rewrites (Phase 21) ---

def test_cached_rewriter_calls_once_per_question_and_survives_a_save(tmp_path):
    from finsight.query_rewriting import CachedRewriter
    calls = []
    def rewriter(q):
        calls.append(q)
        return {"method": "llm", "queries": [f"{q} rewritten {len(calls)}"], "cost_usd": 0.001}
    cached = CachedRewriter(rewriter)
    first, second = cached("capex?"), cached("capex?")
    assert first["queries"] == second["queries"] == ["capex? rewritten 1"]
    assert second["cost_usd"] == 0.0 and calls == ["capex?"]
    cached.save(tmp_path / "rewrites.json")
    reloaded = CachedRewriter.load(rewriter, tmp_path / "rewrites.json")
    assert reloaded("capex?")["queries"] == ["capex? rewritten 1"] and calls == ["capex?"]


# --- ratio inputs (Phase 24d) -------------------------------------------------------------
from finsight.query_rewriting import ratio_input_queries  # noqa: E402


@pytest.mark.parametrize("question, ratio", [
    ("Calculate the net margin", "net margin"),
    ("What was the profit margin in 2025?", "net margin"),
    ("What was Microsoft's operating margin in fiscal year 2026?", "operating margin"),
    ("Calculate Return on Equity", "return on equity"),
    ("What is the ROE?", "return on equity"),
    ("return on shareowners' equity", "return on equity"),
    ("What is the total expense in 2025?", "total expenses"),
    ("How much free cash flow did they generate?", "free cash flow"),
    ("What is the current ratio?", "current ratio"),
])
def test_ratio_names_are_recognised(question, ratio):
    found = ratio_input_queries(question)
    assert found and {f["ratio"] for f in found} == {ratio}


def test_ratio_queries_keep_the_question_year_and_add_nothing_else():
    found = ratio_input_queries("What is the total expense in 2025?")
    assert [f["query"] for f in found] == [
        "cost of sales cost of goods sold consolidated statements of income operations 2025",
        "operating expenses selling general and administrative consolidated statements of income operations 2025"]
    assert all(adds_facts("What is the total expense in 2025?", f["query"]) is None for f in found)


def test_no_ratio_no_extra_queries():
    for question in ["What was total revenue?", "Why did total operating expenses increase?",
                     "What was gross margin?", "What risks relate to AI?"]:
        assert ratio_input_queries(question) == []


class RatioRetriever:
    """The question finds pages that only NAME the ratio; the input queries find the statements."""
    RESULTS = {
        "Calculate the net margin": ["gm1", "gm2", "gm3", "gm4", "gm5", "gm6"],
        "net income consolidated statements of income operations": ["income_stmt_b", "gm1"],
        "total revenue net sales net operating revenues consolidated statements of income operations":
            ["income_stmt_a", "gm2"],
    }

    def __init__(self):
        self.queries = []

    def retrieve(self, question, top_k=5, **kwargs):
        self.queries.append(question)
        return [{"chunk_id": cid, "page": i, "rank": i, "text": cid}
                for i, cid in enumerate(self.RESULTS.get(question, [])[:top_k], start=1)]


def test_ratio_inputs_are_searched_and_kept_in_the_top_k():
    inner = RatioRetriever()
    wrapped = RewritingRetriever(inner, no_rewrite, expand_ratios=True)
    results = wrapped.retrieve("Calculate the net margin", top_k=5)
    ids = [r["chunk_id"] for r in results]
    assert inner.queries == ["Calculate the net margin", "net income consolidated statements of income operations",
                             "total revenue net sales net operating revenues consolidated statements of income operations"]
    assert "income_stmt_b" in ids and "income_stmt_a" in ids and len(ids) == 5
    assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]
    assert {r["ratio_input"] for r in results if "ratio_input" in r} == {"net margin"}
    assert [i["ratio"] for i in wrapped.last_rewrite["ratio_inputs"]] == ["net margin", "net margin"]


def test_ratio_expansion_can_be_switched_off():
    inner = RatioRetriever()
    results = RewritingRetriever(inner, no_rewrite, expand_ratios=False).retrieve("Calculate the net margin", top_k=5)
    assert inner.queries == ["Calculate the net margin"]
    assert "income_stmt_b" not in [r["chunk_id"] for r in results]


class InputPreferringReranker:
    """Scores by query/text match: the statement chunks only win against their own input query."""
    def predict(self, pairs):
        def score(q, text):
            if q == "Calculate the net margin":
                return 1.0 if text.startswith("gm") else 0.0
            return 1.0 if text.startswith("income_stmt") else 0.0
        return [score(q, text) for q, text in pairs]


def test_with_a_reranker_inputs_still_survive():
    wrapped = RewritingRetriever(RatioRetriever(), no_rewrite, reranker_model=InputPreferringReranker(),
                                 candidates=20, expand_ratios=True)
    ids = [r["chunk_id"] for r in wrapped.retrieve("Calculate the net margin", top_k=5)]
    assert {"income_stmt_a", "income_stmt_b"} <= set(ids) and len(ids) == 5
    assert ids[:3] == ["gm1", "gm2", "gm3"]                  # the reranker's best for the question stay on top
