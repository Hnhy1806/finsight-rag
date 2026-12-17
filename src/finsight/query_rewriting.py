"""Query rewriting: search with the words the 10-K uses, not only the words the user used.

Users say "capex", "opex" or "How's Azure doing?"; the 10-K says "additions to property
and equipment", "operating expenses" and "Azure and other cloud services revenue".
Two rewriters produce EXTRA search queries:

- glossary_rewrite: a fixed financial glossary. Free, deterministic, easy to explain,
  but it only knows the terms listed here.
- make_llm_rewriter: asks Claude for up to 3 search queries. Handles new phrasings,
  but costs an API call and adds latency.

Guardrails against changing what the user asked:
- The original question is always searched too; rewrites only add candidates.
- The reranker and the answer always use the original question.
- LLM rewrites that add numbers, years or other companies are dropped.
- Every rewrite is recorded (`last_rewrite`) so you can see what was searched.
"""
from __future__ import annotations

import json
import logging
import re

from finsight.citations import numbers_in
from finsight.config import LLM_MAX_TOKENS, LLM_MODEL, RERANK_CANDIDATES
from finsight.lexical import reciprocal_rank_fusion
from finsight.query_analysis import OTHER_COMPANIES
from finsight.reranker import rerank

logger = logging.getLogger(__name__)

# Pattern in the question -> the wording the 10-K uses. Kept short and specific.
GLOSSARY: list[tuple[str, str]] = [
    (r"\bcap(?:ital)?[- ]?ex(?:penditures?)?\b", "additions to property and equipment"),
    (r"\bopex\b|\boperating costs?\b", "operating expenses"),
    (r"\beps\b", "earnings per share"),
    (r"\boperating cash flow\b|\bcash flow from operations\b|\bocf\b", "net cash from operations"),
    (r"\bfree cash flow\b|\bfcf\b", "net cash from operations additions to property and equipment"),
    (r"\br&d\b", "research and development"),
    (r"\bsg&a\b|\bg&a\b", "general and administrative"),
    (r"\bbuybacks?\b|\bshare repurchases?\b", "common stock repurchased"),
    (r"\bheadcount\b|\bworkforce\b|\bstaff\b", "employees"),
    (r"\bsales\b(?! and marketing)|\btop line\b", "revenue"),
    (r"\bprofit\b|\bbottom line\b", "net income operating income"),
    (r"\bsegments?\b", "Productivity and Business Processes Intelligent Cloud More Personal Computing"),
]
FISCAL_YEAR_RE = re.compile(r"\bFY ?'?(\d{2})\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b20\d{2}\b")


def _expand_fiscal_years(text: str) -> str:
    """'FY26' -> 'fiscal year 2026': a translation of what the user wrote, not a new fact."""
    return FISCAL_YEAR_RE.sub(lambda m: f"fiscal year 20{m.group(1)}", text)


def glossary_rewrite(question: str) -> dict:
    """At most one extra query: the question with the 10-K's wording appended."""
    expanded = _expand_fiscal_years(question)
    matched, additions = [], []
    for pattern, wording in GLOSSARY:
        found = re.search(pattern, question, re.IGNORECASE)
        if found and wording.lower() not in question.lower():
            matched.append(found.group(0))
            additions.append(wording)
    if expanded != question:
        matched.append("fiscal year abbreviation")
    queries = [f"{expanded} {' '.join(additions)}".strip()] if matched else []
    return {"method": "glossary", "queries": queries, "matched": matched,
            "ambiguous": None, "cost_usd": 0.0, "error": None}


REWRITE_PROMPT = """You turn a user's question about a company's annual report (Form 10-K) into search queries for a document search engine.

Write up to {max_queries} short search queries that use the wording a 10-K uses, for example "additions to property and equipment" for capex, "operating expenses" for opex, or the segment names for "segments".

Rules:
- Keep the user's meaning exactly. Do not answer the question.
- Do not add numbers, years, company names or facts that are not in the question.
- If the question already uses report wording and is specific, return no queries.
- If the question is too vague to know what it asks (for example "it" with nothing it refers to), return no queries and set "ambiguous" to true.

Reply with JSON only, in this form: {{"queries": ["..."], "ambiguous": false}}"""


def _parse_json(text: str) -> dict:
    """Read the first JSON object in the model's reply (it may be wrapped in ``` fences)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in reply: {text[:100]!r}")
    return json.loads(match.group(0))


def adds_facts(question: str, query: str) -> str | None:
    """Why a rewrite adds something the user did not say, or None if it doesn't."""
    allowed = _expand_fiscal_years(question)
    new_numbers = numbers_in(query) - numbers_in(allowed)
    if new_numbers:
        return f"adds numbers {sorted(new_numbers)}"
    new_years = set(YEAR_RE.findall(query)) - set(YEAR_RE.findall(allowed))
    if new_years:
        return f"adds years {sorted(new_years)}"
    for company in OTHER_COMPANIES:
        # Whole words only: "Intelligent Cloud" must not count as "Intel".
        pattern = rf"\b{re.escape(company)}\b"
        if re.search(pattern, query, re.IGNORECASE) and not re.search(pattern, question, re.IGNORECASE):
            return f"adds company {company}"
    return None


def make_llm_rewriter(client, model: str = LLM_MODEL, max_queries: int = 3):
    """A rewriter that asks Claude for search queries. Never raises: on any error it
    returns no rewrites, so retrieval falls back to the original question."""
    from finsight.rag_pipeline import estimate_cost   # local import avoids a circular import

    def rewrite(question: str) -> dict:
        result = {"method": "llm", "queries": [], "dropped": [], "ambiguous": None,
                  "cost_usd": 0.0, "error": None}
        try:
            response = client.messages.create(
                model=model, max_tokens=LLM_MAX_TOKENS,
                system=REWRITE_PROMPT.format(max_queries=max_queries),
                messages=[{"role": "user", "content": question}],
            )
            result["cost_usd"] = estimate_cost(model, response.usage.input_tokens,
                                               response.usage.output_tokens)
            text = "".join(b.text for b in response.content if b.type == "text")
            parsed = _parse_json(text)
            result["ambiguous"] = bool(parsed.get("ambiguous", False))
            for query in [str(q).strip() for q in parsed.get("queries", [])][:max_queries]:
                reason = adds_facts(question, query)
                if not query or query.lower() == question.lower():
                    continue
                if reason:
                    result["dropped"].append({"query": query, "reason": reason})
                else:
                    result["queries"].append(query)
        except Exception as exc:          # noqa: BLE001 - a failed rewrite must not stop the answer
            logger.warning("Query rewriting failed for %r: %s", question, exc)
            result["error"] = str(exc)
        return result

    return rewrite


def no_rewrite(question: str) -> dict:
    """The baseline: search with the original question only."""
    return {"method": "none", "queries": [], "ambiguous": None, "cost_usd": 0.0, "error": None}


class RewritingRetriever:
    """Original question + rewrites -> one retrieval per query -> RRF merge -> rerank.

    Same retrieve() interface as Retriever, so the RAG pipeline needs no change.
    Without rewrites it behaves exactly like RerankingRetriever (or the plain
    retriever if reranker_model is None).
    """

    def __init__(self, retriever, rewriter, reranker_model=None, candidates: int = RERANK_CANDIDATES):
        self.retriever = retriever
        self.rewriter = rewriter
        self.reranker_model = reranker_model
        self.candidates = candidates
        self.last_rewrite: dict | None = None

    def retrieve(self, question: str, top_k: int = 5, **kwargs) -> list[dict]:
        rewrite = self.rewriter(question)
        queries = [question] + [q for q in rewrite["queries"] if q.lower() != question.lower()]
        pool_size = max(self.candidates, top_k) if self.reranker_model is not None else top_k
        lists = [self.retriever.retrieve(q, top_k=pool_size, **kwargs) for q in queries]

        if len(lists) == 1:
            pool = lists[0]
        else:
            id_lists = [[c["chunk_id"] for c in found] for found in lists]
            fused = reciprocal_rank_fusion(id_lists)
            by_id: dict[str, dict] = {}
            for found in lists:
                for chunk in found:
                    by_id.setdefault(chunk["chunk_id"], chunk)
            order = sorted(fused, key=lambda cid: -fused[cid])[:pool_size]
            pool = [{**by_id[cid], "found_by_queries": [i for i, ids in enumerate(id_lists) if cid in ids]}
                    for cid in order]

        if self.reranker_model is not None:
            results = rerank(self.reranker_model, question, pool, top_k)   # ORIGINAL question
        else:
            results = [dict(c) for c in pool[:top_k]]
            for rank, chunk in enumerate(results, start=1):
                chunk["rank"] = rank
        self.last_rewrite = {**rewrite, "queries_used": queries}
        logger.info("Searched %d queries for %r (%s)", len(queries), question, rewrite["method"])
        return results


class CachedRewriter:
    """Wraps a rewriter so each question is rewritten once and then reused.

    Phase 21: the LLM rewriter gives different queries on every call. When comparing
    chunk sizes, every configuration must search with the same queries, or a
    difference in rewrites would look like a difference in chunk size.
    """

    def __init__(self, rewriter, cache: dict | None = None):
        self.rewriter = rewriter
        self.cache: dict[str, dict] = dict(cache or {})
        self.calls = 0

    def __call__(self, question: str) -> dict:
        if question not in self.cache:
            self.calls += 1
            self.cache[question] = self.rewriter(question)
            return self.cache[question]
        return {**self.cache[question], "cost_usd": 0.0, "cached": True}

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=1)

    @classmethod
    def load(cls, rewriter, path) -> "CachedRewriter":
        with open(path, encoding="utf-8") as f:
            return cls(rewriter, json.load(f))
