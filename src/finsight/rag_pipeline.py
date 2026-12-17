"""Question -> retrieved evidence -> grounded answer from Claude, with sources and cost."""
from __future__ import annotations

import logging
from itertools import zip_longest

from finsight.calculator import CALCULATE_TOOL, run_calculation, supported_forms
from finsight.citations import check_citations, source_code, source_list

from finsight.config import (
    ANTHROPIC_API_KEY, LLM_MAX_TOKENS, LLM_MODEL, LLM_PRICES_PER_MTOK, LLM_TEMPERATURE, RETRIEVAL_MIN_SCORE,
)

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3   # at most this many rounds of calculations per question

NOT_FOUND = "I could not find evidence for this in the available documents."

_PROMPT_TEMPLATE = f"""You are FinSight, an analyst who answers questions about company financial reports.

Rules:
1. Use ONLY the numbered sources in the user's message. Never use outside knowledge, even if you know the answer.
2. After every factual claim, cite its report and page with the source code from the source header, like [MSFT FY2026, p. 37]. Cite only reports and pages that appear in the sources.
3. Copy numbers, percentages and dates exactly as the sources write them. Never do arithmetic yourself: for any growth rate, difference, margin, share or ratio, call the calculate tool with each input copied exactly from the sources, with its unit, page and source code. In the answer, give the result, the formula and the source and page of both inputs.
4. Keep facts separate from interpretation. Start any sentence of your own interpretation with "Interpretation:".
{{rule_5}}
6. Be concise: the direct answer first, then the supporting points.
7. When the sources come from more than one company, name the company for every fact and never mix their numbers. Companies' fiscal years end on different dates (see each source header): when you compare companies, state each company's fiscal year end."""

# Phase 20 experiment: two versions of rule 5.
# A (Phases 9-19): refuse whenever the sources do not fully answer.
# B: answer the supported part, say what is missing, correct false premises; refuse only
#    when nothing relevant is in the sources.
RULE_5 = {
    "A": f"5. If the sources do not answer the question, or are about a different company or period than "
         f"the question asks, reply with exactly this sentence and nothing else: {NOT_FOUND}",
    "B": f"5. If the sources contain nothing relevant to the question, or are about a different company or "
         f"period than the question asks, reply with exactly this sentence and nothing else: {NOT_FOUND}\n"
         f"   If the sources answer only part of the question, answer that part with citations and say clearly "
         f"what the sources do not cover. Never fill the gap with outside knowledge, estimates or guesses.\n"
         f"   If the sources contradict the question's premise (for example, it assumes a decline that did not "
         f"happen), say so and give what the sources show instead.",
}
PROMPTS = {name: _PROMPT_TEMPLATE.replace("{rule_5}", rule) for name, rule in RULE_5.items()}
SYSTEM_PROMPT = PROMPTS["A"]


def get_client():
    """Create the Anthropic client, failing early with a clear message if the key is missing."""
    import anthropic

    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def _join_with_overlap(first: str, second: str) -> str:
    """Join two neighbouring chunks, writing their shared overlap only once."""
    for size in range(min(len(first), len(second)), 0, -1):
        if first.endswith(second[:size]):
            return first + second[size:]
    return first + "\n" + second


def merge_adjacent_chunks(results: list[dict]) -> list[dict]:
    """Merge retrieved chunks that are neighbours on the same page into one passage.

    Passages keep the best (lowest) rank and highest score of the chunks they contain,
    and are returned best first.
    """
    by_page: dict[tuple, list[dict]] = {}
    for r in results:
        # Table chunks and text chunks have separate chunk_index sequences, so never merge across them
        by_page.setdefault((r["document"], r["page"], r.get("chunk_type", "text")), []).append(r)

    passages: list[dict] = []
    for chunks in by_page.values():
        chunks.sort(key=lambda c: c["chunk_index"])
        group = [chunks[0]]
        for chunk in chunks[1:]:
            if chunk["chunk_index"] == group[-1]["chunk_index"] + 1:
                group.append(chunk)
            else:
                passages.append(_make_passage(group))
                group = [chunk]
        passages.append(_make_passage(group))
    return sorted(passages, key=lambda p: p["rank"])


def _make_passage(group: list[dict]) -> dict:
    text = group[0]["text"]
    for chunk in group[1:]:
        text = _join_with_overlap(text, chunk["text"])
    first = group[0]
    return {
        "document": first["document"], "company": first["company"],
        "fiscal_year": first["fiscal_year"], "doc_type": first["doc_type"],
        "period_end": first.get("period_end"),
        "page": first["page"], "item": first["item"], "chunk_type": first.get("chunk_type", "text"),
        "chunk_ids": [c["chunk_id"] for c in group],
        "rank": min(c["rank"] for c in group),
        "score": max(c["score"] for c in group),
        "text": text,
    }


def _readable_date(iso: str) -> str:
    """'2026-01-25' -> 'January 25, 2026', the way the reports themselves write dates."""
    from datetime import date
    try:
        d = date.fromisoformat(iso)
    except ValueError:
        return iso
    return f"{d:%B} {d.day}, {d.year}"


def format_context(passages: list[dict]) -> str:
    """Label each passage as a numbered source the model can cite."""
    blocks = []
    for i, p in enumerate(passages, start=1):
        label = f"{source_code(p)} | {p['company']} {p['doc_type']}"
        if p.get("period_end"):
            label += f", fiscal year ended {_readable_date(p['period_end'])}"
        blocks.append(f"[Source {i} | {label} | p. {p['page']} | {p['item']}]\n{p['text']}")
    return "\n\n".join(blocks)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Approximate USD cost from per-million-token prices in config (None if unknown)."""
    if model not in LLM_PRICES_PER_MTOK:
        return None
    price_in, price_out = LLM_PRICES_PER_MTOK[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class RAGPipeline:
    """retrieve -> merge -> prompt -> Claude -> answer with sources."""

    def __init__(self, retriever, client, model: str = LLM_MODEL, top_k: int = 5,
                 min_score: float | None = RETRIEVAL_MIN_SCORE, max_tokens: int = LLM_MAX_TOKENS,
                 temperature: float | None = LLM_TEMPERATURE, analyzer=None, top_k_per_company: int = 4,
                 prompt: str = "A"):
        self.retriever = retriever
        self.client = client
        self.model = model
        self.top_k = top_k
        self.min_score = min_score
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.analyzer = analyzer      # optional: question -> suggested filters (query_analysis)
        self.top_k_per_company = top_k_per_company   # comparisons: chunks per company
        if prompt not in PROMPTS:
            raise ValueError(f"prompt must be one of {sorted(PROMPTS)}")
        self.prompt = prompt                          # Phase 20: which version of rule 5

    def retrieve_only(self, question: str, filters: dict | None = None,
                      company: str | None = None) -> dict:
        """Everything answer() does before calling the LLM: analysis, filters, retrieval.

        Returns {"retrieved": [...], "analysis": dict | None, "unknown_company": bool}.
        Used by answer() and by retrieval experiments (Phase 21), so both measure
        exactly the same retrieval.
        """
        analysis = self.analyzer(question) if self.analyzer and filters is None else None
        if analysis and analysis["unknown_company"]:
            logger.info("Question is about %s, which is not indexed; skipping retrieval and the LLM",
                        analysis["unknown_company"])
            return {"retrieved": [], "analysis": analysis, "unknown_company": True}

        if company:
            if analysis:
                analysis = {**analysis, "filters": {**(analysis["filters"] or {}), "company": company},
                            "companies": [company], "comparison": False,
                            "reasons": [*analysis["reasons"], f"company chosen: {company}"]}
            else:
                filters = {**(filters or {}), "company": company}

        if analysis and analysis.get("comparison"):
            retrieved = self._retrieve_per_company(question, analysis)
        else:
            extra = {}
            if analysis:
                filters = analysis["filters"]
                extra["fallback"] = True          # a wrong filter must not remove the answer
            retrieved = self.retriever.retrieve(
                question, top_k=self.top_k, min_score=self.min_score, filters=filters, **extra
            )
        return {"retrieved": retrieved, "analysis": analysis, "unknown_company": False}

    def answer(self, question: str, filters: dict | None = None, company: str | None = None) -> dict:
        """Answer one question.

        `company` is a choice made outside the question (the app's company picker, or an
        evaluation of one company's questions): retrieval is limited to that company.
        """
        found = self.retrieve_only(question, filters=filters, company=company)
        retrieved, analysis = found["retrieved"], found["analysis"]
        if found["unknown_company"]:
            return self._result(question, NOT_FOUND, [], [], llm_called=False, analysis=analysis)
        if not retrieved:
            logger.info("No chunks passed the threshold; skipping the LLM call")
            return self._result(question, NOT_FOUND, [], [], llm_called=False, analysis=analysis)

        passages = merge_adjacent_chunks(retrieved)
        messages = [{"role": "user", "content":
                     f"Sources:\n\n{format_context(passages)}\n\nQuestion: {question}"}]
        request = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": PROMPTS[self.prompt],
            "tools": [CALCULATE_TOOL],
            "messages": messages,
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature

        calculations: list[dict] = []
        input_tokens = output_tokens = 0
        for _ in range(MAX_TOOL_ROUNDS + 1):
            response = self.client.messages.create(**request)
            input_tokens += response.usage.input_tokens
            output_tokens += response.usage.output_tokens
            if response.stop_reason != "tool_use":
                break
            # Tool-use loop: keep Claude's turn unchanged, then answer every tool call.
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    calc = run_calculation(block.input, passages)
                    calculations.append(calc)
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                         "content": calc["message"], "is_error": not calc["ok"]})
            messages.append({"role": "user", "content": tool_results})

        text = "".join(b.text for b in response.content if b.type == "text").strip()
        error = None
        if response.stop_reason == "tool_use":
            error = f"stopped after {MAX_TOOL_ROUNDS} rounds of calculations"
        return self._result(question, text, passages, retrieved, llm_called=True,
                            input_tokens=input_tokens, output_tokens=output_tokens,
                            stop_reason=response.stop_reason, calculations=calculations,
                            error=error, analysis=analysis)

    def _retrieve_per_company(self, question: str, analysis: dict) -> list[dict]:
        """Comparison questions: the same retrieval run once per company, then interleaved.

        Each company gets `top_k_per_company` chunks, so one company's evidence can never
        crowd out the other's. If a section filter (e.g. Item 1A) leaves a company with
        too few chunks, the rest come from that company's whole report, never from the
        other company.
        """
        section = {k: v for k, v in (analysis["filters"] or {}).items() if k != "company"}
        per_company = []
        for name in analysis["companies"]:
            found = self.retriever.retrieve(question, top_k=self.top_k_per_company, min_score=self.min_score,
                                            filters={**section, "company": name})
            if section and len(found) < self.top_k_per_company:
                seen = {r["chunk_id"] for r in found}
                for extra in self.retriever.retrieve(question, top_k=self.top_k_per_company,
                                                     min_score=self.min_score, filters={"company": name}):
                    if len(found) < self.top_k_per_company and extra["chunk_id"] not in seen:
                        found.append({**extra, "filtered": False})
            per_company.append(found)
        merged = [chunk for group in zip_longest(*per_company) for chunk in group if chunk is not None]
        for rank, chunk in enumerate(merged, start=1):
            chunk["rank"] = rank        # interleaved: best of each company first
        return merged

    def _result(self, question, text, passages, retrieved, llm_called, input_tokens=0,
                output_tokens=0, stop_reason=None, calculations=None, error=None,
                analysis=None) -> dict:
        calculations = calculations or []
        computed = set()
        for calc in calculations:
            if calc["ok"]:
                computed |= supported_forms(calc["value"], calc["unit"])
        if llm_called and not text and error is None:
            error = f"empty answer from the model (stop_reason={stop_reason})"
            logger.warning("%s for %r", error, question)
        result = {
            "question": question,
            "answer": text,
            "found": bool(text) and NOT_FOUND not in text,
            "error": error,
            "stop_reason": stop_reason,
            "truncated": stop_reason == "max_tokens",
            "sources": source_list(text, passages),
            "citation_check": check_citations(text, passages, computed),
            "calculations": calculations,
            "analysis": {"reasons": analysis["reasons"], "unknown_company": analysis["unknown_company"],
                         "companies": analysis.get("companies", []), "comparison": analysis.get("comparison", False)}
                        if analysis else None,
            "passages": passages,
            "retrieved": retrieved,
            "llm_called": llm_called,
            "model": self.model if llm_called else None,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": estimate_cost(self.model, input_tokens, output_tokens) if llm_called else 0.0,
        }
        logger.info("Answered %r | found=%s | %d in / %d out tokens",
                    question, result["found"], input_tokens, output_tokens)
        return result