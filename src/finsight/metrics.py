"""Phase 19: one evaluation of the final system, retrieval and generation measured separately.

Retrieval metrics (computed, free) - for each question, over the top K retrieved chunks:
- Hit@K:        1 if any expected page is in the top K, else 0
- Recall@K:     share of the expected pages that appear in the top K
- Precision@K:  share of the top K chunks that come from an expected page
- MRR:          1 / rank of the first chunk on an expected page (0 if none)

Generation metrics:
- correctness:          hand judgments (correct / partial / wrong)
- citation correctness: the automatic checker (pages exist, numbers on the cited page,
                        the right companies cited)
- faithfulness, completeness, relevance: an LLM judge (a different, stronger model than
                        the one that wrote the answers), checked against the hand judgments
"""
from __future__ import annotations

import csv
import json
import logging
import re
from collections import Counter
from pathlib import Path

from finsight.citations import source_code

logger = logging.getLogger(__name__)

JUDGMENTS = ("correct", "partial", "wrong")


# --- retrieval ---------------------------------------------------------------

def _matches(chunk: dict, expected: int | str) -> bool:
    """Expected page as a number (any report) or "NVDA FY2026 p. 40" (one report)."""
    if isinstance(expected, int):
        return chunk["page"] == expected
    return f"{source_code(chunk)} p. {chunk['page']}" == expected


def retrieval_scores(expected: list, retrieved: list[dict], k: int) -> dict:
    """Hit@K, Recall@K, Precision@K and reciprocal rank for one question."""
    top = retrieved[:k]
    if not expected:
        raise ValueError("retrieval metrics need expected pages (skip unanswerable questions)")
    found = {e for e in expected for c in top if _matches(c, e)}
    on_expected = sum(any(_matches(c, e) for e in expected) for c in top)
    first = next((i for i, c in enumerate(retrieved, start=1) if any(_matches(c, e) for e in expected)), None)
    return {
        "hit": float(bool(found)),
        "recall": len(found) / len(set(expected)),
        "precision": on_expected / len(top) if top else 0.0,
        "reciprocal_rank": 1 / first if first else 0.0,
    }


def chunks_for(row: dict, chunk_index: dict[str, dict]) -> list[dict]:
    """The retrieved chunks of a saved result row, in rank order, with their metadata."""
    return [chunk_index[cid] for cid in row["retrieved_chunk_ids"] if cid in chunk_index]


# --- hand judgments ----------------------------------------------------------

def final_judgments(eval_dir: Path) -> dict[str, dict]:
    """The latest hand judgment per question for the final (Phase 18) runs.

    Later files override earlier ones. `same_text` is True when the judgment was
    made on the final run's own answer (judgments_multi.csv); otherwise it was made
    on an earlier run with the same retrieved pages, and is carried over.
    """
    judgments: dict[str, dict] = {}

    def take(path: Path, keep=lambda row: True, same_text=False):
        with Path(path).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                value = row.get("judgment", "").strip().lower()
                if value in JUDGMENTS and keep(row):
                    judgments[row["id"]] = {"judgment": value, "same_text": same_text, "file": Path(path).name}

    take(eval_dir / "judgments_v1_hybrid_bge.csv")                       # Phase 16: v1 + tables
    take(eval_dir / "judgments_rewrite.csv", lambda r: r["setup"] == "llm")   # Phase 17: final rewriter
    take(eval_dir / "judgments_multi.csv", same_text=True)               # Phase 18: re-judged
    return judgments


# --- LLM judge ---------------------------------------------------------------

JUDGE_PROMPT = """You grade answers from a question-answering system over company annual reports (Form 10-K).

You get the question, a reference answer written by a person, the system's answer, and the passages the system retrieved. Judge only against these. Do not use outside knowledge.

Return JSON only, in exactly this form:
{
  "correctness": "correct" | "partial" | "wrong",
  "unsupported_claims": ["..."],
  "faithful": true | false,
  "completeness": "complete" | "partial" | "missing",
  "relevant": true | false,
  "reason": "one or two sentences"
}

Definitions:
- correctness: compared with the reference answer. "correct" = the key facts match (rounding and extra correct detail are fine); "partial" = some key facts right but an important one missing or wrong; "wrong" = the main answer is wrong, or the system refused although the reference shows the answer exists. If the reference says NOT IN DOCUMENT, a refusal is "correct" and any substantive answer is "wrong".
- unsupported_claims: factual claims in the answer that the passages do not support (numbers, dates, causes, names). Each passage header shows its report, company and fiscal year end; facts stated in a header count as supported. Sentences starting "Interpretation:" are opinions, not claims. Calculated results (growth rates, margins) are supported if their inputs are in the passages.
- faithful: true if unsupported_claims is empty. A refusal is faithful.
- completeness: does the answer cover the reference answer's key points? A correct refusal is "complete".
- relevant: does the answer address the question that was asked?"""


def _format_passages(chunks: list[dict], max_chars: int | None = None) -> str:
    """The passages with the same kind of header the answering model saw.

    Phase 19 finding: without the company and fiscal year end in the header, the judge
    flagged "the fiscal year ended June 30, 2026" as unsupported, although the answering
    model had been given exactly that in its source headers.
    Phase 21 finding: passages used to be cut at 1,500 characters, so with 2,000-character
    chunks the judge flagged claims from the unseen end of a chunk. Passages are now
    shown in full unless max_chars is set.
    """
    from finsight.rag_pipeline import _readable_date
    blocks = []
    for c in chunks:
        header = f"{source_code(c)} | {c.get('company', '')} {c.get('doc_type', '10-K')}"
        if c.get("period_end"):
            header += f", fiscal year ended {_readable_date(c['period_end'])}"
        blocks.append(f"[{header} | p. {c['page']} | {c.get('item', '')}]\n{c['text'][:max_chars] if max_chars else c['text']}")
    return "\n\n".join(blocks)


def parse_judge_reply(text: str) -> dict:
    """The JSON object in the judge's reply, validated."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in judge reply: {text[:100]!r}")
    verdict = json.loads(match.group(0))
    if verdict.get("correctness") not in JUDGMENTS:
        raise ValueError(f"bad correctness: {verdict.get('correctness')!r}")
    if verdict.get("completeness") not in ("complete", "partial", "missing"):
        raise ValueError(f"bad completeness: {verdict.get('completeness')!r}")
    verdict["unsupported_claims"] = list(verdict.get("unsupported_claims") or [])
    verdict["faithful"] = bool(verdict.get("faithful")) and not verdict["unsupported_claims"]
    verdict["relevant"] = bool(verdict.get("relevant"))
    return verdict


def make_judge(client, model: str, max_tokens: int = 4000):
    """A function (row, retrieved chunks) -> verdict dict, using a Claude model as the judge."""
    from finsight.rag_pipeline import estimate_cost

    def judge(row: dict, chunks: list[dict]) -> dict:
        content = (f"Question: {row['question']}\n\nReference answer: {row['ground_truth']}\n\n"
                   f"System answer:\n{row['answer']}\n\nRetrieved passages:\n\n{_format_passages(chunks)}")
        try:
            response = client.messages.create(model=model, max_tokens=max_tokens, system=JUDGE_PROMPT,
                                              messages=[{"role": "user", "content": content}])
            text = "".join(b.text for b in response.content if b.type == "text")
            verdict = parse_judge_reply(text)
            verdict["cost_usd"] = estimate_cost(model, response.usage.input_tokens, response.usage.output_tokens)
            verdict["error"] = None
        except Exception as exc:              # noqa: BLE001 - one failed grade must not stop the run
            logger.warning("Judge failed for %s: %s", row["id"], exc)
            verdict = {"correctness": None, "faithful": None, "completeness": None, "relevant": None,
                       "unsupported_claims": [], "reason": None, "cost_usd": 0.0, "error": str(exc)}
        verdict["id"] = row["id"]
        verdict["judge_model"] = model
        return verdict

    return judge


# --- agreement between judge and human ---------------------------------------

def agreement(human: list[str], judge: list[str]) -> dict:
    """Exact agreement and Cohen's kappa (agreement corrected for chance).

    Kappa: 1 = perfect, 0 = no better than chance. Above ~0.6 is usually read as
    substantial agreement.
    """
    pairs = [(h, j) for h, j in zip(human, judge) if h and j]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "exact": None, "kappa": None, "confusion": {}}
    observed = sum(h == j for h, j in pairs) / n
    h_counts, j_counts = Counter(h for h, _ in pairs), Counter(j for _, j in pairs)
    expected = sum(h_counts[c] * j_counts[c] for c in JUDGMENTS) / (n * n)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    confusion = Counter(f"human {h} / judge {j}" for h, j in pairs if h != j)
    return {"n": n, "exact": round(observed, 3), "kappa": round(kappa, 3), "confusion": dict(confusion)}


# --- failure analysis --------------------------------------------------------

FAILURE_TYPES = ("retrieval", "over-cautious refusal", "generation", "label")


def failure_type(row: dict, judgment: str, label_issues: set[str] = frozenset()) -> str | None:
    """Where a wrong or partial answer failed. None for correct answers.

    - label: the answer was fine but the label (expected pages / reference) was off
    - retrieval: no expected page among the retrieved chunks
    - over-cautious refusal: evidence retrieved, but the system said "not found"
    - generation: evidence retrieved, the answer was wrong or incomplete anyway
    """
    if judgment == "correct" or not row["expected_pages"]:
        return None
    if row["id"] in label_issues:
        return "label"
    if not row.get("retrieval_hit"):
        return "retrieval"
    if not row.get("found"):
        return "over-cautious refusal"
    return "generation"
