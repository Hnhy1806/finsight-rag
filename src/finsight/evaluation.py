"""Run the evaluation set through the pipeline and summarise results by question type."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

JUDGMENTS = ("correct", "partial", "wrong")


def load_eval_set(path: str | Path) -> list[dict]:
    """Load the hand-verified questions (one JSON object per line)."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _is_expected(chunk: dict, expected_pages: list) -> bool:
    """An expected page is a number (any report) or "NVDA FY2026 p. 40" (one report)."""
    from finsight.citations import source_code
    label = f"{source_code(chunk)} p. {chunk['page']}"
    return any(chunk["page"] == e if isinstance(e, int) else label == e for e in expected_pages)


def first_hit_rank(expected_pages: list, retrieved: list[dict]) -> int | None:
    """Rank (1-based) of the first retrieved chunk on an expected page, or None if none."""
    for r in retrieved:
        if _is_expected(r, expected_pages):
            return r["rank"]
    return None


def cited_companies(result: dict) -> list[str]:
    """Companies whose reports the answer cites, from its citations and the passages shown."""
    by_code = {}
    for p in result.get("passages", []):
        from finsight.citations import source_code
        by_code[source_code(p)] = p["company"]
    codes = [s.rsplit(" p. ", 1)[0] for s in result["citation_check"].get("cited_sources", [])]
    return sorted({by_code[c] for c in codes if c in by_code})


def evaluate_one(rag, item: dict, company: str | None = None) -> dict:
    """Ask one question and record what happened, ready for scoring.

    `company` simulates the app's company picker (e.g. the Microsoft regression run).
    If the item lists `companies`, the answer's citations are checked against them.
    """
    retriever = getattr(rag, "retriever", None)
    if hasattr(retriever, "last_rewrite"):
        retriever.last_rewrite = None        # a question that skips retrieval must not show the previous rewrite
    result = rag.answer(item["question"], company=company) if company else rag.answer(item["question"])
    companies = cited_companies(result)
    expected_companies = item.get("companies")
    answerable = bool(item["expected_pages"])
    hit_rank = first_hit_rank(item["expected_pages"], result["retrieved"]) if answerable else None
    return {
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "ground_truth": item["ground_truth"],
        "expected_pages": item["expected_pages"],
        "needs_calculation": item.get("needs_calculation", False),
        "answer": result["answer"],
        "found": result["found"],
        "retrieved_pages": [r["page"] for r in result["retrieved"]],
        "retrieved_chunk_ids": [r.get("chunk_id") for r in result["retrieved"]],
        "filter_reasons": (result.get("analysis") or {}).get("reasons", []),
        "filtered_chunks": sum(bool(r.get("filtered")) for r in result["retrieved"]),
        "retrieved_scores": [round(r["score"], 4) for r in result["retrieved"] if "score" in r],
        "retrieval_hit": hit_rank is not None if answerable else None,
        "hit_rank": hit_rank,
        "refused_correctly": (not result["found"]) if not answerable else None,
        "cited_pages": result["citation_check"]["cited_pages"],
        "cited_sources": result["citation_check"].get("cited_sources", []),
        "cited_companies": companies,
        "expected_companies": expected_companies,
        # Phase 18: does the answer cite exactly the companies the question is about?
        "attribution_ok": (sorted(companies) == sorted(expected_companies))
                          if expected_companies and result["found"] else None,
        "comparison": (result.get("analysis") or {}).get("comparison", False),
        "citations_valid": result["citation_check"]["valid"],
        "invalid_pages": result["citation_check"].get("invalid_pages", []),
        "unsupported_numbers": result["citation_check"].get("unsupported_numbers", []),
        "uncited_sentences": result["citation_check"].get("uncited_sentences", []),
        "calculations": result.get("calculations", []),
        "truncated": result["truncated"],
        "error": result["error"],
        "rewrite": getattr(retriever, "last_rewrite", None),   # Phase 17: what was searched
        "output_tokens": result["output_tokens"],
        "cost_usd": result["cost_usd"],
        "model": result["model"],
    }


def run_eval(rag, items: list[dict], company: str | None = None) -> list[dict]:
    """Evaluate every item, logging progress. `company`: see evaluate_one."""
    rows = []
    for i, item in enumerate(items, start=1):
        logger.info("[%d/%d] %s", i, len(items), item["id"])
        rows.append(evaluate_one(rag, item, company=company))
    return rows


def save_results(rows: list[dict], out_dir: str | Path, label: str) -> Path:
    """Write results to eval/results/<timestamp>_<label>.jsonl and return the path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d_%H%M}_{label}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def judgment_sheet(rows: list[dict], path: str | Path) -> Path:
    """Write a CSV for hand-scoring each answer as correct / partial / wrong (e.g. in Excel)."""
    sheet = pd.DataFrame([
        {"id": r["id"], "type": r["type"], "question": r["question"],
         "ground_truth": r["ground_truth"], "answer": r["answer"], "judgment": "", "comment": ""}
        for r in rows
    ])
    sheet.to_csv(path, index=False)
    return Path(path)


def load_judgments(path: str | Path) -> dict[str, str]:
    """Read the filled-in sheet back. Rejects any judgment that isn't correct/partial/wrong."""
    sheet = pd.read_csv(path, dtype=str).fillna("")
    judgments = {}
    for _, row in sheet.iterrows():
        value = row["judgment"].strip().lower()
        if value and value not in JUDGMENTS:
            raise ValueError(f"{row['id']}: judgment must be one of {JUDGMENTS}, got {value!r}")
        if value:
            judgments[row["id"]] = value
    return judgments


def summarize_by_type(rows: list[dict], judgments: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per question type: retrieval hit rate, answered/refused, citations, cost, judgments."""
    df = pd.DataFrame(rows)
    if judgments:
        df["judgment"] = df["id"].map(judgments)
    summary = df.groupby("type").agg(
        n=("id", "count"),
        retrieval_hit_rate=("retrieval_hit", lambda s: s.dropna().astype(float).mean()),
        answered_rate=("found", "mean"),
        refused_correctly_rate=("refused_correctly", lambda s: s.dropna().astype(float).mean()),
        citations_valid_rate=("citations_valid", "mean"),
        avg_cost_usd=("cost_usd", "mean"),
    )
    if judgments:
        for label in JUDGMENTS:
            summary[label] = df.groupby("type")["judgment"].apply(lambda s, lab=label: (s == lab).sum())
    return summary.round(3)

# --- Retrieval-only evaluation (Phase 15): no LLM, no API cost ---

def evaluate_retrieval(retriever, items: list[dict], mode: str, top_k: int = 5,
                       min_score: float | None = None, analyzer=None,
                       label: str | None = None) -> list[dict]:
    """Retrieve for every answerable question the way the pipeline would, and record the hit rank.

    Questions without expected pages (unanswerable) are skipped: retrieval metrics
    need a right answer to look for. With an analyzer, its filters are applied with
    fallback, and questions it refuses (unknown company) are skipped too.
    `label` names the setup in the results (default: the mode), e.g. "hybrid+minilm".
    Each row records the retrieval time in seconds.
    """
    rows = []
    for item in items:
        if not item["expected_pages"]:
            continue
        analysis = analyzer(item["question"]) if analyzer else None
        if analysis and analysis["unknown_company"]:
            continue
        filters = analysis["filters"] if analysis else None
        start = time.perf_counter()
        retrieved = retriever.retrieve(item["question"], top_k=top_k, min_score=min_score,
                                       filters=filters, fallback=bool(filters), mode=mode)
        seconds = time.perf_counter() - start
        hit_rank = first_hit_rank(item["expected_pages"], retrieved)
        rows.append({
            "id": item["id"],
            "type": item["type"],
            "mode": label or mode,
            "expected_pages": item["expected_pages"],
            "retrieved_pages": [r["page"] for r in retrieved],
            "retrieved_chunk_ids": [r["chunk_id"] for r in retrieved],
            "hit": hit_rank is not None,
            "hit_rank": hit_rank,
            "seconds": round(seconds, 4),
            "rewrite": getattr(retriever, "last_rewrite", None),
        })
    return rows


def retrieval_metrics(rows: list[dict]) -> pd.DataFrame:
    """Hit@k, MRR and average retrieval time per mode.

    Hit@k: share of questions with at least one expected page in the top k.
    MRR (mean reciprocal rank): average of 1 / rank of the first expected page,
    counting 0 for a miss. 1.0 means the right page is always ranked first.
    """
    df = pd.DataFrame(rows)
    df["reciprocal_rank"] = df["hit_rank"].map(lambda r: 1 / r if pd.notna(r) else 0.0)
    return df.groupby("mode", sort=False).agg(
        n=("id", "count"),
        hit_at_k=("hit", "mean"),
        mrr=("reciprocal_rank", "mean"),
        avg_seconds=("seconds", "mean"),
    ).round(3)


def compare_modes(rows: list[dict], base: str, other: str) -> pd.DataFrame:
    """Questions whose hit rank differs between two modes, for inspection."""
    df = pd.DataFrame(rows)
    a = df[df["mode"] == base].set_index("id")
    b = df[df["mode"] == other].set_index("id")
    out = pd.DataFrame({
        "type": a["type"],
        f"{base}_rank": a["hit_rank"],
        f"{other}_rank": b["hit_rank"],
        f"{base}_pages": a["retrieved_pages"],
        f"{other}_pages": b["retrieved_pages"],
    })
    changed = out[f"{base}_rank"].fillna(99) != out[f"{other}_rank"].fillna(99)
    return out[changed]


# --- retrieval through the full pipeline (Phase 21) ---

def evidence_numbers(ground_truth: str) -> set[float]:
    """The figures in a reference answer ("$182,935 million" -> 182935.0), years excluded."""
    from finsight.citations import numbers_in
    return {n for n in numbers_in(ground_truth) if n >= 100 or n != int(n)}


def evaluate_pipeline_retrieval(rag, items: list[dict], company: str | None = None,
                                label: str = "") -> list[dict]:
    """Retrieve exactly as rag.answer() would (company analysis, per-company comparisons,
    rewriting, reranking) without calling the answering LLM.

    evidence_hit: does any retrieved chunk contain a figure from the reference answer?
    Page-level hits cannot tell whether the chunk WITH the answer was retrieved or just
    another chunk of the same page; chunk size changes exactly that.
    """
    from finsight.citations import numbers_in
    rows = []
    for item in items:
        if not item["expected_pages"]:
            continue
        start = time.perf_counter()
        found = rag.retrieve_only(item["question"], company=company)
        seconds = time.perf_counter() - start
        retrieved = found["retrieved"]
        hit_rank = first_hit_rank(item["expected_pages"], retrieved)
        figures = evidence_numbers(item["ground_truth"])
        chunk_figures = set().union(*(numbers_in(r["text"]) for r in retrieved)) if retrieved else set()
        rows.append({
            "id": item["id"], "type": item["type"], "mode": label,
            "expected_pages": item["expected_pages"],
            "retrieved_pages": [r["page"] for r in retrieved],
            "retrieved_chunk_ids": [r["chunk_id"] for r in retrieved],
            "hit": hit_rank is not None, "hit_rank": hit_rank,
            "evidence_figures": sorted(figures),
            "evidence_hit": bool(figures & chunk_figures) if figures else None,
            "context_chars": sum(len(r["text"]) for r in retrieved),
            "seconds": round(seconds, 4),
        })
    return rows
