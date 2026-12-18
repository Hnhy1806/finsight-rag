"""Measure the app's memory use and answer time (Phase 23b), to choose the deployment settings.

Run from the project root:   python scripts/measure_memory.py           (full pipeline)
                              python scripts/measure_memory.py --no-reranker
Asks 3 questions (about $0.003). Streamlit Community Cloud throttles above ~690 MB and
stops above ~2.7 GB.
"""
import resource
import sys
import time

from finsight.service import ask, build_pipeline


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3     # macOS: bytes; Linux: kilobytes


if __name__ == "__main__":
    reranker = None if "--no-reranker" in sys.argv else "default"
    print(f"Python baseline: {peak_mb():.0f} MB")
    start = time.perf_counter()
    rag = build_pipeline(reranker_model=None) if reranker is None else build_pipeline()
    print(f"Pipeline loaded in {time.perf_counter() - start:.0f} s, peak memory {peak_mb():.0f} MB")
    for question, company in [("What was Microsoft's total revenue in fiscal year 2026?", "Microsoft"),
                              ("Which company had faster revenue growth in fiscal year 2026, Microsoft or NVIDIA?", None),
                              ("What risks does NVIDIA describe related to export controls on sales to China?", "NVIDIA")]:
        result, _, seconds = ask(rag, question, company)
        print(f"{seconds:5.1f} s | found={result['found']} | peak memory {peak_mb():.0f} MB | {question[:60]}")
