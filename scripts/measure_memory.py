"""Measure the app's memory use and answer time (Phase 23b), to choose the deployment settings.

Run from the project root:   python scripts/measure_memory.py           (full pipeline)
                              python scripts/measure_memory.py --no-reranker
                              python scripts/measure_memory.py --upload data/raw/SOME_10K.pdf
                              (also indexes that PDF the way an app upload does, then asks 1 question about it)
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
    if "--upload" in sys.argv:
        from pathlib import Path

        from finsight.uploads import build_upload_store, check_upload, suggest_ticker, upload_pipeline, upload_spec

        pdf = Path(sys.argv[sys.argv.index("--upload") + 1])
        start = time.perf_counter()
        report = check_upload(pdf.read_bytes())
        print(f"Quality gate: {report.status} in {time.perf_counter() - start:.0f} s, peak memory {peak_mb():.0f} MB")
        meta = report.metadata
        spec = upload_spec(meta["company"] or "Uploaded", suggest_ticker(meta["company"]), meta["fiscal_year"] or 2026,
                           meta["fiscal_year_end"])
        start = time.perf_counter()
        store = build_upload_store(report, spec, rag.retriever.retriever.model)
        print(f"Embedded {store.index.ntotal} chunks in {time.perf_counter() - start:.0f} s, "
              f"peak memory {peak_mb():.0f} MB")
        upload_rag = upload_pipeline(rag, store, spec)
        result, _, seconds = ask(upload_rag, "What was total revenue in the most recent fiscal year?")
        print(f"{seconds:5.1f} s | found={result['found']} | peak memory {peak_mb():.0f} MB | {result['answer'][:120]}")
        sys.exit(0)

    for question, company in [("What was Microsoft's total revenue in fiscal year 2026?", "Microsoft"),
                              ("Which company had faster revenue growth in fiscal year 2026, Microsoft or NVIDIA?", None),
                              ("What risks does NVIDIA describe related to export controls on sales to China?", "NVIDIA")]:
        result, _, seconds = ask(rag, question, company)
        print(f"{seconds:5.1f} s | found={result['found']} | peak memory {peak_mb():.0f} MB | {question[:60]}")
