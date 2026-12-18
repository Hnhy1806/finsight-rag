"""Pre-compute the app's sample answers once (about $0.01), so clicking a sample costs nothing.

Run from the project root:   python scripts/build_sample_answers.py
Writes app/sample_answers.json. Re-run it whenever the pipeline or the reports change.
"""
from pathlib import Path

from finsight.app_support import SAMPLE_QUESTIONS, save_samples, to_payload
from finsight.service import ask, build_pipeline

OUT = Path(__file__).resolve().parents[1] / "app" / "sample_answers.json"

if __name__ == "__main__":
    rag = build_pipeline()
    payloads, total = {}, 0.0
    for sample in SAMPLE_QUESTIONS:
        result, rewrite, seconds = ask(rag, sample["question"], sample["company"])
        payloads[sample["question"]] = to_payload(result, rewrite, seconds)
        total += payloads[sample["question"]]["cost_usd"]
        print(f"{sample['label']:32} found={result['found']!s:5} citations_valid={payloads[sample['question']]['citations_valid']}")
    save_samples(payloads, OUT)
    print(f"Saved {len(payloads)} answers to {OUT} (cost ${total:.4f})")
