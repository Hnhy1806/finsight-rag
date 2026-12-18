# FinSight RAG — Financial Report RAG Analyst

A retrieval-augmented generation (RAG) system that answers questions about
financial reports with page-level citations, and says so when the evidence
isn't there.

## Live demo

**[rag-finsight.streamlit.app](https://rag-finsight.streamlit.app/)**: ask about Microsoft's and NVIDIA's
fiscal 2026 annual reports (Form 10-K).

![FinSight RAG home page](docs/screenshots/home.png)

Every answer:
- comes only from the reports, with a citation such as `[NVDA FY2026, p. 51]` for each fact;
- is checked automatically: every cited page must be among the retrieved sources, and every number in
  the answer must appear on the page it cites;
- shows the passages it used, so you can verify it yourself;
- says "I could not find evidence for this in the available documents" when the reports don't answer
  the question, instead of guessing.

Calculations (margins, growth rates) are done in Python from cited figures, not by the language model:

![An answer with its cited source passage open](docs/screenshots/answer.png)

**Show retrieval details** reveals how the answer was found: which report the question was routed to,
the rewritten search queries, the calculator call, and the reranked passages with their scores:

![Retrieval details: question analysis, search queries, calculator and ranked passages](docs/screenshots/retriever.png)

**About the demo**
- Six sample questions are pre-computed, so they are instant and free.
- Live questions take about 5–10 seconds and cost about $0.001 each (Claude Haiku 5.5). To protect
  the budget, the demo allows 15 questions per visitor session and 200 per day in total.
- The app sleeps after 12 hours without visitors; the first load after that takes about a minute.

## How it works

```
10-K PDFs → page text + tables (PyMuPDF) → cleaning → chunks with metadata (company, year, page, Item)
  → embeddings (bge-small-en-v1.5) → FAISS index
Question → company detection → query rewriting (LLM) → hybrid search (vector + BM25, RRF)
  → cross-encoder reranking (bge-reranker-base) → Claude Haiku 5.5 with a grounding prompt
  + calculator tool → answer with citations → citation check
```

Built with plain Python (no LangChain), so every step can be inspected and tested.

## Results

Measured on hand-labelled question sets; full details and every experiment are in
[eval/README.md](eval/README.md).

| Measure | Result |
|---|---|
| Retrieval Hit@5 (Microsoft set / two-company set) | 0.909 / 0.917 |
| Answerable questions answered correctly | 48 of 56 |
| Unanswerable questions correctly refused | 8 of 8 |
| Answers with valid citations | 63 of 64 |
| Fabricated answers on 13 "trap" questions | 0 |

Design choices (chunk size, embedding model, reranker, prompt) were each chosen by a controlled
experiment rather than by intuition; see eval/README.md.

## Data

- Microsoft Form 10-K, fiscal year ended June 30, 2026.
- NVIDIA Form 10-K, fiscal year ended January 25, 2026.

Download them from each company's Investor Relations site and place them in `data/raw/`. The PDFs are
not committed; the app ships a copy of the built index in `app/store/`.

## Run locally

    python3.13 -m venv .fin
    source .fin/bin/activate
    pip install -r requirements.txt
    pip install -e .
    cp .env.example .env          # then add your ANTHROPIC_API_KEY
    pytest                        # 236 tests
    streamlit run app/app.py

## Project structure

- `src/finsight/`: the pipeline (loading, cleaning, tables, chunking, embeddings, vector store,
  retrieval, reranking, query rewriting, RAG pipeline, citations, calculator, evaluation)
- `app/`: the Streamlit app, its bundled index and pre-computed sample answers
- `notebooks/`: one notebook per phase, used for exploration and experiments
- `eval/`: question sets, hand judgments, results and the evaluation write-up
- `scripts/`: sample-answer and memory-measurement scripts
- `tests/`: unit tests
