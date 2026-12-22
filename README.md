# FinSight RAG — Financial Report RAG Analyst

A retrieval-augmented generation (RAG) system that answers questions about companies' annual
reports (Form 10-K) with page-level citations, does its arithmetic in code, and says so when the
evidence isn't there. It works on the built-in Microsoft and NVIDIA reports or on a 10-K you upload.
Built in plain Python (no LangChain) and evaluated with hand-labelled questions.

**Live demo: [rag-finsight.streamlit.app](https://rag-finsight.streamlit.app/)**

![FinSight RAG home page](docs/screenshots/home.png)

## Contents

- [The problem](#the-problem)
- [What it does](#what-it-does)
- [Upload your own 10-K](#upload-your-own-10-k)
- [Architecture](#architecture)
- [Data](#data)
- [How the pipeline works](#how-the-pipeline-works)
- [Design decisions, each tested](#design-decisions-each-tested)
- [Evaluation](#evaluation)
- [Results](#results)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [REST API](#rest-api)
- [Run it locally](#run-it-locally)
- [Project structure](#project-structure)

## The problem

A 10-K runs to more than a hundred pages of narrative, risk factors and financial tables. A general
chatbot asked about it may answer from memory, mix up fiscal years or companies, or invent a figure
that sounds right. For financial questions an answer is only useful if it can be checked.

FinSight's rule: **every factual statement must come from the report and point to the page it came
from.** If the report does not contain the answer, the system says so.

## What it does

Ask about Microsoft's and NVIDIA's fiscal 2026 10-Ks, for example:

- *What was Microsoft's operating margin in fiscal year 2026?* → 46.78%, calculated in Python from
  operating income and revenue, both cited to p. 50.
- *Which company had faster revenue growth?* → NVIDIA 65% vs Microsoft 18%, each with its own fiscal
  year end (January 25 vs June 30, 2026).
- *What was Microsoft's cryptocurrency revenue?* → "I could not find evidence for this in the
  available documents."

Every answer shows its sources, and a checker confirms that each number appears on the page it cites:

![An answer with its cited source passage open](docs/screenshots/answer.png)

"Show retrieval details" exposes the whole retrieval process: which report the question was routed to,
the rewritten search queries, the calculator call and the reranked passages with their scores.

![Retrieval details: question analysis, search queries, calculator and ranked passages](docs/screenshots/retriever.png)

**About the demo:** six sample questions are pre-computed (instant, free). Live questions cost about
$0.001 each (Claude Haiku 5.5) and take about 5–10 seconds when run locally; on the free host, which has
far less CPU, expect 20–60 seconds, longest for ratio questions (which run extra searches and reranking).
The demo allows 15 questions per visitor session and 200 per day in total, under a monthly API spending
cap. The app sleeps after 12 hours without visitors; the first load after that takes about a minute.

## Upload your own 10-K

The app can also answer questions about a 10-K you upload (sidebar → "Upload your own 10-K"):

1. **Quality gate.** Before indexing, the report is checked: text layer (scanned PDFs fail), Form 10-K
   cover, page headers/footers the cleaner recognised, Items 1/1A/7/8, leftover repeated lines,
   tables. *Fail* stops; *warn* shows the reasons and lets you decide. Company and fiscal year are read
   from the cover page for you to confirm.
2. **Session-only index.** The report is embedded into an in-memory index for your session only: it is
   never saved or shared, and it disappears when you leave. The PDF is deleted as soon as it is read.
3. **Same pipeline.** Questions go through the same evaluated pipeline (rewriting, hybrid search,
   reranking, calculator, citation check), searching only your report.

Limits in the demo: 20 MB, 250 pages, 2 uploads per session. Tip: replace the suggested ticker with the
real one (e.g. `KO`), since it is used in citations such as `[KO FY2025, p. 63]`.

![Uploaded Coca-Cola 10-K: quality gate result and a return-on-equity answer with citations](docs/screenshots/upload.png)

**Tested on two reports the pipeline had never seen** (Apple FY2026, Coca-Cola FY2025; 12 questions
checked by hand): 8 of 10 answerable questions correct and 2 partial, both questions about
other companies refused, no invented figures. The gate flagged Apple's unfamiliar footer and passed
Coca-Cola. Details in [eval/README.md](eval/README.md).

## Architecture

```mermaid
flowchart LR
    subgraph IDX["Indexing (once per report)"]
        direction LR
        A["10-K PDFs"] --> B["Extract text + tables<br/>PyMuPDF"]
        B --> C["Clean<br/>headers, footers, Item tracking"]
        C --> D["Chunk 1,000 / 150<br/>+ metadata: company, year, page, Item"]
        D --> E["Embed<br/>bge-small-en-v1.5"]
        E --> F[("FAISS index<br/>+ BM25")]
        U1["Uploaded 10-K"] --> G["Quality gate<br/>pass / warn / fail"]
        G --> F2[("Session-only<br/>index")]
    end
    subgraph QRY["Answering (every question)"]
        direction LR
        Q["Question"] --> R["Detect company<br/>filter or compare"]
        R --> S["Rewrite query<br/>Claude Haiku<br/>+ ratio inputs"]
        S --> T["Hybrid search<br/>vector + BM25, RRF"]
        T --> U["Rerank top 20 → 5<br/>bge-reranker-base"]
        U --> V["Grounded answer<br/>Claude Haiku 5.5<br/>+ calculator tool"]
        V --> W["Citation check<br/>pages + numbers"]
    end
    F --> T
    F2 --> T
    W --> X["Answer + sources<br/>Streamlit app · REST API"]
```

## Data

| Report | Fiscal year end | Pages | Chunks |
|---|---|---|---|
| Microsoft Form 10-K, FY2026 | June 30, 2026 | 124 | 556 |
| NVIDIA Form 10-K, FY2026 | January 25, 2026 | 93 | 478 |

Both are public filings. The PDFs are not committed (download them from each company's Investor
Relations site into `data/raw/`); the app ships the built index in `app/store/`.

The two companies use different PDF layouts (Microsoft prints a page header with the Part and Item;
NVIDIA prints a footer page number and its Items appear only as headings), so the cleaner supports both.

Two more reports, Apple FY2026 and Coca-Cola FY2025, were used only to test the upload feature on
layouts the pipeline had never seen; they are not bundled with the app.

## How the pipeline works

1. **Extraction** (`document_loader.py`, `tables.py`). PyMuPDF reads each page and keeps its page
   number for citations. Financial tables are rebuilt as labelled rows, because plain extraction
   separates numbers from their year headers:
   `Earnings per share: Diluted | 2026: 17.95 | 2025: 13.64 | 2024: 11.80`.
2. **Cleaning** (`text_cleaning.py`). Removes repeated headers, footers and page numbers, and records
   each page's Part and Item (e.g. Item 1A Risk Factors), without touching numbers or headings.
3. **Chunking** (`chunking.py`). Recursive splitting into about 1,000-character chunks with
   150-character overlap, never across pages, so every chunk has exactly one page to cite.
4. **Embeddings and index** (`embeddings.py`, `vector_store.py`). bge-small-en-v1.5 (384 dimensions,
   runs locally) and a FAISS inner-product index; metadata is stored alongside each vector.
5. **Question analysis** (`query_analysis.py`). Detects which company is named (including MSFT/NVDA)
   and turns that into a hard filter; comparison questions are searched per company.
6. **Query rewriting** (`query_rewriting.py`). Claude Haiku turns vague questions into 2–3 search
   phrasings (e.g. "capex" → "additions to property and equipment"). Rewrites that add numbers, years
   or companies are discarded so they cannot change the question's meaning.
   For ratios the reports never write out (net margin, return on equity, total expenses…), each input
   line item is searched too, so the calculator gets both numbers.
7. **Hybrid retrieval** (`retriever.py`, `lexical.py`). Vector search and BM25 keyword search, merged
   with Reciprocal Rank Fusion.
8. **Reranking** (`reranker.py`). A cross-encoder rescores the top 20 candidates against the question;
   the best 5 (4 per company for comparisons) go to the model.
9. **Grounded generation** (`rag_pipeline.py`). The prompt requires answers only from the supplied
   passages, a citation for every fact, the company name for every figure and a refusal when evidence is
   missing. Arithmetic goes through a calculator tool (`calculator.py`) that checks each input
   against its cited page.
10. **Citation check** (`citations.py`). Code verifies that every cited page was retrieved and every
    number in the answer appears on the page it cites.

## Design decisions, each tested

Each main setting was chosen by a controlled comparison on the evaluation questions, not by intuition.
Full tables are in [eval/README.md](eval/README.md).

| Decision | Alternatives tested | Evidence | Choice |
|---|---|---|---|
| Arithmetic | LLM calculates in its answer | Correct answers 18/25 → 21/25 with a calculator tool | Python calculator tool |
| Tables | Plain extracted text | 18% of number-heavy chunks had no year; table questions 9/10 → 10/10 with labelled rows plus reranking | Tables as labelled rows |
| Search | Vector only; BM25 only | Hit@5 0.886 / 0.914 / **0.943** (hybrid); the methods miss different questions | Hybrid with RRF |
| Reranker | None; MiniLM; bge-reranker-base | MiniLM lowered Hit@5 to 0.857 (weak on table rows); bge fixed a question no earlier setup answered | bge-reranker-base |
| Query rewriting | None; synonym glossary; LLM | Correct answers 36 / 38 / **39** of 44, refusals unchanged | LLM rewriting |
| Chunk size | 500 / 75; 2,000 / 300 | Judged correct 54 / **55** / 53; invalid citations 5 / **0** / 6 | 1,000 / 150 |
| Embedding model | bge-base; voyage-finance-2 (finance-trained, API) | Better on vector search alone, but in the full pipeline bge-small had the best Hit@5 (0.946 vs 0.911 / 0.875) and embeds a question in 16 ms vs 151 ms | bge-small |
| Prompt | A more "helpful" version | Removed all 4 false refusals but made 6 unsupported claims vs 2 | The cautious prompt |
| Deployment | App without the reranker | Peak memory 1,176 MB vs 727 MB; both fit the host, and removing the reranker costs quality | Reranker kept |
| Ratio questions | Rely on query rewriting alone | On uploaded reports, "net margin", "return on equity" and "total expense" were refused (the reports never write them out); also searching each ratio's input line items fixed all three, and retrieval for 63 of 64 evaluation questions was unchanged | Search ratio inputs |

## Evaluation

The evaluation separates **retrieval** (did the right page reach the model?) from **generation**
(was the answer correct and faithful to it?), so failures can be traced to the right stage.

**Ground truth.** 64 questions with reference answers and expected pages, written from the 10-K text
and verified against the PDFs: fact lookup, explanation, comparison, risk, segment, multi-step
calculation, table, vague phrasing, two-company and unanswerable questions. Plus 13 "trap" questions
built to tempt invention (near misses, false premises, wrong periods). Some questions were written by
hand; the rest were drafted with AI assistance and checked against the source text.

**Retrieval metrics.** Hit@5 (an expected page is in the top 5), Recall@5, Precision@5 and MRR
(how high the first expected page ranks), plus *evidence hit*: whether the reference figure itself
appears in the retrieved text.

**Answer metrics.**
- Correctness, judged by hand against the reference.
- An LLM judge (Claude Sonnet 5.5, a different and stronger model than the one answering) for
  faithfulness, completeness and relevance. Its correctness verdicts were validated against the hand
  judgments: 100% agreement, Cohen's kappa 1.0.
- Citation validity, checked by code.
- Attribution: whether two-company answers assign every fact to the right company.

**Failure analysis.** Every wrong answer is classified as a retrieval failure, an over-cautious
refusal or a generation error.

## Results

Final system, measured (details and run files in [eval/README.md](eval/README.md)):

| Measure | Microsoft set | Two-company set |
|---|---|---|
| Retrieval Hit@5 | 0.909 (44 questions) | 0.917 (12 questions) |
| Retrieval MRR | 0.683 | 0.819 |
| Answerable questions correct (hand-judged) | 38 of 44 (+2 partial) | 10 of 12 (+1 partial) |
| Unanswerable questions refused | 7 of 7 | 1 of 1 |
| Faithfulness (LLM judge; an upper bound) | 98.0% | 92.3% |
| Facts attributed to the right company | n/a | 11 of 11 |

- **Citations:** 63 of 64 answers passed the automatic checker.
- **Hallucination traps:** no answer invented a figure, name or period on any of the 13 trap questions.
- **Where it fails (8 of 56):** 4 retrieval misses, 3 over-cautious refusals, 1 incomplete answer.
- **Unseen reports (uploaded Apple and Coca-Cola 10-Ks):** 8 of 10 correct, 2 partial, 2 of 2
  off-report questions refused.

## Limitations

- **Small scope.** Two built-in reports, one fiscal year, plus two uploaded test reports. Results on
  64 (and 12) questions are indicative, not precise: several design decisions were won by one or two
  questions.
- **Unsupported claims, not invention.** About 3% of answers (2 of 64) contained a claim the
  passages don't support, for example a real number from the cited page attached to the wrong line
  item. The citation checker can't catch this, because the number *is* on the page; human review did.
- **Over-caution.** 3 answerable questions were refused although the evidence was retrieved. The
  stricter prompt was kept on purpose, because the alternative made more unsupported claims.
- **The faithfulness score is an upper bound.** The LLM judge missed some unfaithful claims that a
  human review found.
- **New report layouts.** Cleaning knows a few header/footer styles. The quality gate reports when a
  layout isn't recognised (Apple's footer, for example); citations still use PDF page numbers and stay
  correct, but leftover footer text adds noise to the chunks.
- **Broad questions.** "List all the risks about X" answers are accurate but incomplete when the
  topic spans more pages than the five chunks the model sees.
- **Tables.** Only tables with year columns are rebuilt as labelled rows; others stay as text.
- **Vague and segment questions** retrieve least well (Hit@5 0.67 for vague phrasings).
- **Speed on the free host.** Answers that take 5–10 s locally can take up to a minute on the free
  Streamlit server, mainly because the reranker runs on a small, shared CPU.

## Future improvements

- More companies and years, with metadata filters by fiscal year (the code is ready; it needs reports).
- More header/footer styles in the cleaner (e.g. "Company | Year Form 10-K | page"), driven by
  quality-gate warnings.
- Quarterly reports (10-Q), which number their sections differently.
- Answering from partial evidence with explicit caveats, to reduce over-cautious refusals.
- A larger evaluation set to separate small differences between configurations.

## REST API

The same pipeline is also available as a REST API (FastAPI), so other programs can use it: a
dashboard, a script that asks many questions, another application. Like the Streamlit app, it calls
`finsight.service`, so it answers with exactly the evaluated system.

| Endpoint | Purpose |
|---|---|
| `GET /health` | server status and questions left today |
| `GET /reports` | the indexed reports and their fiscal year ends |
| `POST /ask` | question (+ optional company) in; answer, sources with passages, citation check, calculations, search queries, cost out |

Start it from the project root and open the interactive documentation at `http://localhost:8000/docs`:

    uvicorn api.main:app --reload

![Interactive API documentation generated by FastAPI](docs/screenshots/api_docs.png)

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the gross margin in fiscal year 2026?", "company": "NVIDIA"}'
```

```python
import requests

response = requests.post("http://localhost:8000/ask",
                         json={"question": "What was Microsoft's operating margin in fiscal year 2026?"})
body = response.json()
print(body["answer"])
for source in body["sources"]:
    print(source["label"])
```

- **Validation:** the question must be 1–500 characters and `company` must be an indexed company or
  alias (e.g. `MSFT`); anything else gets a `422` response explaining what is wrong.
- **Protection:** if `FINSIGHT_API_KEY` is set in `.env`, requests need the same value in an
  `X-API-Key` header (`401` otherwise). A daily question cap returns `429` when reached.
- **Errors:** a failed model call returns `502` with the error type; details go to the server log.
- **Not deployed:** the pipeline needs about 1.2 GB of memory, more than free hosting tiers offer,
  so the API runs locally. It handles one question at a time.

## Run it locally

    python3.13 -m venv .fin
    source .fin/bin/activate
    pip install -r requirements.txt
    pip install -e .
    cp .env.example .env          # then add your ANTHROPIC_API_KEY
    pytest                        # 284 tests
    streamlit run app/app.py

Rebuilding the index from the PDFs, running the evaluations and the experiments is done in the
notebooks (`notebooks/`, one per phase).

## Project structure

```
src/finsight/     pipeline: loading, cleaning, tables, chunking, embeddings, vector store,
                  query analysis, query rewriting, retrieval, reranking, RAG pipeline,
                  citations, calculator, quality gate, uploads, evaluation and metrics
app/              Streamlit app (built-in reports + uploads), bundled index (store/), sample answers
api/              REST API (FastAPI) over the same pipeline
notebooks/        one notebook per phase: exploration, experiments, evaluation runs
eval/             question sets, hand judgments, result files and the evaluation write-up
scripts/          sample-answer builder and memory measurement
tests/            unit tests (pytest)
docs/screenshots/ app screenshots
```

**Stack:** Python, PyMuPDF, sentence-transformers (bge-small, bge-reranker-base), FAISS, BM25,
Anthropic Claude API (Haiku 5.5 answers, Sonnet 5.5 judge), pandas, pytest, Streamlit, FastAPI.
