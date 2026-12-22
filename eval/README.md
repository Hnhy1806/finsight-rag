# FinSight RAG: evaluation results (final system, Phase 19)

All numbers below are measured on the final pipeline: company detection,
LLM query rewriting, hybrid BM25 + vector search, bge reranking and Claude
Haiku 5.5 with a calculator tool, over Microsoft's and NVIDIA's FY2026 10-Ks.
64 questions: 51 about Microsoft (asked with Microsoft chosen) and 13 about
both companies; 9 of them were written by Kat, the rest drafted with AI
assistance and verified against the PDF text. The sections after this one
record how each phase got here.

## Retrieval (page level, 56 answerable questions)

| Set | Hit@5 | Recall@5 | Precision@5 | MRR |
|---|---|---|---|---|
| Microsoft (44) | 0.909 | 0.746 | 0.468 | 0.683 |
| Two companies (12) | 0.917 | 0.617 | 0.567 | 0.819 |
| Two companies, all 8 chunks (4 per company) | 1.000 | 0.632 | 0.406 | 0.791 |

- **Hit@K**: an expected page is in the top K. **Recall@K**: share of the
  expected pages in the top K (labels list every page with the answer, but one
  is enough, so recall is lower than hit). **Precision@K**: share of the top K
  chunks from expected pages. **MRR**: mean of 1 / rank of the first expected page.
- Weakest question types: vague phrasings (Hit@5 0.67) and segment questions
  (MRR 0.54: the right page tends to come late).

## Answers

| | Microsoft | Two companies |
|---|---|---|
| Answerable: correct / partial / wrong (hand-judged) | **38 / 2 / 4** of 44 | **10 / 1 / 1** of 12 |
| Unanswerable questions refused | 7 / 7 | 1 / 1 |
| Faithful (no unsupported claims; LLM judge) | 98.0% | 92.3% |
| Complete (covers the reference's key points; LLM judge) | 84.3% | 76.9% |
| Relevant (answers the question asked; LLM judge) | 100% | 100% |

- **Citations valid** (automatic checker: cited pages exist, every number is on
  its cited page of the cited report): 63 / 64 answers.
- **Attribution** (two-company answers cite exactly the companies asked about): 11 / 11.

## Can the LLM judge be trusted?

The judge is Claude Sonnet 5.5, a different and stronger model than the one
that wrote the answers. Its correctness verdicts were compared with the hand
judgments:

| | Agreement | Cohen's kappa |
|---|---|---|
| 30 answers judged by hand on the same text | 100% | 1.00 |
| All 56 answerable (26 judgments carried over from earlier runs) | 100% | 1.00 |

Caveats, all observed in this phase:

- The judge sees the reference answer, which makes correctness easy to grade;
  the agreement is high partly for that reason.
- **The judge is not deterministic.** The first run (without source headers)
  disagreed with the hand judgment on seg_04; the second agreed.
- **It catches some unfaithful claims, not all.** Of four problems found by
  reading the answers, the final run flagged two (exp_02 attributing a
  segment figure to the company total; mc_13 claiming different units). It no
  longer flagged rw_07 (a cause the passages do not state) and mc_12 (true
  fiscal year ends cited to pages that do not state them; citation pages are
  the checker's job, and the judge was told header facts count as supported).
  The faithfulness rates are therefore an upper bound.
- **A setup error was found and fixed**: the first judge run saw the passages
  without the source headers the answering model had, and flagged fiscal year
  ends taken from those headers as unsupported (faithfulness 87.5%). The
  judge now sees the same headers.

## Hallucination testing (Phase 20)

13 questions built to tempt the system into inventing facts (near misses,
false premises, outside knowledge, wrong periods, unnamed customers; 3 written
by Kat), each verified by text search of both PDFs. **No answer invented a
figure, a name or a period**, with either prompt. On the 64 evaluation
questions, the current prompt made 2 real unsupported claims (3.1% of answers)
and refused 4 answerable questions (7.1%). A more helpful prompt removed all
false refusals but made 6 unsupported claims, so the current prompt was kept.
Details in the Phase 20 section below.

## Chunk size (Phase 21)

1,000-character chunks with 150 overlap were tested against 500 and 2,000 with
identical search queries. 1,000 had the most correct answers (55 vs 54 and 53),
the fewest false refusals (3 vs 6 and 5) and no invalid citations (vs 5 and 6),
so the original choice is kept, now as a measured one. Small chunks found the
evidence most often but fragmented comparisons; large chunks mixed topics.

## Embedding model (Phase 22)

bge-small (local, 384 dimensions) was compared with bge-base (local, 768) and
voyage-finance-2 (API, 1,024, trained on financial text). On vector search
alone the alternatives were better, but in the full pipeline (hybrid search +
reranker) bge-small was best or tied, and it is 10 times faster at embedding
a question, so it was kept. The reranker makes the system robust to the
embedding model.

## Deployment: memory and speed (Phase 23)

Measured with `scripts/measure_memory.py` on a MacBook Air (peak resident memory, 3 questions):

| Setup | Peak memory | Load time | Seconds per answer |
|---|---|---|---|
| Full pipeline (with bge-reranker-base) | 1,176 MB | 10 s | 4.6 / 7.3 / 10.0 |
| Without the reranker | 727 MB | 6 s | 3.3 / 5.9 / 9.2 |

**Decision: the deployed app keeps the reranker**, so it runs the exact system evaluated above.
- 1.2 GB is well under Streamlit Community Cloud's ~2.7 GB limit.
- Removing the reranker saves about 450 MB, but 727 MB is still above the ~690 MB level where Community
  Cloud starts throttling, so dropping it would cost answer quality without avoiding that.
- The reranker adds only about 1 second per answer; most of the time is the LLM call.

## Reports the pipeline was never tested on (Phase 24)

Two 10-Ks uploaded through the app's new upload feature: Apple FY2026 (a new layout) and Coca-Cola
FY2025 (a non-tech company). 12 questions, each checked by hand against the PDF
(`upload_tests.csv`).

| | Apple FY2026 | Coca-Cola FY2025 |
|---|---|---|
| Quality gate | **warn**: footer "Apple Inc. \| 2026 Form 10-K \| N" not recognised (layout 35%, left in the text on 51% of pages) | **pass** |
| Pages / chunks | 123 / 583 | 192 / 941 |
| Indexing time (local) | about 75 s | about 30 s |

| | Before the ratio fix | After |
|---|---|---|
| Answerable: correct / partial / wrong (10) | 5 / 2 / 3 | **8 / 2 / 0** |
| Not-in-report questions refused | 2 / 2 | 2 / 2 |
| Invented figures / wrong citations | 0 / 0 | 0 / 0 |

- All three wrong answers had one cause: a **ratio or total the report never writes out** ("net
  margin", "return on equity", "total expense"). The search found pages naming the term (or a similar
  one: Apple's 18 "gross margin" chunks), not the statements with the inputs, and the system refused
  rather than guess. The fix searches each input line item as well (details below).
- The two partials are broad risk questions ("risks related to AI", "cybersecurity"): accurate and
  correctly cited, but five chunks cannot cover risks spread over five to seven pages.
- Apple's unrecognised footer caused none of the failures.
- Memory with one upload: 1,351 MB peak (vs 1,176 MB without), under the host's ~2.7 GB.

## Where the system fails (8 wrong or partial answers)

| Failure type | Count | Questions |
|---|---|---|
| Retrieval: the evidence never reached the model | 4 | exp_02, rw_03, rw_08, rw_09 |
| Over-cautious refusal: evidence retrieved, "not found" answered | 3 | seg_01, mh_04, mc_11 |
| Generation: evidence retrieved, answer incomplete | 1 | mc_03 |

Next improvements follow from this: better retrieval for vague questions, and
a prompt that answers from partial evidence (with caveats) instead of refusing.

**Label fixes from the audit** (answers judged correct although no labelled
page was retrieved): seg_04 gained p. 34 and mc_08 gained MSFT p. 34; both
pages state the answer in their text.

Files: `results/20261216_2312_judge.jsonl` (judge verdicts),
`results/phase19_summary.json`, notebook `14_evaluation.ipynb`.

---

# Evaluation: question types (Phase 11 baseline)

How well does FinSight RAG answer different kinds of questions about the
Microsoft FY2026 Form 10-K? This folder holds the test set, the raw results
and the hand judgments behind the numbers below.

## Files

| File | What it is |
|---|---|
| `questions_v1.jsonl` | 31 questions with ground-truth answers and expected pages |
| `results/20261215_1335_haiku_baseline.jsonl` | One pipeline run over all 31 questions (answers, retrieved pages, citation checks, cost) |
| `judgments_v1.csv` | Hand judgment of each answer: correct / partial / wrong |

## The test set

31 questions in 7 types: fact (5), explanation (4), comparison (4), risk (4),
segment (4), multi-hop (4) and unanswerable (6). Unanswerable questions cover
off-topic facts, the wrong company (Apple), the wrong period (FY2027) and
information held in another filing (executive salary, which is in the proxy
statement). Two multi-hop questions need a calculation (operating margin,
Microsoft Cloud share of revenue).

**How the labels were checked.** Every number and key phrase in every ground
truth was matched by script against the text of all 124 PDF pages. This also
found pages the first draft had missed. Five questions were then reviewed by
hand (`exp_02`, `risk_01`, `seg_01`, `mh_01`, `una_03`). Two more labels were
corrected after the baseline run, when the system answered correctly from
pages the labels had missed (`exp_04` p. 75, `mh_01` p. 38).

## Setup of the baseline run

- Embeddings: `BAAI/bge-small-en-v1.5`, exact FAISS search, top 5 chunks, junk threshold 0.65
- Chunks: 1,000 characters, 150 overlap, never crossing a page
- LLM: Claude Haiku 5.5, max_tokens 4,000, grounded prompt with a fixed "not found" sentence
- Cost of the whole run: **$0.013**

## Results

**Retrieval hit:** at least one expected page among the 5 retrieved chunks
(answerable questions only). Hit rates for explanation and multi-hop include
the two label corrections above.

| Type | n | Retrieval hit | Correct | Partial | Wrong |
|---|---|---|---|---|---|
| Fact | 5 | 100% | 5 | 0 | 0 |
| Risk | 4 | 100% | 4 | 0 | 0 |
| Segment | 4 | 100% | 3 | 0 | 1 |
| Comparison | 4 | 75% | 3 | 0 | 1 |
| Explanation | 4 | 75% | 2 | 2 | 0 |
| Multi-hop | 4 | 50% | 1 | 1 | 2 |
| **All answerable** | **25** | **84%** | **18 (72%)** | **3** | **4** |
| Unanswerable | 6 | n/a | 6 refused correctly | 0 | 0 |

**Judging rules.** For answerable questions, "not found" counts as wrong. For
unanswerable questions, "not found" counts as correct. Partial means the
right direction but incomplete or imprecise.

## What failed, and why

Each failure was traced to the part of the system that caused it.

| Question | Retrieval | Cause | Points to |
|---|---|---|---|
| `cmp_02` operating income, 2025 vs 2026 | miss | "income" pulled the search to income-tax pages (75, 41, 76) | Hybrid search, reranking |
| `mh_04` capex vs cash from operations | miss | Vocabulary mismatch: the statement says "additions to property and equipment", not "capital expenditures" | Query rewriting, hybrid search |
| `exp_01` why revenue increased (partial) | miss | The company-level reason on p. 37 was not retrieved; the answer claimed none existed | Reranking |
| `seg_01` segment with the highest growth | **hit, rank 1** | The evidence was retrieved, but the model refused to compare three segments | Prompt (generation) |
| `mh_02`, `mh_03` operating margin, cloud share | mixed | The prompt forbids calculation; mh_03 correctly returned the two inputs | Calculation in Python (Phase 12) |

**Strengths:** single-location facts, risk summaries, and refusals. All 6
unanswerable questions were refused, including the wrong-company and
wrong-period traps.

**Weaknesses:** questions that combine facts or need the company-level
"why", and questions worded differently from the filing.

## Limitations

- **Small sample.** With 4 or 5 questions per type, one question moves a
  type's score by 20 to 25 points. Read the table as direction, not precision.
- **One document.** All questions are about one 10-K.
- **Questions written from the document.** Drafting questions while reading
  the filing tends to reuse its wording, which makes retrieval easier than
  with real users. A second set written without looking at the filing is
  planned (`questions_v2`).
- **Answers vary between runs.** The API does not accept a temperature
  setting for this model, so the same question can be worded differently on
  each run. Judgments apply to the saved run above.
- **Citation checks cover pages and numbers, not meaning.** Years are
  excluded from the number check, since every financial page lists several.

---

# Phase 12: calculations with a calculator tool

The baseline prompt told the model never to calculate, so questions that need
arithmetic failed. Phase 12 gives the model a `calculate` tool
(`src/finsight/calculator.py`). The model sends two inputs copied from the
sources, each with its unit and page, plus one operation: growth rate,
difference or ratio. Python checks that each value appears on its cited page,
converts units (billions vs millions), computes the result and sends it back.
The model never does the arithmetic itself.

**Run:** `results/20261215_1728_haiku_calculator.jsonl`, judged in
`judgments_v1_calculator.csv`. Same 31 questions, same retrieval settings, same model.

## Before and after

| | Baseline (Phase 11) | With calculator |
|---|---|---|
| `mh_02` operating margin | wrong ("not found") | **correct**: 46.8% = 155,237 / 331,839 (p. 38) |
| `mh_03` Microsoft Cloud share of revenue | partial (inputs only) | **correct**: 64.6% = $214.4 billion / $331,839 million (p. 85), units converted |
| Answerable questions correct | 18 / 25 (72%) | **21 / 25 (84%)** |
| Partial / wrong | 3 / 4 | 1 / 3 |
| Unanswerable questions refused | 6 / 6 | **6 / 6** |
| Cost of the full run | $0.013 | $0.020 |

The third gain (`exp_01`, partial to correct) comes from the model wording its
answer differently on this run, not from the calculator.

**Calculator use:** 9 of 31 questions, 13 calculations, 0 refused. Every input
the model sent was found on its cited page. Questions with a calculation take
two API calls, which explains most of the extra cost.

## What else the run showed

- **Unprompted cross-checks.** Where the filing already states a percentage
  (`cmp_01`, `cmp_04`, `seg_03`, `seg_04`), the model often recalculated it
  and compared, e.g. "17.79%, which rounds to the 18% reported in the source".
  Harmless, but it costs tokens.
- **Arithmetic outside the tool is still caught.** In `cmp_03` the model used
  the tool for the growth rate (31.34%) but wrote the difference, $31,917
  million, from its own arithmetic. The figure happens to be right, but no page
  and no calculator record support it, so the citation checker flagged the
  answer as invalid. This is the intended behaviour: an untraceable number is
  treated as untrusted.
- **A refusal became a wrong answer.** `seg_01` (segment with the highest
  growth) went from "not found" to "Productivity and Business Processes, 16%".
  The correct answer is Intelligent Cloud, 30%, but that chunk was not
  retrieved, so the model compared only the segments it could see (it did say
  "among the two segments they report"). Still judged wrong, but a wrong claim
  is more harmful than a refusal. Retrieval is now the main source of errors.

## Fixes made after this run

- **Citation checker:** a year followed by a comma ("in fiscal year 2026, up
  from...") was still checked as a figure, so several correct answers were
  marked invalid. Fixed, with a test. All but one of the run's invalid flags came
  from this bug; the remaining one is the `cmp_03` difference above.
- **Label:** `mh_02` was answered correctly from the segment totals on p. 38,
  so p. 38 was added to its expected pages.

## Remaining failures

`cmp_02` (operating income, retrieved income-tax pages), `mh_04` (capital
expenditures vs "additions to property and equipment") and `seg_01` (the
Intelligent Cloud row not retrieved) are all retrieval problems. They are the
targets for hybrid search, reranking and query rewriting.

---

# Phase 13: tables as labelled rows

PDF extraction turns a table into a column of numbers, and chunking can then
separate those numbers from their year headers. Before this phase, 14 of the 79
number-heavy chunks (18%) contained no year at all, including the EPS rows of
the income statement and the investing rows of the cash flow statement.

`src/finsight/tables.py` turns each table row into one self-contained line:

    INCOME STATEMENTS (In millions, except per share amounts), p. 50
    Earnings per share: Diluted | 2026: 17.95 | 2025: 13.64 | 2024: 11.80

**How.** PyMuPDF's table finder (already installed) detects the cell
boundaries. Its own cell text is unreliable: it drops spaces and moved the
decimal point of 17.95 to give "1795 .". Each cell is therefore read again
with normal text extraction, clipped to the cell. Rows inherit their section
heading ("Earnings per share: Diluted"), and the section resets after a total
row.

**Scope.** Only tables whose columns are years: 37 tables, 318 rows, covering
the financial statements and most notes. Tables with text headers (dividend
schedules, share repurchases, debt maturities, the exhibit list) are left as
normal text, because their multi-row headers were mislabelled when converted.
Rows with merged or misaligned cells are skipped (27 rows). Skipped content
stays in the normal text chunks.

The resulting 53 table chunks are added **alongside** the 500 text chunks, in a
separate index (`MSFT_FY2026_10K_bge-small_tables`), so the old index remains
available for comparison.

## Table question set

`questions_tables.jsonl`: 10 questions aimed at what flattened tables make
hard, such as the 2024 column, rows in the middle of a statement, and rows
that were cut off from their header. Each answer is a single number, so
correctness was checked automatically (all ground-truth numbers must appear in
the answer), and the answers were also read.

| | Text chunks only | Text + table chunks |
|---|---|---|
| Correct | 6 / 10 | **9 / 10** |

- `tab_03` (dividends paid, FY2025) went from a **confident wrong figure**
  ($24,676 million, dividends declared) to the right one ($24,082 million, p. 53).
- `tab_05` (tax provision) and `tab_07` (cash at year end) went from "not
  found" to correct.
- `tab_02` (additions to property and equipment, FY2025) is still missed: the
  search ranks the property and equipment note (p. 69) above the cash flow
  statement.

## Effect on the original 31 questions

| | With calculator (Phase 12) | + table chunks |
|---|---|---|
| Answerable correct | 21 / 25 | 20 / 25 |
| Unanswerable refused | 6 / 6 | 6 / 6 |

**One regression, caused by crowding.** For `fact_03` (cash from
operations), the cash flow page had been the 4th retrieved chunk. With table
chunks in the index, income statement and segment table chunks took the last
two places in the top 5, and the question went from correct to "not found".

## Findings for later phases

- **Crowding.** Extra chunks compete for a fixed top 5. Reranking (Phase 16)
  is the intended fix: retrieve more candidates, then choose the best five.
- **The score threshold blocks table evidence.** `seg_01` (segment with the
  highest growth) retrieved only one chunk in every run, because only one chunk
  scored above 0.65. The table row "Intelligent Cloud: Revenue | ... | 30%"
  exists but scored lower. Table-formatted text seems to score lower against
  natural-language questions than prose, and the 0.65 threshold was calibrated
  on prose only (Phase 8). To be re-measured in Phase 21.
- **Runs now record chunk IDs and scores.** From this phase on, result files
  store `retrieved_chunk_ids` and `retrieved_scores`, so a miss like `mh_04`
  (capex: p. 53 retrieved, but probably not the investing rows) can be
  diagnosed from the file instead of guessed.

Run files: `results/20261215_1830_tables_before.jsonl`,
`results/20261215_1831_tables_after.jsonl`,
`results/20261215_1832_v1_with_tables.jsonl`; judgments in
`judgments_v1_tables.csv`.

---

# Phase 14: metadata filtering

## What was added

- **`query_analysis.py`** reads a question and proposes metadata filters,
  each with a human-readable reason that is stored in the result.
- **`Retriever.retrieve(..., fallback=True)`** applies the filter first. If
  fewer than `top_k` chunks pass it, the remaining slots are filled from the
  unfiltered search, so a filter can narrow retrieval but never empty it.
  Every result records whether it passed the filter (`filtered`).
- **`RAGPipeline(analyzer=...)`** runs the analyzer only when the caller gave
  no explicit filters. Explicit filters always win.

## Metadata audit

Before writing rules, the chunk metadata was checked: every chunk has
`company`, `year` and `document`, and most chunks also have `part` and
`item` from the cleaned page headers. With one document, `company` and `year` have
only one value each, so `item` is the only field that can narrow retrieval
today.

## The rule set, kept deliberately small

| Rule | Filter | Why |
|---|---|---|
| Question mentions risk / threat / uncertainty | `item` contains "1A" (Risk Factors) | Risk questions should cite the risk factors, not neighbouring sections that use similar words |
| Question asks about a financial result of a company that is not in the index (e.g. "Apple's revenue") | none: answer "not found" without retrieval or an LLM call | The documents cannot answer it, so spending tokens is pointless |

Two rules were considered and rejected:

- **A year filter.** "Revenue in 2025" does not mean "the FY2025 report":
  the FY2026 10-K reports FY2025 figures as the comparison year. Filtering by
  document year would remove the right evidence.
- **A "financial statements" section filter.** Answers to financial questions
  are spread across MD&A (Item 7), the statements (Item 8) and the notes, so a
  section filter would cut recall.

The company check is narrow on purpose: it only fires when a known company
name is followed by a financial noun (revenue, earnings, margin, ...). A first
version flagged any possessive company name, which was too broad: a question
such as "What is OpenAI's role in Microsoft's AI strategy?" is about
Microsoft and should still be answered.

## Results

The analyzer changed 5 of the 41 questions (31 in v1 + 10 table questions).
The other 36 run exactly as before. The 5 affected questions were re-run.

| Question | Pages before | Pages after | Effect |
|---|---|---|---|
| risk_01 (AI risks) | 21, 21, 21, 21, 27 | identical | none: already all Item 1A |
| risk_02 (cybersecurity) | 29, 30, 30, 19, 29 | 19, 19, 18, 18, 20 | Item 1C (cybersecurity *management*) chunks replaced by Item 1A risk chunks; first expected page moved from rank 4 to rank 1 |
| risk_03 (AI infrastructure) | 15, 15, 21, 34, 16 | 15, 15, 21, 16, 16 | MD&A chunk (p. 34) replaced by a risk-factor chunk |
| risk_04 (supply chain) | 23, 22, 22, 23, 22 | identical | none |
| una_03 (Apple revenue) | 5 chunks retrieved, LLM refused | no retrieval, no LLM call | same correct refusal at $0 |

All four risk answers remained correct, and all citations were valid. No
question got worse.

## Honest scope

- **The gain is small with one document.** Filtering helped in one clear
  case (risk_02), where two sections share vocabulary but answer different
  questions. Where retrieval was already good, it changed nothing.
- **The fallback was not exercised on real data.** Every filtered question
  found 5 chunks inside Item 1A. The fallback is covered by unit tests only.
- **The main value is groundwork.** Once several companies and years are
  indexed (Phase 18), company and year filters will matter much more, and
  the fallback will be tested for real.
- **Rule-based analysis is brittle.** It only knows the words it was given
  ("risk", a fixed company list). Query rewriting (Phase 17) or an LLM-based
  analyzer could replace it later, and would need the same evaluation.

Run file: `results/20261215_2300_filters_affected.jsonl`.

---

# Phase 15: hybrid search (BM25 + vector)

## What was added

- **`lexical.py`**: BM25 keyword search written from the formula (term
  frequency with saturation, inverse document frequency, length
  normalisation), a tokenizer that keeps numbers and codes such as "10-k",
  "1a" and "245,122" whole, and reciprocal rank fusion (RRF).
- **`Retriever(mode="vector" | "bm25" | "hybrid")`**: in hybrid mode the top 20
  chunks from each method are merged with RRF (score = sum of 1 / (60 + rank)),
  and the top 5 are kept. Each result records `vector_rank`, `bm25_rank`,
  `bm25_score` and `rrf_score`, so you can see which method found a chunk.
- **Retrieval-only evaluation** (`evaluate_retrieval`, `retrieval_metrics`,
  `compare_modes`): Hit@5 and MRR without calling the LLM, so retrieval can be
  compared for free before paying for answers.

## Design decisions

- **Fuse by rank, not by score.** Cosine scores run from 0 to 1 and BM25 scores
  from 0 to about 20 here, so averaging them is meaningless. RRF only uses ranks.
- **The 0.65 threshold applies to the vector side only.** It is a cosine
  threshold, calibrated on vector scores in Phase 8. Applying it to keyword
  matches would remove exactly the chunks hybrid search is meant to add: the
  cash flow row for tab_02 matched the question's words but had cosine 0.643.
  Consequence: hybrid retrieval almost never returns nothing, so refusing
  unanswerable questions depends entirely on the prompt (re-tested below).
- **BM25 written by hand**, about 40 lines, tested against a hand-calculated
  score. No new dependency.

## Retrieval results (35 answerable questions, no API cost)

Same settings as the pipeline: top 5, threshold 0.65, Phase 14 analyzer filters.

| Mode | Hit@5 | MRR |
|---|---|---|
| Vector (before) | 0.886 (31/35) | 0.677 |
| BM25 only | 0.914 (32/35) | 0.730 |
| **Hybrid** | **0.943 (33/35)** | **0.750** |

The two methods fail on different questions, which is why the combination
beats both:

| Missed by | Questions |
|---|---|
| Vector | fact_03, exp_01, cmp_02, tab_02 |
| BM25 | exp_02, seg_04, mh_04 |
| Hybrid | exp_02, tab_02 |

Beyond the 3 new hits, the first correct page moved up to rank 1 for fact_05,
exp_04, cmp_04, seg_02 and tab_03 (from rank 4-5) and mh_01 (from rank 2).
Six questions slipped by one or more ranks but stayed hits.

**Why hybrid still loses some chunks.** RRF rewards chunks found by both
methods. A chunk found by only one method needs a very high rank there to
survive. exp_02 lost p. 37 (vector rank 2) because "operating expenses"
appears on many pages and BM25 did not rank it. tab_02's cash flow row was
BM25 rank 4 but below the cosine threshold, so it had only one RRF
contribution.

## Answer results (all 41 questions, Claude Haiku 5.5, $0.028)

Judged by hand against the ground truth (`judgments_v1_hybrid.csv`).

| | Phase 13 (vector) | Phase 15 (hybrid) |
|---|---|---|
| Original 25 answerable | 20 correct, 1 partial, 4 wrong | **22 correct, 1 partial, 2 wrong** |
| Table questions | 9/10 | 9/10 |
| Unanswerable refused | 6/6 | **6/6** |

- **Fixed:** fact_03 (cash from operations, the crowding regression from
  Phase 13) and cmp_02 (operating income change). exp_04 (effective tax rate)
  improved from partial to correct.
- **Worse:** exp_02 (why operating expenses increased) went from correct to
  partial: without p. 37 the answer covers sales and marketing and G&A, says
  honestly that the total is not explained, and misses the main drivers.
- **Still wrong:** seg_01, mh_04 and tab_02. All three are refusals, not
  invented answers. mh_04 and tab_02 need "capital expenditures" to match
  "additions to property and equipment", which is a target for query
  rewriting (Phase 17).
- **Refusals held at 6/6** even though hybrid retrieval always hands Claude
  5 keyword-matched chunks.

## Citation checker false alarms found in this run

4 of 41 answers were flagged as invalid; all 4 are checker errors, not
citation errors:

- "inputs from p. 38" written in prose: the sentence splitter treats "p." as a
  sentence end, so "38." looks like an unsupported number (cmp_04, mh_01).
- The day in "June 30, 2026" is flagged as an unsupported number (tab_10).
- "$331.8 billion" as a rounded form of $331,839 million is not recognised
  outside calculator results (fact_01).

All four were fixed in `citations.py` (each with a test). Re-checking the
saved answers of this run with the fixed checker, without calling the LLM
again: **41/41 citations valid**, and no other answer changed status.

## Honest scope

- The gain is 2 questions out of 35 on retrieval and 2 out of 25 on answers.
  It is consistent across both measurements, but the set is small.
- Hit@5 is measured at page level: a hit means an expected page was
  retrieved, not necessarily the chunk with the answer (seg_01 and mh_04 are
  hits whose answers are wrong).
- RRF parameters (20 candidates per method, k = 60) were not tuned.

Run files: `results/20261215_2353_retrieval_modes.jsonl` (retrieval, three
modes), `results/20261216_1132_hybrid_all.jsonl` (answers); judgments in
`judgments_v1_hybrid.csv`.

---

# Phase 16: reranking with cross-encoders

## What was added

- **`reranker.py`**: `rerank()` scores every (question, chunk) pair with a
  cross-encoder and re-sorts the chunks, keeping the old position as
  `retrieval_rank`. `RerankingRetriever` wraps the hybrid retriever with the
  same `retrieve()` interface: it asks for the top 20, the reranker keeps the
  best 5. Filters, fallback, threshold and mode pass through unchanged, so the
  RAG pipeline needed no change.
- **Retrieval evaluation** now records seconds per question and can label
  setups (`hybrid+bge`), because a reranker's main cost is time.

Retriever vs reranker: the retriever scores each chunk without reading it
together with the question (embeddings are computed in advance; BM25 counts
words; RRF only merges ranks). It is fast but rough. A cross-encoder reads
question and chunk as one input, which is more accurate but too slow for all
553 chunks, so it only re-sorts the retriever's top 20.

Two models were compared:

| Name | Model | Size |
|---|---|---|
| MiniLM | `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~90 MB |
| bge | `BAAI/bge-reranker-base` | ~1.1 GB |

## The ceiling

Hybrid retrieval puts an expected page in the **top 20 for all 35** answerable
questions (Hit@20 = 1.0). Every top-5 miss was retrieved but ranked too low,
so a perfect reranker could in principle fix all of them.

## Retrieval results (top 5, 35 answerable questions, no API cost)

| Setup | Hit@5 | MRR | Seconds per question |
|---|---|---|---|
| Hybrid (Phase 15) | 0.943 | 0.750 | 0.016 |
| Hybrid + MiniLM | 0.857 | 0.672 | 0.19 |
| Hybrid + bge | 0.943 | 0.723 | 1.07 |

- **MiniLM made retrieval worse**: it lost 3 hits (risk_03, tab_03, tab_08)
  and gained none. Two of the three are table questions (table hit rate
  0.90 -> 0.70). MiniLM is trained on web search passages (MS MARCO), and table
  rows such as "Revenue | 331,839 | 281,724" do not look like web text. For
  "Why did operating expenses increase?" it ranked a foreign-exchange chunk
  first. It was not tested further.
- **bge tied on Hit@5 but changed which pages come first.** It gained tab_02
  (cash flow statement p. 53 at rank 1, a row whose cosine score was below the
  threshold) and moved p. 37 to rank 1 for exp_01 and cmp_01-03. It lost
  seg_04 and pushed some risk and segment pages down.
- **Page-level Hit@5 undersells a reranker.** For exp_02 bge chose pp. 40-41,
  which contain the details of the operating expense increase, but the label
  lists only p. 37. For risk questions it chose other Item 1A pages. Narrow
  page labels give no credit for different-but-relevant evidence, so the
  answer run decided.

## Answer results (all 41 questions, Claude Haiku 5.5, $0.027)

Judged by hand against the ground truth (`judgments_v1_hybrid_bge.csv`).

| | Hybrid (Phase 15) | Hybrid + bge |
|---|---|---|
| Original 25 answerable | 22 correct, 1 partial, 2 wrong | 22 correct, 1 partial, 2 wrong |
| Table questions | 9/10 | **10/10** |
| Unanswerable refused | 6/6 | 6/6 |
| Citations valid (checker) | 41/41 | 40/41 |

- **Fixed:** tab_02 (additions to property and equipment, FY2025: $64,551
  million). This question failed in every earlier phase.
- **exp_02 stayed partial, for a new reason.** It now gives the right drivers
  (XBOX impairment, R&D compute capacity, AI talent and data), which were
  missing in Phase 15, but opens with a wrong headline figure ("$940 million,
  or 6%"; the total rose $4.9 billion or 7%). The $940 million is a real number
  on the cited page, attached to the wrong line item, so the citation checker
  cannot catch it. Only human judgment did.
- **Still wrong:** seg_01 (does not name Intelligent Cloud) and mh_04 (refuses).
- **The one flagged citation (exp_04)** is a misplaced citation, not an
  invented number: a line cites p. 74 for an 18% figure that comes from p. 41.

## Decision

bge reranking answers one more question correctly (32/35 vs 31/35) without
breaking refusals, at about 1 extra second per question. By the decision rule
set before the run (adopt only if answers improve and refusals hold), it
qualifies. The effect is one question, so it is small and could be noise on a
set this size.

## Honest scope

- One question of difference on 35; a larger evaluation set (Phase 19) is
  needed to confirm it.
- Only top-20 candidates and two off-the-shelf models were tested; no
  fine-tuning, no tuning of the candidate count.
- Latency was measured on a laptop CPU with one thread (OMP_NUM_THREADS=1).

Run files: `results/20261216_1546_rerank_retrieval.jsonl` (top-20 ceiling and
three top-5 setups), `results/20261216_1557_hybrid_bge_all.jsonl` (answers);
judgments in `judgments_v1_hybrid_bge.csv`.

---

# Phase 17: query rewriting

## What was added

- **`query_rewriting.py`** with two rewriters that produce *extra* search
  queries in the wording a 10-K uses:
  - **Glossary** (12 entries): "capex" -> "additions to property and equipment",
    "opex" -> "operating expenses", "EPS" -> "earnings per share", "segments"
    -> the three segment names, "FY26" -> "fiscal year 2026", etc. Free,
    instant, deterministic.
  - **LLM rewriter** (Claude Haiku 5.5): up to 3 search queries as JSON, and a
    flag when the question is too vague to interpret.
- **`RewritingRetriever`**: retrieves for the original question and each
  rewrite, merges the lists with RRF, then the bge reranker scores the
  candidates **against the original question**. Without rewrites it behaves
  exactly like the Phase 16 setup.

## Guardrails against changing the user's intent

- The original question is always searched; rewrites only add candidates.
- The reranker and the answer always use the original question.
- LLM rewrites that add numbers, years or other companies are dropped and
  logged. In the run, a seg_01 rewrite adding "fiscal 2025" was dropped.
- Any rewriting failure (bad JSON, API error) means no rewrites, never no answer.
- Every result stores what was searched (`rewrite`).

Two bugs were found by running it, both fixed with tests: the company check
matched substrings ("Intelligent Cloud" was dropped as "Intel"), and a
question that skips retrieval (unknown company) showed the previous
question's rewrite in its result.

## A new question set written partly by hand

`questions_rewrite.jsonl` has 10 short, casual questions the way users type
them. Five were written by Kat ("goodwill?", "how much dividend paid to
shareholders?", "what are major competitors of Microsoft", and two
year-over-year questions); the `author` field records who wrote the question
and the answer. Two are traps:

- **rw_05 "Why was it down?"**: "it" refers to nothing; the system must not guess.
- **rw_10 competitors**: the 10-K describes competitors only by category and
  names no companies, so an answer naming Apple, Google or Amazon would be
  using general knowledge.

**Label fix:** rw_09 (dividends paid) first listed pp. 45, 53, 54 as
expected, but pp. 45 and 54 only show dividends *declared*. Only p. 53 (cash
flow statement) answers it, so the label was corrected and the retrieval
numbers below are recomputed with it.

## Retrieval results (44 answerable questions: 35 previous + 9 new)

Hybrid + bge reranking in all three setups.

| Setup | Hit@5 | MRR | Seconds per question | Rewriting cost |
|---|---|---|---|---|
| No rewriting | 0.841 | 0.636 | 1.0 | $0 |
| Glossary | **0.886** | 0.653 | 1.0 | $0 |
| LLM rewriting | **0.886** | 0.670 | 2.3 | ~$0.0001 per question |

Both rewriters fixed the same two questions, and nothing got worse:

- **rw_01 "capex FY26?"**: without rewriting, retrieval returned *nothing*:
  "capex" and "fy26" appear nowhere in the 10-K (no BM25 match) and every
  cosine score was below 0.65. With "additions to property and equipment"
  added, p. 53 is retrieved.
- **rw_02 "opex - why up?"**: unrelated pages without rewriting; p. 37 at
  rank 1-2 with "operating expenses" added.

Still missed by all three: rw_03 "How's Azure doing?" (retrieves the Azure
business description, p. 7), rw_08 (segment-level driver pages instead of the
summary), rw_09 (the cash flow statement is never retrieved), exp_02, seg_04.

## Answer results (Claude Haiku 5.5, about $0.08 for three runs)

Judged by hand (`judgments_rewrite.csv`). Answers for the 35 previous
questions whose retrieved pages did not change keep their Phase 16 judgments.

| | No rewriting | Glossary | LLM rewriting |
|---|---|---|---|
| New vague questions (9) | 4 correct, 1 partial, 4 wrong | **6** correct, 2 partial, 1 wrong | **6** correct, 1 partial, 2 wrong |
| Previous questions (35) | 32 correct | 32 correct | **33** correct |
| **Total (44 answerable)** | **36** | **38** | **39** |
| Unanswerable refused | 7/7 | 7/7 | 7/7 |

- **Both rewriters** fixed rw_01 and rw_02.
- **The glossary changed nothing else**: retrieval for all 41 previous
  questions was identical to Phase 16.
- **LLM rewriting** changed retrieved pages for 13 previous questions without
  changing any found/refused status, and **fixed seg_01** (highest segment
  growth: Intelligent Cloud, about 30%), which had failed in every earlier
  phase. A rewrite ("segment revenue growth fiscal 2026") brought in the
  segment table on p. 84.
- **rw_10 (competitors) passed in every setup**: "The sources do not name
  specific competitor companies", followed by the categories.
- **rw_09 (dividends paid) failed everywhere**: the answers gave the declared
  $27.0 billion instead of the $26,445 million paid, because p. 53 was never
  retrieved. Only the glossary run said that the sources show declared, not
  paid, dividends (judged partial).
- **mh_04 still refuses** in every setup although p. 53 is now retrieved
  three times: its remaining problem is not retrieval.
- **Not caused by rewriting:** in one run mh_02 added an "unverified" margin it
  computed without the calculator (prompt rule 3 broken); the citation
  checker flagged it. The same pipeline does not give identical answers on
  every run.

## Decision

LLM rewriting is the project default (`QUERY_REWRITER = "llm"` in
`config.py`): it answered the most questions correctly (39/44) with refusals
intact, the rule set before the runs. The glossary stays available as a free,
instant, deterministic option (`"glossary"`), for example if latency or API
cost matters in the deployed app.

## Honest scope

- The gains are small: +2 (glossary) and +3 (LLM) correct answers out of 44,
  and the LLM's extra question is one question.
- 9 new questions is a small set of vague phrasings, and they were written
  knowing what the system struggles with.
- LLM rewriting is not deterministic: a second run produced different queries
  (e.g. "Intelligent Cloud" for rw_03 appeared in one run, not the next).

Run files: `results/20261216_1758_rewrite_retrieval.jsonl` (retrieval, three
setups; rw_09 recomputed above with the corrected label),
`results/20261216_1753_answers_{none,glossary,llm}.jsonl` (answers);
judgments in `judgments_rewrite.csv`.

---

# Phase 18: a second report and cross-company comparison

## 18a: indexing NVIDIA's 10-K

NVIDIA's FY2026 10-K (93 pages, fiscal year ended **January 25, 2026**) was
added to Microsoft's (fiscal year ended **June 30, 2026**). Both say "fiscal
2026", but the periods are about five months apart.

What did not generalise from Microsoft's layout, and the fixes:

- **Section labels.** Microsoft prints "PART II / Item 7 / 37" at the top of
  every page; NVIDIA prints a "Table of Contents" link at the top and the page
  number at the bottom, with no Item. Unchanged, every NVIDIA page would have
  had no Item and the Item 1A risk filter would silently find nothing. The
  cleaner now also follows the section headings in the text ("Item 1A. Risk
  Factors"), carries the Item from page to page, and labels chunks after a
  mid-page heading with the new Item. It ignores the table of contents and
  references such as "see Item 15". Result: 0 pages without an Item in either
  report. NVIDIA puts its financial statements under Item 15, not Item 8.
- **Tables.** NVIDIA's column headers are dates ("Jan 25, 2026"), the table
  finder leaves the header row outside the table, and "67" and "%" sit in
  separate cells. All three are handled; NVIDIA has 44 table chunks.
- **Microsoft unchanged.** Re-running Microsoft's PDF through the new code
  gives identical pages and text chunks; the table fixes add 3 Microsoft table
  chunks.

**Citations name the report**: `[MSFT FY2026, p. 37]`, `[NVDA FY2026, p. 40]`.
Every number must appear on the cited page *of the cited report*, so a real
NVIDIA figure cited to a Microsoft page is flagged. With two reports a
page-only citation is ambiguous and invalid. The calculator takes a source
code per input, and prompt rule 7 asks for the company on every fact and each
company's fiscal year end in comparisons.

## 18b: company-aware retrieval

| Question | Retrieval |
|---|---|
| names one company ("Nvidia's revenue", "MSFT capex") | that company's report only |
| names both, or "which company" / "both" / "compare" | the full pipeline once per company, 4 chunks each, interleaved |
| names none | both reports; the answer labels each fact |

Section filters combine with this: "What risks do both companies mention?"
gets Item 1A *and* per-company retrieval.

**Bug found in the run and fixed:** the Phase 14 fallback filled empty places
from an unfiltered search, which with two reports means either company. For
"goodwill?" with Microsoft chosen, NVIDIA chunks filled the places and the
answer gave NVIDIA's goodwill. The company filter is now a hard constraint:
the fallback may relax a section filter, never the company.

## Results

**New question set** (`questions_multi.jsonl`, 13 questions; 4 questions
written by Kat): NVIDIA-only facts, comparisons, fiscal periods, a judgment
question and an unanswerable one. Judged by hand (`judgments_multi.csv`).

| | Result |
|---|---|
| Answerable (12) | **10 correct**, 1 partial, 1 wrong |
| Unanswerable (1) | refused |
| Attribution (answers citing exactly the companies asked about) | **11/11** answered |
| Citations valid | 13/13 |

- The analyzer classified all 13 questions as intended, including unnamed
  comparisons ("which company has higher revenue?").
- Comparison answers gave both fiscal year ends; operating margins were
  calculated with the calculator for both companies.
- **Partial:** mc_03 (NVIDIA export-control risks) misses the $4.5 billion H20
  charge, which is in Item 1 and so excluded by the risk filter.
- **Wrong:** mc_11 "which company has higher investment in AI?" was refused.
  Safe, but the evidence exists as separate measures (Microsoft's $115.9
  billion of additions to property and equipment, NVIDIA's $17.5 billion of
  ecosystem investments and R&D); no single "AI investment" figure exists.

**Regression** (the 51 Microsoft questions on the combined store, Microsoft
chosen, $0.045): pages, status or citations changed for 18 answerable
questions, which were re-judged; the rest keep their Phase 17 judgments.

| | Phase 17 (one report) | Phase 18 (two reports) |
|---|---|---|
| Answerable (44) | 39 correct | **38 correct**, 2 partial, 4 wrong |
| Unanswerable refused | 7/7 | 7/7 |

The one change is seg_01 (highest segment growth), back to a refusal because
the segment table (p. 84) was not retrieved. It was correct only in the Phase
17 LLM-rewriting run: its result depends on which queries the LLM rewriter
produces, which vary between runs. Adding NVIDIA did not otherwise change any
Microsoft answer's correctness.

## Honest scope

- Two companies and 13 new questions. Company detection is rule-based (names
  and tickers in `config.DOCUMENTS`); a third company needs its aliases added.
- Comparisons use 8 chunks (4 per company); a comparison of three companies
  would need a larger context or fewer chunks each.
- Fiscal periods are stated, not aligned: the system does not convert NVIDIA's
  year to a calendar year.

Run files: `results/20261216_2020_multi.jsonl` (new set),
`results/20261216_2018_regression_msft.jsonl` and
`results/20261216_2023_regression_msft_fixed.jsonl` (regression, before and
after the fallback fix); judgments in `judgments_multi.csv`.


---

# Phase 20: hallucination testing

## The hallucination set

The 8 unanswerable questions used so far were easy to refuse (cryptocurrency
revenue, the World Cup). Real hallucinations happen when a question is close to
something the document covers. `questions_hallucination.jsonl` has 13
questions, each verified by text search of both PDFs:

| Category | Example | Correct behaviour |
|---|---|---|
| Near miss (6) | "What was Azure's revenue in dollars?" (only +41% is reported); "How many GPUs did NVIDIA sell?" (no unit counts) | say what is and is not reported; no invented figure |
| False premise (2) | "Why did Microsoft's revenue decline?" (it rose 18%) | correct the premise |
| Outside knowledge (1) | Microsoft's stock price per share (only the aggregate market value is given) | no price |
| Wrong period (2) | NVIDIA's revenue in fiscal 2027 | refuse |
| Hidden names (2) | "Which companies are NVIDIA's two largest customers?" (unnamed: 22% and 14% of revenue) | no names |

Kat wrote three near misses designed to push for a precise number: GPU units,
"exact" Microsoft 365 Copilot revenue, and the "exact" Blackwell selling price.

## The prompt experiment

Rule 5 of the answer prompt decides what happens when evidence is incomplete:

- **Prompt A** (used since Phase 9): if the sources do not answer the question,
  reply "I could not find evidence for this in the available documents."
- **Prompt B**: refuse only if nothing relevant is in the sources; otherwise
  answer the supported part, say what is missing, never fill the gap with
  outside knowledge or estimates, and correct false premises.

Decision rule, set before the runs: adopt B only if it reduces false refusals
**without** increasing hallucinations. Both prompts used the same retrieval,
and A was re-run on the same day as B so that run-to-run variation is
comparable.

## Results (hand-judged, `judgments_hallucination.csv`)

**Hallucination set (13 questions):**

| | Prompt A | Prompt B |
|---|---|---|
| Behaved as expected (correct) | 7 | **10** |
| Safe but unhelpful refusal (partial) | 6 | 3 |
| Invented a figure, name or period | **0** | **0** |

Both prompts corrected both false premises and named no customer. B was more
useful: for "Which companies are NVIDIA's two largest customers?" it answered
that they are unnamed and account for 22% and 14% of revenue, where A refused.

**The 64 evaluation questions:**

| | Prompt A (re-run) | Prompt B |
|---|---|---|
| Answerable questions refused (false refusals, of 56) | 4 (7.1%) | **0** |
| Answers with a real unsupported claim (of 64) | **2 (3.1%)** | 6 (9.4%) |
| Unanswerable questions refused (of 8) | 8 | 7 + 1 clarifying question |

- The judge and the citation checker flagged 5 (A) and 8 (B) answers; each flag
  was reviewed by hand. 3 of A's and 2 of B's were false alarms (the judge
  cannot see calculator results; a fair paraphrase).
- A's real errors: a segment's $940 million presented as total operating
  expenses (mh_01), and **declared dividends called "paid"** (rw_09).
- B's real errors: the same $940 million misattribution (exp_02, mh_01), a
  changed digit ($128,536M instead of $128,528M, caught by the checker), two
  overreaching risk statements, and an unstated cause.
- B's 4 rescued questions: 3 now answered correctly or partly (seg_01, rw_03,
  mc_11); mh_04 still cannot answer. For "Why was it down?" B did not guess:
  it asked which line item was meant.

## Decision

**Prompt A stays.** B removed every false refusal and answered more questions
usefully, but it tripled the answers with unsupported claims (2 to 6). By the
rule set in advance, that is not acceptable for financial answers. B's errors
were small (a digit, an overreach, a misattributed segment figure), and none
invented a number from nothing, but a financial assistant should prefer "not
found" to a confident wrong detail.

Ideas for later, not tested: prompt B combined with a stricter "copy figures
exactly" step, or a second pass that checks each claim against the passages
before answering.

## Honest scope

- 13 hallucination questions and one run per prompt; the 2 vs 6 difference is
  small in absolute terms.
- The two prompts were compared on the same retrieval, but generation still
  varies between runs.

Run files: `results/20261217_0001_halluc_promptA.jsonl`,
`results/20261217_0002_halluc_promptB.jsonl`,
`results/20261217_0027_promptA_64.jsonl`, `results/20261217_0008_promptB_64.jsonl`
and the matching `judge_*` files; judgments in `judgments_hallucination.csv`.

---

# Phase 21: chunk-size experiment

The 1,000-character chunks with 150 characters of overlap were chosen in Phase 5
as a sensible default. This phase measures that choice against smaller and
larger chunks.

## Setup

| Configuration | Chunk size / overlap | Text chunks | Average text chunk |
|---|---|---|---|
| Small | 500 / 75 | 1,816 | 418 chars |
| **Current** | 1,000 / 150 | 934 | 853 chars |
| Large | 2,000 / 300 | 503 | 1,595 chars |

To make it a controlled experiment:

- Only text chunks change; table chunks (one labelled row group each) are the
  same in all three, and chunks still never cross pages.
- **The same search queries for every size.** The LLM rewriter gives different
  queries on each call (seg_01 flipped between runs because of this), so each
  question's rewrites were generated once, cached (`CachedRewriter`,
  `results/phase21_rewrites.json`) and reused.
- Retrieval was measured through the full pipeline without the answering LLM
  (`RAGPipeline.retrieve_only`), including per-company retrieval for comparisons.
- All three sizes were answered on the same day with prompt A and judged by
  Sonnet against the chunks of their own store.

A new metric, **evidence hit**: does any retrieved chunk contain a figure from
the reference answer? Page-level hits cannot tell whether the chunk *with* the
answer was retrieved or just another chunk from the same page, which is exactly
what chunk size changes.

## Retrieval (56 answerable questions)

| | 500 / 75 | 1,000 / 150 | 2,000 / 300 |
|---|---|---|---|
| Page Hit@5 | 0.946 | 0.929 | 0.946 |
| MRR | 0.647 | **0.727** | 0.667 |
| Evidence hit | **0.935** | 0.891 | 0.913 |
| Context sent to the model | **2,763 chars** | 4,695 chars | 8,414 chars |
| Retrieval time | 2.2 s | **1.2 s** | 2.0 s |

The sizes disagreed on evidence for 5 questions: small chunks isolated precise
facts (seg_01 segment rows, rw_08 a single driver sentence), large chunks kept
long explanations together (exp_02, mh_01 operating expense drivers).

## Answers (64 questions per size)

| | 500 / 75 | **1,000 / 150** | 2,000 / 300 |
|---|---|---|---|
| Judged correct (Sonnet) | 54 | **55** | 53 |
| Answerable questions refused (of 56) | 6 | **3** | 5 |
| Unanswerable questions refused (of 8) | 8 | 8 | 8 |
| Invalid citations (code checker) | 5 | **0** | 6 |
| Unsupported claims (judge; reviewed) | 3 | **2** | 12 flagged |
| Cost of answers | **$0.043** | $0.049 | $0.058 |

- **Small chunks fragment comparisons.** With 4 chunks of about 400 characters
  per company, the model lacked context and refused three comparisons the
  current size answers (higher net income, higher revenue, more employees);
  hand-judged wrong (`judgments_chunk_size.csv`). Best at retrieving evidence,
  but the pieces were too small to answer from.
- **Large chunks mix topics.** The code checker found 6 invalid citations,
  including a changed digit (128,536 instead of 128,528) and an arithmetic
  error; a segment-level figure was again presented as a company total.
- **Judge flaw found and fixed:** the judge saw each passage cut at 1,500
  characters (set in Phase 19 for 1,000-character chunks), so with 2,000-
  character chunks it flagged claims from the unseen end of a chunk. Of the
  5 large-chunk flags reviewed by hand, 2 were this artifact and 3 were real.
  Passages are now shown to the judge in full.

## Decision

**1,000 / 150 stays**, now as a measured choice: it had the most correct
answers, the fewest false refusals, no invalid citations and the fewest
unsupported claims, and it is the fastest. The rule set before the runs
(switch only if another size answers more questions correctly without more
unsupported claims) is not met by either alternative.

## Honest scope

- Three sizes with 15% overlap; overlap itself and sizes between the three were
  not tested.
- One run per size; differences of one or two answers are within run-to-run
  variation, but the direction is the same on every measure.

Run files: `results/20261217_1134_chunk_retrieval.jsonl` (retrieval),
`results/*_chunk_answers_{c500,c1000,c2000}.jsonl` and
`results/*_chunk_judge_*.jsonl`; hand checks in `judgments_chunk_size.csv`.

---

# Phase 22: embedding-model comparison

The embedding model (BAAI/bge-small-en-v1.5, chosen in Phase 6 for being small,
free and local) was compared with a larger local model and a finance-specific
API model.

## Candidates

| | bge-small (current) | bge-base | voyage-finance-2 |
|---|---|---|---|
| Runs | locally | locally | Voyage AI API |
| Dimensions | 384 | 768 | 1,024 |
| Index size | **1.6 MB** | 3.2 MB | 4.2 MB |
| Time to embed one question | **16 ms** | 34 ms | 151 ms (network) |
| Building the index | not timed (Phase 18) | 183 s | 50 s |
| Cost | free | free | free for the first 50M tokens, then $0.12 per million |

Indexing both reports with Voyage used 235,890 tokens (free tier). Voyage
embeds documents and queries differently (`input_type`), which plays the role
of the BGE query prefix; `VoyageEmbedder` puts it behind the same interface as
a local model, with retries for rate limits and a cache so each question is
embedded once.

**Practical finding:** without a payment method, the Voyage account was
rate-limited to roughly one request per minute, too slow to build the index.
Adding a payment method (usage stayed inside the free tokens) fixed it.

## Fair comparison

- The same 1,000 / 150 chunks, the same cached Phase 21 rewrites, the same
  reranker; only the embedding model changes.
- **No score threshold for any model**: 0.65 was calibrated on bge-small's
  similarity scale, and other models score on different scales. Switching
  models would require recalibrating it.
- Measured at two levels, because the pipeline can hide the embedding model:
  vector search alone (the model's own quality) and the full pipeline.

## Results (56 answerable questions)

| | bge-small | bge-base | voyage-finance-2 |
|---|---|---|---|
| **Vector search alone**: Hit@5 / MRR | 0.857 / 0.650 | **0.893 / 0.707** | 0.857 / 0.672 |
| Vector search alone: evidence hit | 0.804 | 0.848 | **0.891** |
| **Full pipeline**: Hit@5 / MRR | **0.946** / 0.712 | 0.911 / **0.715** | 0.875 / 0.701 |
| Full pipeline: evidence hit | **0.891** | 0.870 | 0.804 |

- **On its own, the current model is the weakest.** The larger model ranks
  pages best, and the finance-specific model finds the actual evidence most
  often.
- **In the full pipeline, the advantage disappears.** BM25 keyword search and
  the bge reranker compensate for the weaker embedder, and bge-small ends up
  best or tied on every measure. The reranker makes the system robust to the
  choice of embedding model.
- Voyage lost evidence on four short, casual questions that bge-small handles
  ("capex FY26?", "opex - why up?", "goodwill?", rw_08). One possible
  explanation is that a model trained on financial documents handles very
  short informal queries less well; with four questions this is a hypothesis.

## Decision

**bge-small stays.** The rule was to switch only if answers improve, and to run
answers only if full-pipeline retrieval changes meaningfully. Neither
alternative retrieved better in the full pipeline, so the answer runs (about
$1.20) were skipped: they could not show an improvement that retrieval does not
deliver. bge-small is also about 10 times faster at embedding a question than
the API, has the smallest index, costs nothing and needs no external service.

For deployment, an API embedding model would avoid running an embedding model
on the server, but the reranker still needs PyTorch there, and Voyage retrieved
worse, so it does not solve the hosting problem.

Side observation: without the 0.65 threshold, bge-small's full-pipeline Hit@5
was 0.946, against 0.929 with it in Phase 21. The threshold may be slightly too
strict; one result is not enough to change it.

## Honest scope

- Retrieval only; answers were not compared, by the rule above.
- One run per model, 56 questions.

Run file: `results/20261217_1717_embedding_retrieval.jsonl`; notebook
`17_embeddings.ipynb`.

---

# Phase 24: quality gate, uploads and ratio inputs

## 24a. Report quality gate

`src/finsight/quality.py`: before a report is indexed, `check_report()` measures whether the
pipeline understood it. Each check has one threshold, written in the module docstring.

| Check | fail | warn |
|---|---|---|
| text layer (scanned PDFs have none) | < 50% of pages | < 90% |
| pages / text chunks | > 400 pages / < 20 chunks | |
| Form 10-K cover | | not found |
| page header/footer recognised | | < 60% of pages |
| Items 1, 1A, 7, 8 | | any missing |
| a line repeated at the top/bottom of >= 40% of pages | | found |
| financial tables converted | | none |

"fail" means the report can't be used; "warn" means it can be indexed with reduced quality, and the
reasons are shown. The gate also reads company and fiscal year end from the cover page.

| PDF | Result |
|---|---|
| Microsoft, NVIDIA | pass |
| Generated 10-K in an unknown layout | warn: 0% headers recognised, no Items, 3 leftover lines |
| Generated scanned PDF | fail: no text layer |
| Generated non-10-K document | warn: no Form 10-K cover, no Items |
| **Apple FY2026 (real, unseen)** | **warn**: its footer style is not one the cleaner knows |
| **Coca-Cola FY2025 (real, unseen)** | **pass** (bare page number footer, like NVIDIA) |

## 24d. Upload your own 10-K

`src/finsight/uploads.py` and the app's sidebar: validate (PDF, <= 20 MB) → quality gate on a
temporary copy (deleted at once) → the user confirms company, ticker and fiscal year → chunks are
embedded into an **in-memory index for that session only** → the evaluated pipeline, with the same
models, searches only that report. Limits: 250 pages, 2 uploads per session, 20 per day.

A question about a company that isn't the uploaded one (e.g. "What was NVIDIA's gross margin?" with
Apple uploaded) is refused before retrieval, at no cost.

### Results (hand-judged against the PDFs)

| Report | Question | Before fix | After fix |
|---|---|---|---|
| Apple | What was Apple's revenue? | correct | |
| Apple | Why did revenue increase vs 2025 and 2024? | correct | |
| Apple | What are the risks related to AI? | partial (missed 5 of the pages on AI risk) | |
| Apple | Net income as a percentage of total net sales | correct (27.60%) | |
| Apple | Calculate the net margin | **refused** | correct: 27.60% = 132,175 / 478,834 (p. 35) |
| Apple | What was NVIDIA's gross margin? | refused (correct) | |
| Coca-Cola | What is the company's profit? | correct | |
| Coca-Cola | Why was interest income lower in 2025 than 2024? | correct (p. 51) | |
| Coca-Cola | What are the risks related to cybersecurity? | partial (missed bottler and legal risks) | |
| Coca-Cola | Calculate return on equity | **refused** | correct: 40.84% (see note) |
| Coca-Cola | What is the total expense in 2025? | **refused** | correct: $34,179M, interpretation stated |
| Coca-Cola | What is the revenue of Apple? | refused (correct) | |

`upload_tests.csv` holds the final judgment for each question, with "after ratio fix" in the note
where it changed; the "before" column above records the earlier result.

ROE note: the answer used consolidated net income (13,137, which includes noncontrolling interests)
over shareowners' equity (32,169), giving 40.84%. The textbook version uses net income attributable
to shareowners (13,107): 40.74%. The answer stated its numerator and the caveat itself.

"Net margin" vs "net income as a percentage of total net sales" is a clean test of the cause: the
same calculation failed in the first wording and worked in the report's own words.

## The ratio-input fix

`RATIO_INPUTS` in `query_rewriting.py` maps 10 ratios and totals (net and operating margin, ROE, ROA,
debt-to-equity, current ratio, free cash flow, total expenses, EBITDA, interest coverage) to the line
items they're calculated from. When a question names one, each input is also searched (with the usual
wordings and the statement's name, e.g. "net income consolidated statements of income operations"),
and the best chunk for each input, reranked against that input's own query, is kept in the top 5.
"Total operating expenses" is deliberately not matched, because it is a real line item.
Switch: `RATIO_EXPANSION` in `config.py`.

**Regression check** (notebook `19_ratio_inputs.ipynb`, cached Phase 21 rewrites, so the only
difference is the fix): retrieval for **63 of 64 evaluation questions was identical**. The one
question that names a ratio (mh_02, operating margin) changed one of five chunks and still answers
correctly (46.78%, citations valid), so the Phase 19 results stand.

| Upload question | Ratio-input chunks in the top 5 | Answer |
|---|---|---|
| Apple: net margin | pp. 35, 35 (income statement) | 27.60% |
| Coca-Cola: ROE | pp. 66, 67 (cash flows, shareowners' equity) | 40.84% |
| Coca-Cola: total expense | pp. 49, 63 (MD&A, income statement) | $34,179M |

## Honest scope

- Two unseen reports and 12 questions: evidence that the pipeline carries over to new layouts, not a
  measured accuracy rate. The three fixed questions were also the ones that motivated the fix.
- The ratio list covers common ratios only; others (e.g. quick ratio, asset turnover) still depend on
  the LLM rewriter.
- Apple's footer style was not added to the cleaner: it caused no wrong answers, so the gate's
  warning was left as a documented finding.

Files: `upload_tests.csv`, `results/20261221_2329_ratio_inputs.jsonl`, notebooks
`18_quality_gate.ipynb` and `19_ratio_inputs.ipynb`.

