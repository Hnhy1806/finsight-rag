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
