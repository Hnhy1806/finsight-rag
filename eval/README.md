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
