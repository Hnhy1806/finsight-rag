"""Central project paths and settings. Import from here instead of hardcoding paths."""
import os
from pathlib import Path

from dotenv import load_dotenv

# config.py lives in src/finsight/, so the project root is two folders up
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

load_dotenv(PROJECT_ROOT / ".env")

# The reports in the index (Phase 18). The file name's first part is the ticker used in
# citations ("MSFT FY2026"). period_end matters: fiscal years end on different dates.
DOCUMENTS = [
    {"pdf": "MSFT_FY2026_10K.pdf", "company": "Microsoft", "fiscal_year": 2026,
     "doc_type": "10-K", "period_end": "2026-06-30", "aliases": ["MSFT"]},
    {"pdf": "NVDA_FY2026_10K.pdf", "company": "NVIDIA", "fiscal_year": 2026,
     "doc_type": "10-K", "period_end": "2026-01-25", "aliases": ["NVDA"]},
]
COMBINED_STORE = "FINSIGHT_bge-small"     # vector store with every document above
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")      # Phase 22: Voyage embeddings (optional)

# Retrieval score below which a chunk is treated as off-topic junk.
# Calibrated in Phase 8 on 13 questions: answerable 0.682-0.786, unanswerable 0.511-0.719.
# The ranges overlap, so this does NOT detect unanswerable questions; the prompt does.
RETRIEVAL_MIN_SCORE = 0.65

# Retrieval mode for the project: "vector", "bm25" or "hybrid".
# Hybrid won in Phase 15: Hit@5 0.886 -> 0.943, 20 -> 22 of 25 answers correct.
# The Retriever class itself still defaults to "vector", so older notebooks reproduce.
RETRIEVAL_MODE = "hybrid"

# Reranking (Phase 16): the retriever returns RERANK_CANDIDATES chunks, a cross-encoder
# re-sorts them, and the best top_k go to the LLM. bge won: 32/35 answers correct vs
# 31/35 for hybrid alone, refusals 6/6, about 1 s extra per question on a laptop CPU.
# Set RERANKER_MODEL = None to switch reranking off (faster, loses tab_02).
RERANKER_MODEL: str | None = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 20

# Query rewriting (Phase 17): "llm", "glossary" or "none". Extra search queries in the
# 10-K's wording; the original question is always searched and always used for
# reranking and the answer. LLM won: 39/44 correct vs 38 (glossary) and 36 (none),
# refusals 7/7, about +1.3 s and $0.0001 per question. Use "glossary" for free and instant.
QUERY_REWRITER = "llm"
# Phase 24d: also search the input line items of ratios such as "net margin" or "return on equity"
RATIO_EXPANSION = True

# LLM settings. Switch models here only.
LLM_MODEL = "claude-haiku-5-5"            # or "claude-sonnet-5-5"
LLM_TEMPERATURE: float | None = None
JUDGE_MODEL = "claude-sonnet-5-5"         # Phase 19: grades answers; a different, stronger model
LLM_MAX_TOKENS = 4000

# USD per million tokens (input, output), from the Claude pricing page, Dec 2026.
# Haiku's price is higher for prompts over 100,000 tokens; ours are ~2,000.
LLM_PRICES_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}