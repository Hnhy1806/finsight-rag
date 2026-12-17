"""Suggest metadata filters from a question's wording, using simple, testable rules.

A filter removes chunks, so a wrong filter can remove the answer. The rules here
are deliberately few and conservative, and the retriever falls back to an
unfiltered search when a filter leaves too little evidence.

Two traps this module avoids on purpose:
- The document's fiscal year is not the data's year: the FY2026 10-K also reports
  FY2025 and FY2024 figures, so "in 2024" must NOT filter to fiscal_year 2024.
- Many answers sit in more than one section (MD&A and the financial statements),
  so there is no rule that narrows financial-figure questions to one item.
"""
from __future__ import annotations

import re

# Section rules: (pattern in the question, item filter, reason shown in results)
SECTION_RULES = [
    (re.compile(r"\brisks?\b|\bthreats?\b|\buncertaint", re.IGNORECASE),
     lambda item: "1A" in str(item),
     "risk question -> Item 1A (Risk Factors)"),
]

# Companies that exist but may not be in the index. A question about one of them
# cannot be answered from these documents, so it is answered "not found" directly.
# Product and brand names of indexed companies (Azure, LinkedIn, XBOX...) are not here.
OTHER_COMPANIES = (
    "Apple", "Alphabet", "Google", "Amazon", "Meta", "Facebook", "NVIDIA", "Nvidia",
    "Oracle", "IBM", "Salesforce", "Tesla", "Netflix", "Intel", "AMD", "Adobe",
    "Samsung", "Sony", "OpenAI", "Anthropic", "Coca-Cola",
)


def analyze(question: str, indexed_companies: set[str]) -> dict:
    """Return suggested filters and the reasons for them.

    {"filters": dict | None, "reasons": [str], "unknown_company": str | None}
    """
    reasons: list[str] = []
    filters: dict = {}

    unknown = None
    indexed = {c.lower() for c in indexed_companies}
    for name in OTHER_COMPANIES:
        if name.lower() in indexed:             # "Nvidia" and "NVIDIA" are the same company
            continue
        if re.search(rf"\b{re.escape(name)}\b", question):
            # A company named only as a counterparty ("investments in OpenAI", "competition
            # from Apple") is fine; "<name>('s) revenue/earnings/..." asks about that company itself.
            if re.search(rf"\b{re.escape(name)}('s|’s)?\s+(revenue|sales|earnings|income|profit|"
                         rf"margin|employees|cash|results|stock|shares|eps|dividends?)", question, re.IGNORECASE):
                unknown = name
                reasons.append(f"asks about {name}, which is not in the index")
                break

    for pattern, item_filter, reason in SECTION_RULES:
        if pattern.search(question):
            filters["item"] = item_filter
            reasons.append(reason)

    return {"filters": filters or None, "reasons": reasons, "unknown_company": unknown}


def make_analyzer(chunks: list[dict]):
    """An analyzer bound to the companies actually present in the index."""
    companies = {c["company"] for c in chunks if c.get("company")}
    return lambda question: analyze(question, companies)
