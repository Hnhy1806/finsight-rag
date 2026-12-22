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

from finsight.config import DOCUMENTS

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


# Words that ask about several companies at once, even without naming them
COMPARISON_RE = re.compile(
    r"\b(both|each company|which company|which of the|compare[sd]?|comparison|versus|vs\.?|"
    r"the two companies|between the companies|differ(ence)?s? between)\b", re.IGNORECASE)


def named_companies(question: str, indexed_companies: set[str],
                    aliases: dict[str, list[str]] | None = None) -> list[str]:
    """Indexed companies the question names (by name or alias, any capitalisation)."""
    found = []
    for company in sorted(indexed_companies):
        names = [company, *(aliases or {}).get(company, [])]
        if any(re.search(rf"\b{re.escape(n)}\b", question, re.IGNORECASE) for n in names):
            found.append(company)
    return found


def analyze(question: str, indexed_companies: set[str],
            aliases: dict[str, list[str]] | None = None, other_companies: tuple[str, ...] = ()) -> dict:
    """Return suggested filters, the companies asked about, and the reasons.

    {"filters": dict | None, "reasons": [str], "unknown_company": str | None,
     "companies": [str], "comparison": bool}

    With several reports indexed (Phase 18):
    - one company named          -> filter to that company
    - two named, or "which company" / "both" / "compare" -> comparison: retrieve per company
    - none named                 -> no company filter; the answer labels each fact
    """
    reasons: list[str] = []
    filters: dict = {}

    unknown = None
    indexed = {c.lower() for c in indexed_companies}
    for name in OTHER_COMPANIES + tuple(other_companies):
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

    companies: list[str] = []
    comparison = False
    if len(indexed_companies) > 1 and not unknown:
        companies = named_companies(question, indexed_companies, aliases)
        if len(companies) >= 2 or (COMPARISON_RE.search(question) and len(companies) != 1):
            companies = companies if len(companies) >= 2 else sorted(indexed_companies)
            comparison = True
            reasons.append(f"comparison -> retrieve separately for {', '.join(companies)}")
        elif len(companies) == 1:
            filters["company"] = companies[0]
            reasons.append(f"names {companies[0]} -> {companies[0]}'s report only")

    return {"filters": filters or None, "reasons": reasons, "unknown_company": unknown,
            "companies": companies, "comparison": comparison}


def make_analyzer(chunks: list[dict], documents: list[dict] = DOCUMENTS, other_companies: tuple[str, ...] = ()):
    """An analyzer bound to the companies actually present in the index (and their aliases).

    other_companies: extra names to treat as "not in the index" (Phase 24d: an uploaded report's
    pipeline passes Microsoft and NVIDIA, which the built-in list omits because they're usually indexed).
    """
    companies = {c["company"] for c in chunks if c.get("company")}
    aliases = {d["company"]: d.get("aliases", []) for d in documents}
    return lambda question: analyze(question, companies, aliases, other_companies)
