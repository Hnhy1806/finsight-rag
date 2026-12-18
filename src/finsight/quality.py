"""Phase 24a: check whether a 10-K PDF can be indexed reliably, before anyone asks questions about it.

The pipeline's cleaning step was built and tested on two layouts (Microsoft's page header,
NVIDIA's footer page number with headings). A report in another layout may still extract,
but with page headers left in the text or no Items detected, which weakens retrieval and
citations without any visible error. This module measures those symptoms and returns
pass / warn / fail with plain-language reasons.

    report = check_report("data/raw/AAPL_FY2026_10K.pdf")
    print(report.status, report.summary())

"fail" means the report can't be used (scanned, too long, too little text); "warn" means it can be
indexed, but with reduced quality, so the reasons should be shown to whoever decides.
The checks are deliberately simple and transparent, each with one threshold:

| Check        | What it measures                                        | fail          | warn          |
|--------------|---------------------------------------------------------|---------------|---------------|
| pages        | page count                                              | > max_pages   |               |
| text_layer   | share of pages with real text (scanned PDFs have none)  | < 50%         | < 90%         |
| form_10k     | "FORM 10-K" on the first pages                          |               | not found     |
| layout       | share of pages whose page header/footer was recognised  |               | < 60%         |
| items        | key Items found: 1 (Business), 1A, 7 (MD&A), 8          |               | any missing   |
| leftover     | a line repeated at the top/bottom of >= 40% of pages    |               | found         |
| tables       | financial tables converted to labelled rows             |               | none          |
| chunks       | number of text chunks                                   | < 20          |               |
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from finsight.chunking import chunk_pages
from finsight.document_loader import load_pdf
from finsight.text_cleaning import clean_pages

MAX_PAGES = 400
KEY_ITEMS = {"1": "Item 1 (Business)", "1A": "Item 1A (Risk Factors)",
             "7": "Item 7 (MD&A)", "8": "Item 8 (Financial Statements)"}
MIN_TEXT_CHARS = 200          # a page with less text than this is treated as having no text layer
LEFTOVER_SHARE = 0.40         # a line at the page edge on this share of pages is an unremoved header/footer

FISCAL_YEAR_END_RE = re.compile(r"fiscal\s+year\s+ended\s+([A-Z][a-z]+\.?\s+\d{1,2},\s*\d{4})", re.IGNORECASE)
REGISTRANT_RE = re.compile(r"([^\n]*\S)[ \t\xa0]*\n[\s\xa0]*\(Exact name of registrant", re.IGNORECASE)
FILE_NUMBER_RE = re.compile(r"Commission File Number[^\n]*\n", re.IGNORECASE)
ITEM_NUMBER_RE = re.compile(r"\b(\d{1,2}[A-C]?)\b")
COMPANY_SUFFIX_RE = re.compile(r",?\s+(Corporation|Corp\.?|Incorporated|Inc\.?|Company|Co\.|Ltd\.?|plc|N\.V\.|S\.A\.)$",
                               re.IGNORECASE)
YEAR_RE = re.compile(r"(\d{4})$")
TITLE_CASE_WORDS = {"THE", "AND", "OF", "GROUP"}
STATUS_ORDER = {"pass": 0, "warn": 1, "fail": 2}


@dataclass
class Check:
    name: str
    status: str          # "pass", "warn" or "fail"
    detail: str


@dataclass
class QualityReport:
    pdf: str
    status: str
    checks: list[Check]
    metadata: dict                       # detected company, fiscal year end, fiscal year
    stats: dict
    pages: list[dict] = field(default_factory=list, repr=False)       # cleaned pages, reused for indexing
    text_chunks: list[dict] = field(default_factory=list, repr=False)
    table_chunks: list[dict] = field(default_factory=list, repr=False)

    def problems(self) -> list[Check]:
        return [c for c in self.checks if c.status != "pass"]

    def summary(self) -> str:
        lines = [f"{self.pdf}: {self.status.upper()}"]
        lines += [f"  [{c.status}] {c.name}: {c.detail}" for c in self.checks]
        return "\n".join(lines)


# --- metadata ----------------------------------------------------------------------

def short_company_name(name: str) -> str:
    """'MICROSOFT CORPORATION' -> 'Microsoft'; 'NVIDIA CORPORATION' -> 'NVIDIA'."""
    name = COMPANY_SUFFIX_RE.sub("", " ".join(name.split())).strip(" ,")
    words = []
    for word in name.split():
        if not word.isupper():
            words.append(word)                       # mixed case on the cover ("Apple"): keep it
        elif len(word) <= 6 and word not in TITLE_CASE_WORDS:
            words.append(word)                       # short all-caps word: probably an acronym (NVIDIA, IBM)
        else:
            words.append("-".join(part.capitalize() for part in word.split("-")))
    return " ".join(words)


def detect_metadata(first_pages_text: str) -> dict:
    """Company name and fiscal year end from a 10-K cover page. Values are None when not found."""
    text = first_pages_text.replace("\xa0", " ")
    company = None
    match = REGISTRANT_RE.search(text)
    if match:
        company = match.group(1).strip()
    else:
        # Fallback: the first non-empty line after "Commission File Number ..." (Microsoft's cover)
        after = FILE_NUMBER_RE.search(text)
        if after:
            for line in text[after.end():].split("\n"):
                if line.strip():
                    company = line.strip()
                    break
    end = FISCAL_YEAR_END_RE.search(text)
    fiscal_year_end = " ".join(end.group(1).split()) if end else None
    year = YEAR_RE.search(fiscal_year_end) if fiscal_year_end else None
    return {
        "company_full": company,
        "company": short_company_name(company) if company else None,
        "fiscal_year_end": fiscal_year_end,
        "fiscal_year": int(year.group(1)) if year else None,
    }


# --- checks -------------------------------------------------------------------------

def _items_found(pages: list[dict]) -> set[str]:
    """Item numbers found, e.g. {'1', '1A', '7'}. Labels like 'Item 9B, 9C, 10' count each number."""
    labels = {p.get("item") or "" for p in pages}
    labels |= {start[1] for p in pages for start in p.get("item_starts", []) if start[1]}
    found = set()
    for label in labels:
        if label.startswith("Item"):
            found |= {n.upper() for n in ITEM_NUMBER_RE.findall(label)}
    return found


def _leftover_lines(pages: list[dict]) -> list[tuple[str, float]]:
    """Lines at the top or bottom of many pages after cleaning: likely headers/footers not removed."""
    if not pages:
        return []
    counts: Counter = Counter()
    for page in pages:
        lines = [line.strip() for line in page["text"].split("\n") if line.strip()]
        edge = {re.sub(r"\d+", "#", line) for line in lines[:2] + lines[-2:]}
        counts.update(line for line in edge if len(line) > 3 and re.search(r"[A-Za-z]{3}", line))
    return [(line, n / len(pages)) for line, n in counts.most_common() if n / len(pages) >= LEFTOVER_SHARE]


def run_checks(records: list[dict], pages: list[dict], text_chunks: list[dict], n_table_chunks: int | None,
               max_pages: int = MAX_PAGES) -> list[Check]:
    """All checks on already-processed data (kept separate from the PDF so it can be tested directly)."""
    checks = []
    n = len(records)
    checks.append(Check("pages", "fail" if n > max_pages else "pass",
                        f"{n} pages" + (f" (limit {max_pages})" if n > max_pages else "")))

    with_text = sum(1 for r in records if r["char_count"] >= MIN_TEXT_CHARS)
    share = with_text / n if n else 0.0
    status = "fail" if share < 0.5 else "warn" if share < 0.9 else "pass"
    detail = f"{share:.0%} of pages have a text layer"
    if status == "fail":
        detail += ": this looks like a scanned PDF; text can't be extracted without OCR"
    checks.append(Check("text_layer", status, detail))

    cover = " ".join(r["text"] for r in records[:3]).upper()
    checks.append(Check("form_10k", "pass" if "FORM 10-K" in cover else "warn",
                        "Form 10-K cover page found" if "FORM 10-K" in cover
                        else "no 'FORM 10-K' on the first pages: this may not be a 10-K"))

    recognised = sum(1 for p in pages if p.get("printed_page") is not None)
    share = recognised / len(pages) if pages else 0.0
    checks.append(Check("layout", "warn" if share < 0.6 else "pass",
                        f"page header/footer recognised on {share:.0%} of pages"
                        + ("; unrecognised headers may stay in the text" if share < 0.6 else "")))

    found = _items_found(pages)
    missing = [label for number, label in KEY_ITEMS.items() if number not in found]
    if not found:
        checks.append(Check("items", "warn", "no Items detected: answers still cite pages, but questions can't "
                                             "be routed to sections (e.g. Risk Factors) and section labels are missing"))
    else:
        checks.append(Check("items", "warn" if missing else "pass",
                            f"{len(found)} Items found" + (f"; missing {', '.join(missing)}" if missing else "")))

    leftovers = _leftover_lines(pages)
    checks.append(Check("leftover", "warn" if leftovers else "pass",
                        "no repeated header/footer lines left" if not leftovers else
                        "repeated lines left in the text: " + "; ".join(f"'{line[:40]}' on {s:.0%} of pages"
                                                                         for line, s in leftovers[:3])))

    if n_table_chunks is not None:
        checks.append(Check("tables", "warn" if n_table_chunks == 0 else "pass",
                            f"{n_table_chunks} table chunks" + ("; financial tables stay as plain text, "
                                                                "so table questions are less reliable"
                                                                if n_table_chunks == 0 else "")))

    checks.append(Check("chunks", "fail" if len(text_chunks) < 20 else "pass", f"{len(text_chunks)} text chunks"))
    return checks


def overall_status(checks: list[Check]) -> str:
    return max((c.status for c in checks), key=STATUS_ORDER.__getitem__, default="pass")


def check_report(pdf_path: str | Path, company: str | None = None, fiscal_year: int | None = None,
                 max_pages: int = MAX_PAGES, include_tables: bool = True) -> QualityReport:
    """Load, clean and chunk a PDF, then check the result. The processed pages and chunks are kept
    on the report so indexing can reuse them instead of processing the PDF twice."""
    pdf_path = Path(pdf_path)
    records = load_pdf(pdf_path, company or "Unknown", fiscal_year or 0)
    metadata = detect_metadata(" ".join(r["text"] for r in records[:3]))
    company = company or metadata["company"] or "Unknown"
    fiscal_year = fiscal_year or metadata["fiscal_year"] or 0
    for record in records:
        record["company"], record["fiscal_year"] = company, fiscal_year

    if len(records) > max_pages:                       # don't spend time processing an oversized file
        checks = [Check("pages", "fail", f"{len(records)} pages (limit {max_pages})")]
        return QualityReport(pdf_path.name, "fail", checks, metadata, {"pages": len(records)})

    pages = clean_pages(records)
    text_chunks = chunk_pages(pages)
    table_chunks: list[dict] = []
    if include_tables:
        from finsight.tables import build_table_chunks
        table_chunks = build_table_chunks(pdf_path, pages)
    n_tables = len(table_chunks) if include_tables else None
    checks = run_checks(records, pages, text_chunks, n_tables, max_pages)
    stats = {"pages": len(records), "pages_after_cleaning": len(pages), "text_chunks": len(text_chunks),
             "table_chunks": n_tables, "items_found": sorted(_items_found(pages))}
    return QualityReport(pdf_path.name, overall_status(checks), checks, metadata, stats, pages, text_chunks,
                         table_chunks)
