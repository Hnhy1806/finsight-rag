"""Check an answer's citations against the sources the model was actually given.

Citations name a source document and a page: [MSFT FY2026, p. 37]. With one document
the short form [p. 37] is also accepted, because it can only mean that document.
"""
from __future__ import annotations

import re
from pathlib import Path

# A source code identifies one report: ticker + fiscal year, e.g. "MSFT FY2026"
SOURCE_CODE = r"[A-Z]{2,6} FY\d{4}"
# "[p. 43]", "[p. 43, 53]", "[pp. 43-44]", "[p.43; p. 53]", "[MSFT FY2026, p. 37]",
# "[MSFT FY2026, p. 37; NVDA FY2026, p. 40]"
CITATION_RE = re.compile(rf"\[\s*(?:{SOURCE_CODE}(?: 10-[KQ])?,?\s*)?pp?\.\s*[^\]]*\]")
REF_PART_RE = re.compile(rf"^\s*(?:({SOURCE_CODE})(?: 10-[KQ])?,?\s*)?(?:pp?\.)?\s*(.*)$", re.DOTALL)
# Numbers as financial text writes them: 41%, $182.9, 182,935, (1,875), 17.95
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
# A sentence ends at . ! ? followed by space, except after the abbreviations
# "p." and "pp." ("inputs from p. 38 for both years" is one sentence).
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(?<!\bp\.)(?<!\bpp\.)\s+|\n+")
# SEC form names contain digits but are not figures: "10-K", "10-Q", "8-K"
FORM_NAME_RE = re.compile(r"\b\d+-[KQ]\b")
# Page references written in prose, outside brackets: "from p. 38", "pages 50 and 51"
PROSE_PAGE_RE = re.compile(r"\b(?:pages?|pp?\.)\s*\d+(?:\s*(?:,|and|-|–)\s*\d+)*", re.IGNORECASE)
# The day in a date is a label, not a figure: "June 30, 2026" -> "June , 2026"
DATE_DAY_RE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|"
                         r"October|November|December)\s+\d{1,2}\b")
# ISO dates ("2026-01-25", as in the source headers) are labels, not figures
ISO_DATE_RE = re.compile(r"\b(19|20)\d\d-\d\d-\d\d\b")
# "$331.8 billion": lets a rounded billions figure match the millions figure on the page
BILLION_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*billion", re.IGNORECASE)


def source_code(record: dict) -> str:
    """The code a citation uses for a record's document: "MSFT FY2026"."""
    document = record.get("document")
    ticker = Path(document).stem.split("_")[0] if document else str(record.get("company", "DOC"))[:4].upper()
    return f"{ticker} FY{record.get('fiscal_year', '')}"


def cited_refs(text: str) -> list[tuple[str | None, int]]:
    """All (source code, page) pairs cited in a text, in order of first appearance.

    The code is None when a citation gives only a page ("[p. 37]"). Inside one
    bracket, a page without a code belongs to the code before it.
    """
    refs: list[tuple[str | None, int]] = []
    for citation in CITATION_RE.findall(text):
        code = None
        for part in citation.strip("[] ").split(";"):
            match = REF_PART_RE.match(part)
            code = match.group(1) or code
            for number in re.findall(r"\d+", match.group(2)):
                if (code, int(number)) not in refs:
                    refs.append((code, int(number)))
    return refs


def cited_pages(text: str) -> list[int]:
    """All page numbers cited in a piece of text, in order of first appearance."""
    pages: list[int] = []
    for _, page in cited_refs(text):
        if page not in pages:
            pages.append(page)
    return pages


def _resolver(passages: list[dict]):
    """A function mapping a cited (code, page) to the full (code, page) of the sources.

    A page-only citation is unambiguous when all sources come from one document;
    with several documents it stays unresolved (code None) and counts as invalid.
    """
    codes = {source_code(p) for p in passages}
    only = next(iter(codes)) if len(codes) == 1 else None

    def resolve(ref: tuple[str | None, int]) -> tuple[str | None, int]:
        code, page = ref
        return (code or only, page)
    return resolve


def ref_label(ref: tuple[str | None, int]) -> str:
    code, page = ref
    return f"{code or '? (no source named)'} p. {page}"


def _numbers(text: str) -> set[float]:
    """Numeric values in text, ignoring formatting ($, commas, %), lone single digits and years."""
    values = set()
    text = FORM_NAME_RE.sub("", text)
    text = ISO_DATE_RE.sub("", text)
    text = PROSE_PAGE_RE.sub("", text)
    text = DATE_DAY_RE.sub(r"\1", text)
    for token in NUMBER_RE.findall(text):
        token = token.rstrip(",")      # "2026," at a clause break: the comma is punctuation
        cleaned = token.replace(",", "")
        if len(cleaned) == 1:          # list markers, "Item 7", etc.
            continue
        if token.isdigit() and len(token) == 4 and 2000 <= int(token) <= 2099:
            continue                   # years ("fiscal year 2026", "FY2026") are labels, not figures
        values.add(float(cleaned))
    return values


def numbers_in(text: str) -> set[float]:
    """Public wrapper: the numeric values in a text, as the checks compare them."""
    return _numbers(text)


def rounds_from_millions(value: float, decimals: int, evidence: set[float]) -> bool:
    """True if `value` (in billions) is a figure in millions from the page, rounded.

    "$331.8 billion" matches 331,839 (millions) because 331,839 / 1,000 rounds to 331.8.
    """
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    return any(abs(e / 1000 - value) <= tolerance for e in evidence)


def _billion_figures(text: str) -> dict[float, int]:
    """Numbers written before "billion", with their number of decimal places."""
    figures = {}
    for token in BILLION_RE.findall(text):
        cleaned = token.replace(",", "")
        figures[float(cleaned)] = len(cleaned.split(".")[1]) if "." in cleaned else 0
    return figures


def split_sentences(answer: str) -> list[str]:
    """Split an answer into sentences/lines, dropping markdown bullets and bold marks.

    Citations are swapped for placeholders first, because the ". " inside "[p. 43]"
    would otherwise look like the end of a sentence.
    """
    citations = CITATION_RE.findall(answer)
    text = answer.replace("**", "")
    for i, citation in enumerate(citations):
        text = text.replace(citation, f"\x00{i}\x00", 1)
    sentences: list[str] = []
    for part in SENTENCE_SPLIT_RE.split(text):
        for i, citation in enumerate(citations):
            part = part.replace(f"\x00{i}\x00", citation)
        part = part.strip(" -•*\t")
        if not part:
            continue
        # A citation placed after the full stop ("... 30%. [p. 39]") belongs to the
        # sentence before it, not to a sentence of its own.
        if sentences and not CITATION_RE.sub("", part).strip(" .;,"):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def check_citations(answer: str, passages: list[dict], computed: set[float] | None = None) -> dict:
    """Validate citations in `answer` against the retrieved `passages`.

    - invalid_pages: cited pages that were not among the sources (made up)
    - unsupported_numbers: numbers in a cited sentence that appear on none of its cited pages
    - uncited_sentences: sentences with numbers and no citation, neither their own nor their line's
    - missing_citations: an answer (not "not found") that cites nothing at all

    `computed` holds results from the calculator tool. They are not on any page,
    so they count as supported wherever they appear.
    """
    from finsight.rag_pipeline import NOT_FOUND  # local import avoids a circular import

    page_text: dict[tuple, str] = {}
    for p in passages:
        key = (source_code(p), p["page"])
        page_text[key] = page_text.get(key, "") + "\n" + p["text"]
    resolve = _resolver(passages)

    refs = [resolve(ref) for ref in cited_refs(answer)]
    invalid = [ref for ref in refs if ref not in page_text]
    unsupported, uncited = [], []

    sentences = []
    for line in answer.splitlines():
        line_refs = cited_refs(line)
        for sentence in split_sentences(line):
            # A sentence with no citation of its own inherits its line's citation:
            # "- Revenue rose $1.8B or 24%. Cloud grew 28%. [p. 38]" cites p. 38 for both.
            own = cited_refs(sentence) or line_refs
            sentences.append((sentence, [resolve(ref) for ref in own]))

    for sentence, sentence_refs in sentences:
        numbers = {n for n in _numbers(CITATION_RE.sub("", sentence)) if abs(n) not in (computed or set())}
        if not sentence_refs:
            if numbers and not sentence.startswith("Interpretation:"):
                uncited.append(sentence)
            continue
        valid_refs = [ref for ref in sentence_refs if ref in page_text]
        if not valid_refs:             # already reported as invalid
            continue
        # A number must be on a cited page OF THE CITED DOCUMENT: a figure attributed
        # to the wrong company fails here even if the other report has that page.
        evidence = _numbers(" ".join(page_text[ref] for ref in valid_refs))
        billions = _billion_figures(sentence)
        for number in sorted(numbers - evidence):
            if number in billions and rounds_from_millions(number, billions[number], evidence):
                continue
            unsupported.append({"sentence": sentence, "number": number,
                                "pages": [page for _, page in sentence_refs],
                                "sources": [ref_label(ref) for ref in sentence_refs]})

    missing = not refs and NOT_FOUND not in answer
    return {
        "cited_pages": [page for _, page in dict.fromkeys(refs)],
        "cited_sources": [ref_label(ref) for ref in dict.fromkeys(refs)],
        "invalid_pages": [page for _, page in invalid],
        "invalid_sources": [ref_label(ref) for ref in invalid],
        "unsupported_numbers": unsupported,
        "uncited_sentences": uncited,
        "missing_citations": missing,
        "valid": not invalid and not unsupported and not missing,
    }


def source_list(answer: str, passages: list[dict]) -> list[dict]:
    """The cited sources, in citation order, with a human-readable label and the passage text."""
    resolve = _resolver(passages)
    sources = []
    for code, page in dict.fromkeys(resolve(ref) for ref in cited_refs(answer)):
        matching = [p for p in passages if p["page"] == page and source_code(p) == code]
        if not matching:
            continue
        first = matching[0]
        sources.append({
            "label": f"{first['company']} FY{first['fiscal_year']} {first['doc_type']}, "
                     f"p. {page} ({first['item']})",
            "source": code,
            "page": page,
            "chunk_ids": [cid for p in matching for cid in p["chunk_ids"]],
            "text": "\n\n".join(p["text"] for p in matching),
        })
    return sources
