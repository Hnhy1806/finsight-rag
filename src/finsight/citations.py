"""Check an answer's [p. N] citations against the sources the model was actually given."""
from __future__ import annotations

import re

# "[p. 43]", "[p. 43, 53]", "[pp. 43-44]", "[p.43; p. 53]"
CITATION_RE = re.compile(r"\[\s*pp?\.\s*[^\]]*\]")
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
# "$331.8 billion": lets a rounded billions figure match the millions figure on the page
BILLION_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*billion", re.IGNORECASE)


def cited_pages(text: str) -> list[int]:
    """All page numbers cited in a piece of text, in order of first appearance."""
    pages: list[int] = []
    for citation in CITATION_RE.findall(text):
        for number in re.findall(r"\d+", citation):
            if int(number) not in pages:
                pages.append(int(number))
    return pages


def _numbers(text: str) -> set[float]:
    """Numeric values in text, ignoring formatting ($, commas, %), lone single digits and years."""
    values = set()
    text = FORM_NAME_RE.sub("", text)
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

    page_text: dict[int, str] = {}
    for p in passages:
        page_text[p["page"]] = page_text.get(p["page"], "") + "\n" + p["text"]

    pages = cited_pages(answer)
    invalid = [page for page in pages if page not in page_text]
    unsupported, uncited = [], []

    sentences = []
    for line in answer.splitlines():
        line_pages = cited_pages(line)
        for sentence in split_sentences(line):
            # A sentence with no citation of its own inherits its line's citation:
            # "- Revenue rose $1.8B or 24%. Cloud grew 28%. [p. 38]" cites p. 38 for both.
            sentences.append((sentence, cited_pages(sentence) or line_pages))

    for sentence, sentence_pages in sentences:
        numbers = {n for n in _numbers(CITATION_RE.sub("", sentence)) if abs(n) not in (computed or set())}
        if not sentence_pages:
            if numbers and not sentence.startswith("Interpretation:"):
                uncited.append(sentence)
            continue
        valid_pages = [pg for pg in sentence_pages if pg in page_text]
        if not valid_pages:            # already reported as invalid_pages
            continue
        evidence = _numbers(" ".join(page_text[pg] for pg in valid_pages))
        billions = _billion_figures(sentence)
        for number in sorted(numbers - evidence):
            if number in billions and rounds_from_millions(number, billions[number], evidence):
                continue
            unsupported.append({"sentence": sentence, "number": number, "pages": sentence_pages})

    missing = not pages and NOT_FOUND not in answer
    return {
        "cited_pages": pages,
        "invalid_pages": invalid,
        "unsupported_numbers": unsupported,
        "uncited_sentences": uncited,
        "missing_citations": missing,
        "valid": not invalid and not unsupported and not missing,
    }


def source_list(answer: str, passages: list[dict]) -> list[dict]:
    """The cited sources, in citation order, with a human-readable label and the passage text."""
    sources = []
    for page in cited_pages(answer):
        matching = [p for p in passages if p["page"] == page]
        if not matching:
            continue
        first = matching[0]
        sources.append({
            "label": f"{first['company']} FY{first['fiscal_year']} {first['doc_type']}, "
                     f"p. {page} ({first['item']})",
            "page": page,
            "chunk_ids": [cid for p in matching for cid in p["chunk_ids"]],
            "text": "\n\n".join(p["text"] for p in matching),
        })
    return sources
