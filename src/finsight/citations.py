"""Check an answer's [p. N] citations against the sources the model was actually given."""
from __future__ import annotations

import re

# "[p. 43]", "[p. 43, 53]", "[pp. 43-44]", "[p.43; p. 53]"
CITATION_RE = re.compile(r"\[\s*pp?\.\s*[^\]]*\]")
# Numbers as financial text writes them: 41%, $182.9, 182,935, (1,875), 17.95
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def cited_pages(text: str) -> list[int]:
    """All page numbers cited in a piece of text, in order of first appearance."""
    pages: list[int] = []
    for citation in CITATION_RE.findall(text):
        for number in re.findall(r"\d+", citation):
            if int(number) not in pages:
                pages.append(int(number))
    return pages


def _numbers(text: str) -> set[float]:
    """Numeric values in text, ignoring formatting ($, commas, %) and lone single digits."""
    values = set()
    for token in NUMBER_RE.findall(text):
        cleaned = token.replace(",", "")
        if len(cleaned) == 1:          # list markers, "Item 7", etc.
            continue
        values.add(float(cleaned))
    return values


def split_sentences(answer: str) -> list[str]:
    """Split an answer into sentences/lines, dropping markdown bullets and bold marks.

    Citations are swapped for placeholders first, because the ". " inside "[p. 43]"
    would otherwise look like the end of a sentence.
    """
    citations = CITATION_RE.findall(answer)
    text = answer.replace("**", "")
    for i, citation in enumerate(citations):
        text = text.replace(citation, f"\x00{i}\x00", 1)
    sentences = []
    for part in SENTENCE_SPLIT_RE.split(text):
        for i, citation in enumerate(citations):
            part = part.replace(f"\x00{i}\x00", citation)
        part = part.strip(" -•*\t")
        if part:
            sentences.append(part)
    return sentences


def check_citations(answer: str, passages: list[dict]) -> dict:
    """Validate citations in `answer` against the retrieved `passages`.

    - invalid_pages: cited pages that were not among the sources (made up)
    - unsupported_numbers: numbers in a cited sentence that appear on none of its cited pages
    - uncited_sentences: sentences that contain numbers but no citation
    """
    page_text: dict[int, str] = {}
    for p in passages:
        page_text[p["page"]] = page_text.get(p["page"], "") + "\n" + p["text"]

    pages = cited_pages(answer)
    invalid = [page for page in pages if page not in page_text]
    unsupported, uncited = [], []

    for sentence in split_sentences(answer):
        sentence_pages = cited_pages(sentence)
        numbers = _numbers(CITATION_RE.sub("", sentence))
        if not sentence_pages:
            if numbers and not sentence.startswith("Interpretation:"):
                uncited.append(sentence)
            continue
        evidence = _numbers(" ".join(page_text.get(pg, "") for pg in sentence_pages))
        for number in sorted(numbers - evidence):
            unsupported.append({"sentence": sentence, "number": number, "pages": sentence_pages})

    return {
        "cited_pages": pages,
        "invalid_pages": invalid,
        "unsupported_numbers": unsupported,
        "uncited_sentences": uncited,
        "valid": not invalid and not unsupported,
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