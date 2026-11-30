"""Clean page records from document_loader: extract header metadata, normalize whitespace."""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Optional "PART ..." + "Item ..." lines, then the printed page number, at the very start of a page
HEADER_RE = re.compile(
    r"\A\s*(?:(PART [IV, ]+?)\s*\n\s*(Item [^\n]+?)\s*\n)?\s*(\d{1,3})\s*\n"
)
# Exhibit pages start with e.g. "Exhibit 19.1"
EXHIBIT_RE = re.compile(r"\A\s*(Exhibit \d+(?:\.\d+)?)\b")


def parse_header(text: str) -> tuple[str | None, str | None, int | None, str]:
    """Return (part, item, printed_page, text_without_header)."""
    match = HEADER_RE.match(text)
    if not match:
        return None, None, None, text
    part, item, number = match.groups()
    return (
        part.strip() if part else None,
        item.strip() if item else None,
        int(number),
        text[match.end():],
    )


def normalize_whitespace(text: str) -> str:
    """Replace non-breaking spaces, strip each line, collapse runs of blank lines to one."""
    text = text.replace("\xa0", " ")
    lines: list[str] = []
    prev_blank = True
    for line in text.splitlines():
        line = line.strip()
        if not line:
            if not prev_blank:
                lines.append("")
            prev_blank = True
        else:
            lines.append(line)
            prev_blank = False
    return "\n".join(lines).strip()


def clean_pages(records: list[dict]) -> list[dict]:
    """Clean every page record and drop pages that are empty after cleaning.

    Adds `part`, `item` and `printed_page`. Pages without a header get a label:
    "Front matter" before the first Item, "Signatures", or the current exhibit name.
    """
    cleaned: list[dict] = []
    current_exhibit: str | None = None
    seen_first_item = False

    for record in records:
        part, item, printed_page, body = parse_header(record["text"])
        text = normalize_whitespace(body)

        exhibit = EXHIBIT_RE.match(record["text"])
        if exhibit:
            current_exhibit = exhibit.group(1)

        if item:
            seen_first_item = True
        elif current_exhibit:
            item = current_exhibit
        elif not seen_first_item:
            item = "Front matter"
        elif text.startswith("SIGNATURES"):
            item = "Signatures"

        if not text:
            logger.info("Dropping empty page %d", record["page"])
            continue

        cleaned.append({
            **{k: v for k, v in record.items() if k not in ("text", "char_count")},
            "printed_page": printed_page,
            "part": part,
            "item": item,
            "text": text,
            "char_count": len(text),
        })

    logger.info("Cleaned %d pages (%d dropped)", len(cleaned), len(records) - len(cleaned))
    return cleaned