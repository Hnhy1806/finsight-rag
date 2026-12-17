"""Clean page records from document_loader: extract header metadata, normalize whitespace."""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Optional "PART ..." + "Item ..." lines, then the printed page number, at the very start of a page
HEADER_RE = re.compile(
    r"\A\s*(?:(PART [IV, ]+?)\s*\n\s*(Item [^\n]+?)\s*\n)?\s*(\d{1,3})\s*\n"
)
# Exhibit pages start with e.g. "Exhibit 19.1" (or "EXHIBIT 32.2")
EXHIBIT_RE = re.compile(r"\A\s*(Exhibit \d+(?:\.\d+)?)\b", re.IGNORECASE)

# Layout 2 (e.g. NVIDIA): a "Table of Contents" link at the top of every page and the
# printed page number at the bottom, with no Part/Item in the page header. The current
# Part and Item are then tracked from the section headings in the text itself.
TOC_LINK_RE = re.compile(r"\A\s*Table of Contents\s*\n")
FOOTER_NUMBER_RE = re.compile(r"\n\s*(\d{1,3})\s*\Z")
HEADING_RE = re.compile(r"^(?:(Part [IV]+)\s*$|Item (\d+[A-C]?)\.\s+[A-Z\[])", re.MULTILINE | re.IGNORECASE)
PART_LINE_RE = re.compile(r"^Part [IV]+\s*$", re.MULTILINE | re.IGNORECASE)
TOC_MIN_HEADINGS = 6     # a page with this many "Item" lines is the table of contents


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


def parse_footer(text: str) -> tuple[int | None, str]:
    """Layout 2: return (printed_page, text without the top link and bottom page number)."""
    body = TOC_LINK_RE.sub("", text, count=1)
    match = FOOTER_NUMBER_RE.search(body)
    if not match:
        return None, body
    return int(match.group(1)), body[:match.start()]


def find_headings(text: str) -> list[tuple[int, str | None, str | None]]:
    """(offset, part, item) for each Part/Item heading in the text, in order.

    Item headings must look like "Item 1A. Risk Factors" (a capitalised title after the
    full stop), so references such as "Item 15 of this report" are not headings.
    The table of contents lists every heading, so a page with many is ignored.
    """
    found = []
    for match in HEADING_RE.finditer(text):
        part, number = match.groups()
        found.append((match.start(), part.upper() if part else None, f"Item {number.upper()}" if number else None))
    items = sum(1 for _, _, item in found if item)
    return [] if items >= TOC_MIN_HEADINGS else found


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
    current_part: str | None = None      # layout 2 only: carried from page to page
    current_item: str | None = None

    for record in records:
        part, item, printed_page, body = parse_header(record["text"])
        headings: list[tuple[int, str | None, str | None]] = []
        layout2 = part is None and item is None and printed_page is None
        if layout2:
            printed_page, body = parse_footer(record["text"])
        text = normalize_whitespace(body)

        exhibit = EXHIBIT_RE.match(text if layout2 else record["text"])
        if exhibit:
            current_exhibit = "Exhibit " + exhibit.group(1).split()[1]

        if layout2 and not current_exhibit:
            # Part/Item in effect at the top of this page, then the headings inside it
            part, item = current_part, current_item
            headings = find_headings(text)
            for offset, heading_part, heading_item in headings:
                if heading_part:
                    current_part = heading_part
                if heading_item:
                    current_item = heading_item
                    if not PART_LINE_RE.sub("", text[:offset]).strip():
                        part, item = current_part, current_item   # the page starts with it

        if item:
            seen_first_item = True
        elif current_exhibit:
            item = current_exhibit
        elif not seen_first_item:
            item = "Front matter"
        elif text.startswith("SIGNATURES"):
            item = "Signatures"

        if current_item:
            seen_first_item = True       # layout 2: the first Item started on this page
        if layout2 and text.upper().startswith("SIGNATURES"):
            item = current_item = "Signatures"

        if not text:
            logger.info("Dropping empty page %d", record["page"])
            continue

        page = {
            **{k: v for k, v in record.items() if k not in ("text", "char_count")},
            "printed_page": printed_page,
            "part": part,
            "item": item,
            "text": text,
            "char_count": len(text),
        }
        if headings:
            # Where a new Item starts inside the page, so chunks after it get the right label
            page["item_starts"] = [[offset, heading_item] for offset, _, heading_item in headings if heading_item]
        cleaned.append(page)

    logger.info("Cleaned %d pages (%d dropped)", len(cleaned), len(records) - len(cleaned))
    return cleaned