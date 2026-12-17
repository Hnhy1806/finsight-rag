"""Turn financial tables into self-contained row lines, so no number loses its year.

PDF text extraction flattens a table into a column of numbers, and chunking can
then separate those numbers from the year headers. Here each table row becomes
one line that carries its own labels:

    Earnings per share: Diluted | 2026: 17.95 | 2025: 13.64 | 2024: 11.80

Scope: only tables whose column headers are years (the financial statements and
most notes). Tables with text headers (dividend schedules, debt maturities, the
exhibit list) are left as normal text, because their multi-row headers could not
be read reliably, and a wrongly labelled number is worse than an unlabelled one.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

YEAR_RE = re.compile(r"^(19|20)\d\d$")
# Column headers that are period-end dates, e.g. "Jan 25, 2026" (NVIDIA's layout)
DATE_HEADER_RE = re.compile(r"^[A-Z][a-z]{2,8}\.? \d{1,2}, (19|20)\d\d$")


UNITS_RE = re.compile(r"^\((In|\$ in) [^)]*(millions|thousands|billions)", re.IGNORECASE)


def _is_period_header(text: str) -> bool:
    return bool(YEAR_RE.match(text) or DATE_HEADER_RE.match(text))
VALUE_RE = re.compile(r"^\(?-?\d[\d,]*(\.\d+)?\)?%?$|^—$|^-$")
TOTAL_PREFIXES = ("total", "net cash", "net change", "gross margin")

Cell = tuple[str, tuple]   # (text, bbox)


def _center_x(bbox: tuple) -> float:
    return (bbox[0] + bbox[2]) / 2


def _strip_dollar(text: str) -> str:
    return re.sub(r"^\$\s*", "", text)


def parse_table(rows: list[list[Cell]]) -> dict:
    """Turn a table's cells into labelled row lines. Pure function: no PDF needed.

    Returns {"units", "headers", "rows", "skipped_rows"}. "rows" is empty when no
    year header row was found, which means the table is out of scope.
    """
    headers: list[Cell] = []
    units, section, lines, skipped = "", "", [], 0
    for cells in rows:
        filled: list[Cell] = []
        for t, bb in cells:
            if t == "%" and filled:          # "67" and "%" in separate cells (NVIDIA's layout)
                filled[-1] = (filled[-1][0] + "%", filled[-1][1])
            elif t and t != "$":
                filled.append((t, bb))
        if not filled:
            continue
        texts = [t for t, _ in filled]
        if not headers and (sum(_is_period_header(t) for t in texts) >= 2 or "Percentage Change" in texts):
            headers = [(t, bb) for t, bb in filled if _is_period_header(t) or "Change" in t]
            section = ""                     # a label above the header row ("Year Ended") is not a section
            if UNITS_RE.match(texts[0]):
                units = texts[0]
            continue
        if UNITS_RE.match(texts[0]) and len(filled) == 1:
            units = texts[0]
            continue

        label, rest = filled[0][0], filled[1:]
        values = [(t, bb) for t, bb in rest if VALUE_RE.match(_strip_dollar(t))]
        if not values:                       # a label with no numbers starts a section
            section = label.rstrip(":")
            continue
        if not headers or len(values) != len(rest):
            skipped += 1                     # merged or unreadable cells
            continue

        pairs, used = [], set()
        for text, bb in values:
            head = min(headers, key=lambda h: abs(_center_x(h[1]) - _center_x(bb)))[0]
            pairs.append(f"{head}: {_strip_dollar(text)}")
            used.add(head)
        if len(used) != len(pairs):          # two values under one header: misaligned
            skipped += 1
            continue

        is_total = label.lower().startswith(TOTAL_PREFIXES)
        name = f"{section}: {label}" if section and not is_total else label
        lines.append(f"{name} | " + " | ".join(pairs))
        if is_total:
            section = ""

    return {"units": units, "headers": [h for h, _ in headers],
            "rows": lines if headers else [], "skipped_rows": skipped}


def table_title(page: pymupdf.Page, bbox: tuple) -> str:
    """The heading just above a table: an upper-case title, or else an intro line ending in ':'."""
    above = page.get_text("text", clip=pymupdf.Rect(0, max(0, bbox[1] - 70), page.rect.width, bbox[1]))
    lines = [l.strip() for l in above.splitlines() if l.strip()]
    lines = [l for l in lines if not l.isdigit() and not re.match(r"^(PART|Item)\b", l)]
    caps = [l for l in lines if l.isupper() and len(l) > 3]
    if caps:
        return caps[-1]
    intro = [l for l in lines if l.endswith(":")]
    if intro:
        return intro[-1]
    # Mixed-case titles (NVIDIA: "Revenue by Reportable Segments"): the last line above
    # the table that is not a column header, a units note or a fragment
    plain = [l for l in lines if not _is_period_header(l) and not UNITS_RE.match(l)
             and l not in ("Year Ended", "$", "%", "Change", "$ Change", "% Change", "Table of Contents")
             and len(l) > 3 and l[0].isupper()]
    return plain[-1] if plain else ""


def headers_above(page: pymupdf.Page, bbox: tuple, max_gap: float = 45) -> list[Cell]:
    """Period headers printed just above a table whose ruled area leaves them out.

    The table finder sometimes draws the table below its header row (NVIDIA's
    statements). The text lines just above it are searched for period headers
    ("Jan 25, 2026", "2025"); each becomes a header cell at its own position.
    """
    clip = pymupdf.Rect(bbox[0], max(0, bbox[1] - max_gap), bbox[2], bbox[1] + 1)
    cells: list[Cell] = []
    for block in page.get_text("dict", clip=clip)["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(span["text"] for span in line["spans"]).replace("\xa0", " ").strip()
            text = re.sub(r"\s+", " ", text)
            if _is_period_header(text) or text in ("$ Change", "% Change"):
                cells.append((text, tuple(line["bbox"])))
    return cells if sum(_is_period_header(t) for t, _ in cells) >= 2 else []


def extract_page_tables(page: pymupdf.Page) -> list[dict]:
    """Find the year-column tables on one page.

    The table finder gives the cell boundaries; each cell's text is then read again
    with normal extraction, because the finder's own text drops spaces and moves
    decimal points ("17.95" came out as "1795 .").
    """
    tables = []
    for table in page.find_tables(strategy="lines").tables:
        rows = [[(page.get_text("text", clip=pymupdf.Rect(bb)).replace("\n", " ").strip() if bb else "", bb)
                 for bb in row.cells] for row in table.rows]
        if not any(_is_period_header(t) for row in rows for t, _ in row):
            header_row = headers_above(page, table.bbox)
            if header_row:
                rows = [header_row, *rows]
        parsed = parse_table(rows)
        if parsed["rows"]:
            tables.append({**parsed, "title": table_title(page, table.bbox)})
    return tables


def chunk_table(header: str, rows: list[str], max_chars: int = 1000) -> list[str]:
    """Split a table's row lines into chunks that each start with the table header."""
    chunks, current = [], []
    for row in rows:
        candidate = "\n".join([header, *current, row])
        if current and len(candidate) > max_chars:
            chunks.append("\n".join([header, *current]))
            current = []
        current.append(row)
    if current:
        chunks.append("\n".join([header, *current]))
    return chunks


def build_table_chunks(pdf_path: str | Path, pages: list[dict], max_chars: int = 1000) -> list[dict]:
    """Table chunks for a document, with the same metadata as its cleaned pages.

    `pages` are the cleaned page records; they provide company, year, item, etc.
    """
    page_meta = {p["page"]: p for p in pages}
    doc_id = Path(pages[0]["document"]).stem
    chunks: list[dict] = []
    skipped_total = 0
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            number = page.number + 1
            if number not in page_meta:
                continue
            meta = {k: v for k, v in page_meta[number].items() if k not in ("text", "char_count")}
            for t_index, table in enumerate(extract_page_tables(page)):
                skipped_total += table["skipped_rows"]
                header = (f"TABLE: {table['title']} {table['units']} | "
                          f"{meta['company']} FY{meta['fiscal_year']} {meta['doc_type']}, p. {number}")
                for c_index, text in enumerate(chunk_table(header, table["rows"], max_chars)):
                    chunks.append({
                        "chunk_id": f"{doc_id}_p{number:03d}_t{t_index}_c{c_index:02d}",
                        **meta,
                        "chunk_type": "table",
                        "table_title": table["title"],
                        "chunk_index": c_index,
                        "text": text,
                        "char_count": len(text),
                    })
    logger.info("Built %d table chunks (%d rows skipped)", len(chunks), skipped_total)
    return chunks
