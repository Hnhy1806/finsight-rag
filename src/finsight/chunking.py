"""Split cleaned page records into overlapping chunks that keep their page metadata."""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Try to split at paragraph breaks first, then lines, then sentences, then words
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split_into_pieces(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split text into pieces no longer than chunk_size.

    Separators stay attached to the end of each piece, so joining the
    pieces back together reproduces the original text exactly.
    """
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        # Last resort: hard cut by character count
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator, *finer = separators
    parts = text.split(separator)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + separator if i < len(parts) - 1 else part
        if len(piece) <= chunk_size:
            pieces.append(piece)
        else:
            pieces.extend(_split_into_pieces(piece, chunk_size, finer))
    return [p for p in pieces if p]


def _merge_pieces(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack pieces into chunks, carrying trailing pieces forward as overlap."""
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for piece in pieces:
        if current and length + len(piece) > chunk_size:
            chunks.append("".join(current).strip())
            # Drop pieces from the front until what's left fits as overlap
            while current and (length > overlap or length + len(piece) > chunk_size):
                length -= len(current.pop(0))
        current.append(piece)
        length += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def split_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text into chunks of at most chunk_size characters with up to `overlap` shared."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    pieces = _split_into_pieces(text, chunk_size, separators or DEFAULT_SEPARATORS)
    return _merge_pieces(pieces, chunk_size, overlap)


def chunk_pages(pages: list[dict], chunk_size: int = 1000, overlap: int = 150) -> list[dict]:
    """Chunk each cleaned page separately, so every chunk belongs to exactly one page."""
    chunks: list[dict] = []
    for page in pages:
        doc_id = Path(page["document"]).stem              # e.g. MSFT_FY2026_10K
        search_from = 0
        for i, text in enumerate(split_text(page["text"], chunk_size, overlap)):
            chunk = {
                "chunk_id": f"{doc_id}_p{page['page']:03d}_c{i:02d}",
                **{k: v for k, v in page.items() if k not in ("text", "char_count", "item_starts")},
                "chunk_index": i,
                "text": text,
                "char_count": len(text),
            }
            if page.get("item_starts"):
                # A new Item starts inside this page: label the chunk by where it starts
                start = page["text"].find(text[:80], search_from)
                start = search_from if start < 0 else start
                search_from = start
                for offset, item in page["item_starts"]:
                    if offset <= start + 40:        # a heading at the very top of the chunk counts
                        chunk["item"] = item
            chunks.append(chunk)
    logger.info("Created %d chunks from %d pages", len(chunks), len(pages))
    return chunks