"""Tests for chunking. Run with: pytest -v"""
import pytest

from finsight.chunking import chunk_pages, split_text
from finsight.config import RAW_DIR
from finsight.document_loader import load_pdf
from finsight.text_cleaning import clean_pages

PDF_PATH = RAW_DIR / "MSFT_FY2026_10K.pdf"


# --- Unit tests ---

def test_short_text_is_one_chunk():
    assert split_text("Revenue grew 18%.", chunk_size=100, overlap=10) == ["Revenue grew 18%."]


def test_prefers_paragraph_breaks():
    text = "A" * 60 + "\n\n" + "B" * 60
    assert split_text(text, chunk_size=100, overlap=0) == ["A" * 60, "B" * 60]


def test_chunks_respect_size_limit():
    text = " ".join(f"word{i}" for i in range(1000))
    assert all(len(c) <= 200 for c in split_text(text, chunk_size=200, overlap=40))


def test_overlap_repeats_text():
    text = "\n".join(f"Line {i} of the report." for i in range(40))
    chunks = split_text(text, chunk_size=200, overlap=60)
    # The first line of each chunk should also appear in the previous chunk
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.splitlines()[0] in prev


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        split_text("text", chunk_size=100, overlap=100)


# --- Integration tests on the real 10-K ---

@pytest.fixture(scope="module")
def pages():
    if not PDF_PATH.exists():
        pytest.skip("10-K PDF not downloaded")
    return clean_pages(load_pdf(PDF_PATH, company="Microsoft", fiscal_year=2026))


@pytest.fixture(scope="module")
def chunks(pages):
    return chunk_pages(pages, chunk_size=1000, overlap=150)


def test_no_chunk_over_limit(chunks):
    assert max(c["char_count"] for c in chunks) <= 1000


def test_chunk_ids_unique(chunks):
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_metadata_preserved(chunks):
    for c in chunks:
        assert c["company"] == "Microsoft"
        assert c["fiscal_year"] == 2026
        assert c["item"]
        assert c["chunk_id"].startswith(f"MSFT_FY2026_10K_p{c['page']:03d}_")


def test_every_chunk_comes_from_its_page(pages, chunks):
    # No chunk crosses a page: its text must appear inside its own page
    page_text = {p["page"]: p["text"] for p in pages}
    for c in chunks:
        assert c["text"] in page_text[c["page"]]


def test_no_text_lost(pages, chunks):
    # Every word on every page must appear in at least one of that page's chunks
    for p in pages:
        page_chunks = " ".join(c["text"] for c in chunks if c["page"] == p["page"])
        assert set(p["text"].split()) <= set(page_chunks.split())

def test_chunks_after_a_heading_get_the_new_item():
    text = "Business text. " * 40 + "\nItem 1A. Risk Factors\n" + "Risk text. " * 60
    page = {"document": "NV.pdf", "page": 12, "item": "Item 1", "text": text,
            "item_starts": [[text.index("Item 1A."), "Item 1A"]]}
    chunks = chunk_pages([page], chunk_size=300, overlap=0)
    assert chunks[0]["item"] == "Item 1" and chunks[-1]["item"] == "Item 1A"
    assert "item_starts" not in chunks[0]
