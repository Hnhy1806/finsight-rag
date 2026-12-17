"""Tests for text cleaning. Run with: pytest -v"""
import re

import pytest

from finsight.config import RAW_DIR
from finsight.document_loader import load_pdf
from finsight.text_cleaning import clean_pages, normalize_whitespace, parse_header

PDF_PATH = RAW_DIR / "MSFT_FY2026_10K.pdf"


# --- Unit tests: small hand-written inputs, no PDF needed ---

def test_parse_header_full():
    part, item, printed, body = parse_header("PART I\nItem 1A\n\xa0\n14\nITEM 1A. RISK FACTORS\n")
    assert (part, item, printed) == ("PART I", "Item 1A", 14)
    assert body.startswith("ITEM 1A. RISK FACTORS")


def test_parse_header_page_number_only():
    part, item, printed, body = parse_header("\xa0\n101\nSIGNATURES\n")
    assert (part, item, printed) == (None, None, 101)
    assert body.startswith("SIGNATURES")


def test_parse_header_no_header():
    text = "Exhibit 19.1\nGeneral Insider Trading Policy\n"
    assert parse_header(text) == (None, None, None, text)


def test_normalize_whitespace_keeps_numbers_and_one_blank_line():
    raw = "Total revenue\n   \n\xa0\n331,839\xa0 \n  \n\n281,724\n"
    assert normalize_whitespace(raw) == "Total revenue\n\n331,839\n\n281,724"


# --- Integration tests: the real 10-K ---

@pytest.fixture(scope="module")
def cleaned():
    if not PDF_PATH.exists():
        pytest.skip("10-K PDF not downloaded")
    return clean_pages(load_pdf(PDF_PATH, company="Microsoft", fiscal_year=2026))


def test_only_empty_page_dropped(cleaned):
    assert len(cleaned) == 123
    assert 124 not in {r["page"] for r in cleaned}


def test_headers_removed(cleaned):
    # The running header is "PART x" followed by an "Item ..." line. A page may still
    # legitimately start with a real "PART II" section title (e.g. pages 32 and 93).
    for r in cleaned:
        assert not re.match(r"PART [IV, ]+\n+Item ", r["text"])


def test_printed_page_matches_pdf_page(cleaned):
    for r in cleaned:
        if r["printed_page"] is not None:
            assert r["printed_page"] == r["page"]


def test_every_page_has_item(cleaned):
    assert all(r["item"] for r in cleaned)


def test_income_statement_numbers_survive(cleaned):
    page_50 = next(r for r in cleaned if r["page"] == 50)
    assert page_50["item"] == "Item 8"
    for number in ("331,839", "281,724", "245,122"):
        assert number in page_50["text"]


def test_no_non_breaking_spaces(cleaned):
    assert not any("\xa0" in r["text"] for r in cleaned)

# --- Layout 2: page number at the bottom, Items tracked from headings (NVIDIA) ---

from finsight.text_cleaning import find_headings, parse_footer  # noqa: E402


def test_parse_footer():
    printed, body = parse_footer("Table of Contents\nSome text.\n10\n")
    assert printed == 10 and body.strip() == "Some text."


def test_find_headings_ignores_references_and_the_table_of_contents():
    text = "Part I\nItem 1A. Risk Factors\nSee Item 15 of this Annual Report.\n"
    assert find_headings(text) == [(0, "PART I", None), (7, None, "Item 1A")]
    toc = "\n".join(f"Item {n}. Title" for n in range(1, 8))
    assert find_headings(toc) == []


def layout2_page(page, text):
    return {"document": "NV.pdf", "company": "NVIDIA", "fiscal_year": 2026, "doc_type": "10-K",
            "page": page, "text": text, "char_count": len(text)}


def test_layout2_items_carry_over_and_start_mid_page():
    pages = clean_pages([
        layout2_page(1, "Table of Contents\nCover page\n"),
        layout2_page(2, "Table of Contents\nPart I\nItem 1. Business\nWe make chips.\n4\n"),
        layout2_page(3, "Table of Contents\nMore business.\nItem 1A. Risk Factors\nRisks.\n5\n"),
        layout2_page(4, "Table of Contents\nMore risks.\n6\n"),
        layout2_page(5, "EXHIBIT 32.1\nCERTIFICATION\n"),
    ])
    assert [(p["page"], p["item"], p["printed_page"]) for p in pages] == [
        (1, "Front matter", None), (2, "Item 1", 4), (3, "Item 1", 5), (4, "Item 1A", 6), (5, "Exhibit 32.1", None)]
    assert pages[1]["part"] == "PART I"
    assert pages[2]["item_starts"] == [[15, "Item 1A"]]
