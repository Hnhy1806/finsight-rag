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