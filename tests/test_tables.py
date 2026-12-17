"""Tests for table extraction. Unit tests use hand-made cells; integration tests use the 10-K."""
import pytest

from finsight.config import RAW_DIR
from finsight.tables import build_table_chunks, chunk_table, parse_table

PDF_PATH = RAW_DIR / "MSFT_FY2026_10K.pdf"


def row(*cells):
    """Cells as (text, bbox) with columns at x = 0, 100, 200, ... so headers line up with values."""
    return [(text, (i * 100, 0, i * 100 + 80, 10)) for i, text in enumerate(cells)]


INCOME = [
    row("(In millions, except per share amounts)", "", "", ""),
    row("Year Ended June 30,", "2026", "2025", "2024"),
    row("Revenue:", "", "", ""),
    row("Product", "$ 64,696", "$ 63,946", "$ 64,773"),
    row("Total revenue", "331,839", "281,724", "245,122"),
    row("Net income", "133,749", "101,832", "88,136"),
    row("Earnings per share:", "", "", ""),
    row("Diluted", "17.95", "13.64", "11.80"),
]


# --- parse_table ---

def test_rows_carry_section_and_year_labels():
    parsed = parse_table(INCOME)
    assert parsed["headers"] == ["2026", "2025", "2024"]
    assert parsed["units"] == "(In millions, except per share amounts)"
    assert "Revenue: Product | 2026: 64,696 | 2025: 63,946 | 2024: 64,773" in parsed["rows"]
    assert "Earnings per share: Diluted | 2026: 17.95 | 2025: 13.64 | 2024: 11.80" in parsed["rows"]


def test_section_resets_after_a_total_row():
    rows = parse_table(INCOME)["rows"]
    assert "Total revenue | 2026: 331,839 | 2025: 281,724 | 2024: 245,122" in rows
    assert "Net income | 2026: 133,749 | 2025: 101,832 | 2024: 88,136" in rows    # not "Revenue: Net income"


def test_negative_values_in_parentheses_are_kept():
    rows = parse_table([row("", "2026", "2025"), row("Interest expense", "(3,051)", "(2,385)")])["rows"]
    assert rows == ["Interest expense | 2026: (3,051) | 2025: (2,385)"]


def test_table_without_year_headers_is_out_of_scope():
    parsed = parse_table([row("Declaration Date", "Record Date", "Amount"), row("June 10, 2026", "Aug 20, 2026", "6,759")])
    assert parsed["rows"] == []


def test_merged_cell_row_is_skipped():
    parsed = parse_table([row("", "2026", "2025"), row("Interest payments", "1,405  29,848", "24,148")])
    assert parsed["rows"] == [] and parsed["skipped_rows"] == 1


def test_chunk_table_repeats_header_and_respects_size():
    rows = [f"Row {i} | 2026: {i},000 | 2025: {i},500" for i in range(40)]
    chunks = chunk_table("TABLE: TEST (In millions) | p. 1", rows, max_chars=300)
    assert len(chunks) > 1
    assert all(c.startswith("TABLE: TEST") and len(c) <= 300 for c in chunks)
    assert sum(c.count("\nRow ") for c in chunks) == 40      # every row exactly once


# --- integration: the real 10-K ---

@pytest.fixture(scope="module")
def table_chunks():
    if not PDF_PATH.exists():
        pytest.skip("10-K PDF not downloaded")
    from finsight.document_loader import load_pdf
    from finsight.text_cleaning import clean_pages
    pages = clean_pages(load_pdf(PDF_PATH, company="Microsoft", fiscal_year=2026))
    return build_table_chunks(PDF_PATH, pages)


def all_rows(chunks, page):
    return "\n".join(c["text"] for c in chunks if c["page"] == page)


def test_income_statement_eps_keeps_its_years(table_chunks):
    assert "Earnings per share: Diluted | 2026: 17.95 | 2025: 13.64 | 2024: 11.80" in all_rows(table_chunks, 50)


def test_capex_row_is_labelled(table_chunks):
    assert ("Investing: Additions to property and equipment | 2026: (115,948) | 2025: (64,551) | 2024: (44,477)"
            in all_rows(table_chunks, 53))


def test_segment_growth_row(table_chunks):
    assert "Intelligent Cloud: Revenue | 2026: 137,791 | 2025: 106,265 | Percentage Change: 30%" in all_rows(table_chunks, 38)


def test_no_scrambled_decimals(table_chunks):
    # The table finder's own text turned 17.95 into "1795 ."; cells must be re-read
    text = "\n".join(c["text"] for c in table_chunks)
    assert "1795" not in text and "Totalrevenue" not in text


def test_text_header_tables_are_left_out(table_chunks):
    assert not any("Record Date" in c["text"] or "Exhibit Number" in c["text"] for c in table_chunks)


def test_table_chunk_metadata(table_chunks):
    ids = [c["chunk_id"] for c in table_chunks]
    assert len(ids) == len(set(ids))
    for c in table_chunks:
        assert c["chunk_type"] == "table" and c["char_count"] <= 1000
        assert c["text"].startswith("TABLE: ") and f"p. {c['page']}" in c["text"].splitlines()[0]
        assert c["company"] == "Microsoft" and c["item"]


# --- NVIDIA's layout (Phase 18) ---

def test_date_headers_and_separate_percent_cells():
    rows = [
        row("", "Jan 25, 2026", "Jan 26, 2025", "% Change"),
        row("($ in millions)", "", "", ""),
        row("Graphics", "22,459", "14,304", "57", "%"),
    ]
    rows[2][4] = ("%", (330, 0, 340, 10))          # the "%" sits just right of "57"
    parsed = parse_table(rows)
    assert parsed["units"] == "($ in millions)"
    assert parsed["rows"] == ["Graphics | Jan 25, 2026: 22,459 | Jan 26, 2025: 14,304 | % Change: 57%"]


def test_label_above_the_header_row_is_not_a_section():
    rows = [row("Year Ended", "", ""), row("", "2026", "2025"), row("Revenue", "215,938", "130,497")]
    assert parse_table(rows)["rows"] == ["Revenue | 2026: 215,938 | 2025: 130,497"]


NVDA_PDF = RAW_DIR / "NVDA_FY2026_10K.pdf"


@pytest.mark.skipif(not NVDA_PDF.exists(), reason="NVIDIA 10-K not downloaded")
def test_nvidia_income_statement_rows():
    from finsight.document_loader import load_pdf
    from finsight.text_cleaning import clean_pages
    pages = clean_pages(load_pdf(NVDA_PDF, "NVIDIA", 2026))
    text = all_rows(build_table_chunks(NVDA_PDF, pages), 51)
    assert "Net income per share: Diluted | Jan 25, 2026: 4.90 | Jan 26, 2025: 2.94 | Jan 28, 2024: 1.19" in text
