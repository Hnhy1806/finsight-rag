"""Tests for the PDF loader. Run with: pytest -v"""
import pytest

from finsight.config import RAW_DIR
from finsight.document_loader import load_jsonl, load_pdf, save_jsonl

PDF_PATH = RAW_DIR / "MSFT_FY2026_10K.pdf"

# The PDF isn't in Git, so skip (don't fail) for someone who hasn't downloaded it
pytestmark = pytest.mark.skipif(not PDF_PATH.exists(), reason="10-K PDF not downloaded")


@pytest.fixture(scope="module")
def records():
    return load_pdf(PDF_PATH, company="Microsoft", fiscal_year=2026)


def test_one_record_per_page(records):
    assert len(records) == 124


def test_pages_are_1_based_and_sequential(records):
    assert [r["page"] for r in records] == list(range(1, 125))


def test_metadata_on_every_record(records):
    for r in records:
        assert r["company"] == "Microsoft"
        assert r["fiscal_year"] == 2026
        assert r["document"] == "MSFT_FY2026_10K.pdf"


def test_known_page_content(records):
    # Guards against off-by-one citations: PDF page 50 is the income statement
    page_50 = next(r for r in records if r["page"] == 50)
    assert "INCOME STATEMENTS" in page_50["text"]


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_pdf("does_not_exist.pdf", company="X", fiscal_year=2026)


def test_jsonl_round_trip(records, tmp_path):
    out = tmp_path / "pages.jsonl"
    save_jsonl(records, out)
    assert load_jsonl(out) == records