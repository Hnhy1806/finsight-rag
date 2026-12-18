"""Tests for the report quality gate (Phase 24a). PDFs are generated on the fly with PyMuPDF."""
import pymupdf
import pytest

from finsight.quality import (
    Check, _items_found, _leftover_lines, check_report, detect_metadata, overall_status, run_checks,
    short_company_name,
)

SENTENCES = ["The Company designs, develops and sells products and services worldwide.",
             "Revenue increased, driven by growth in cloud services.", "Hardware sales were lower.",
             "Operating expenses rose with investment in research.", "Cash flows remained strong.",
             "Competition in our markets is intense.", "We depend on a limited number of suppliers.",
             "Foreign currency movements affected results.", "Gross margin decreased slightly."]


def filler(i):
    """Body text that differs from page to page, as real report pages do."""
    order = SENTENCES[i % len(SENTENCES):] + SENTENCES[:i % len(SENTENCES)]
    return " ".join(order * 3)


FILLER = filler(0)


def make_pdf(path, pages):
    """Write a PDF with one page per string (text is wrapped into a box)."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 40, 560, 800), text, fontsize=8)
    doc.save(path)
    return path


def known_layout_10k(n_pages=40):
    """A 10-K in NVIDIA's layout: 'Table of Contents' link at the top, page number at the bottom."""
    cover = ("UNITED STATES SECURITIES AND EXCHANGE COMMISSION\nFORM 10-K\n"
             "For the fiscal year ended December 31, 2026\n\nACME WIDGETS, INC.\n"
             "(Exact name of registrant as specified in its charter)\n" + FILLER)
    pages = [cover]
    items = ["Item 1. Business", "Item 1A. Risk Factors", "Item 7. Management's Discussion",
             "Item 8. Financial Statements"]
    for i in range(1, n_pages):
        heading = items[i // (n_pages // 4 + 1)] + "\n" if i % (n_pages // 4 + 1) == 1 else ""
        pages.append(f"Table of Contents\n{heading}{filler(i)}\n{i + 1}")
    return pages


def test_short_company_name():
    assert short_company_name("MICROSOFT CORPORATION") == "Microsoft"
    assert short_company_name("NVIDIA CORPORATION") == "NVIDIA"
    assert short_company_name("Apple Inc.") == "Apple"
    assert short_company_name("THE COCA-COLA COMPANY") == "The Coca-Cola"


def test_detect_metadata_reads_the_cover_page():
    text = ("FORM 10-K\nFor the fiscal year ended January 25, 2026\n\nNVIDIA CORPORATION\n"
            "(Exact name of registrant as specified in its charter)")
    meta = detect_metadata(text)
    assert meta["company"] == "NVIDIA" and meta["fiscal_year_end"] == "January 25, 2026"
    assert meta["fiscal_year"] == 2026


def test_detect_metadata_microsoft_style_cover_and_missing_values():
    text = "FORM 10-K\nFor the Fiscal Year Ended June 30, 2026\nCommission File Number 001-37845\n \nMICROSOFT CORPORATION\n"
    assert detect_metadata(text)["company"] == "Microsoft"
    assert detect_metadata("nothing useful here") == {"company_full": None, "company": None,
                                                      "fiscal_year_end": None, "fiscal_year": None}


def test_items_found_splits_combined_labels():
    pages = [{"item": "Item 9B, 9C, 10, 11"}, {"item": "Front matter", "item_starts": [[0, "Item 1A"]]},
             {"item": "Exhibit 31.1"}]
    assert _items_found(pages) == {"9B", "9C", "10", "11", "1A"}


def test_leftover_lines_finds_a_header_on_most_pages():
    pages = [{"text": f"ACME Corp Annual Report 2026\nbody text {i}\nmore body"} for i in range(10)]
    pages += [{"text": "different\nbody\nend"} for _ in range(2)]
    leftovers = _leftover_lines(pages)
    assert ("ACME Corp Annual Report #", 10 / 12) in leftovers


def test_overall_status_is_the_worst_check():
    assert overall_status([Check("a", "pass", ""), Check("b", "warn", "")]) == "warn"
    assert overall_status([Check("a", "warn", ""), Check("b", "fail", "")]) == "fail"
    assert overall_status([]) == "pass"


def test_run_checks_fails_without_text_and_without_items():
    records = [{"text": "", "char_count": 0} for _ in range(10)]
    checks = {c.name: c for c in run_checks(records, [], [], 0)}
    assert checks["text_layer"].status == "fail" and "scanned" in checks["text_layer"].detail
    assert checks["items"].status == "warn" and checks["chunks"].status == "fail"


def test_known_layout_passes_its_checks(tmp_path):
    report = check_report(make_pdf(tmp_path / "acme.pdf", known_layout_10k()), include_tables=False)
    checks = {c.name: c.status for c in report.checks}
    assert report.metadata["company"] == "ACME Widgets" and report.metadata["fiscal_year"] == 2026
    assert checks["text_layer"] == checks["form_10k"] == checks["layout"] == "pass"
    assert checks["items"] == "pass" and checks["leftover"] == "pass"
    assert report.text_chunks and report.text_chunks[0]["company"] == "ACME Widgets"


def test_unknown_layout_is_flagged(tmp_path):
    """Different header and Item style: usable, but the gate should warn about Items, layout and leftovers."""
    pages = ["FORM 10-K\nFor the fiscal year ended December 31, 2026\n" + FILLER]
    pages += [f"ACME Widgets | 2026 Annual Report\nITEM 1A — RISK FACTORS\n{filler(i)}\nPage {i} of 30"
              for i in range(2, 31)]
    report = check_report(make_pdf(tmp_path / "odd.pdf", pages), include_tables=False)
    checks = {c.name: c for c in report.checks}
    assert report.status == "warn"
    assert checks["items"].status == "warn" and "no Items" in checks["items"].detail
    assert checks["leftover"].status == "warn" and "ACME Widgets" in checks["leftover"].detail
    assert checks["layout"].status == "warn"


def test_scanned_pdf_fails(tmp_path):
    doc = pymupdf.open()
    for _ in range(5):
        page = doc.new_page()
        page.draw_rect(pymupdf.Rect(50, 50, 500, 700), fill=(0.9, 0.9, 0.9))   # an "image" with no text
    doc.save(tmp_path / "scan.pdf")
    report = check_report(tmp_path / "scan.pdf", include_tables=False)
    assert report.status == "fail" and {c.name: c.status for c in report.checks}["text_layer"] == "fail"


def test_not_a_10k_is_flagged(tmp_path):
    report = check_report(make_pdf(tmp_path / "essay.pdf", [filler(i) for i in range(30)]), include_tables=False)
    checks = {c.name: c.status for c in report.checks}
    assert checks["form_10k"] == "warn" and checks["items"] == "warn" and report.status == "warn"


def test_too_many_pages_fails_before_processing(tmp_path):
    report = check_report(make_pdf(tmp_path / "long.pdf", ["x"] * 12), max_pages=10)
    assert report.status == "fail" and report.checks[0].name == "pages" and report.text_chunks == []
