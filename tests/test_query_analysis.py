"""Tests for rule-based query analysis. No model, no API."""
from finsight.query_analysis import analyze, make_analyzer

MSFT = {"Microsoft"}


def test_risk_question_filters_to_item_1a():
    result = analyze("What risks did management identify related to AI?", MSFT)
    item_filter = result["filters"]["item"]
    assert item_filter("Item 1A") and not item_filter("Item 7") and not item_filter("Item 8")
    assert result["reasons"] == ["risk question -> Item 1A (Risk Factors)"]


def test_years_in_the_question_do_not_become_a_fiscal_year_filter():
    # The FY2026 10-K also reports 2024 figures: filtering to fiscal_year 2024 would find nothing
    result = analyze("What was diluted earnings per share in fiscal year 2024?", MSFT)
    assert result["filters"] is None and result["unknown_company"] is None


def test_financial_questions_get_no_section_filter():
    # Cash from operations is in MD&A (Item 7) AND the cash flow statement (Item 8)
    assert analyze("How much cash did Microsoft generate from operations?", MSFT)["filters"] is None


def test_question_about_another_company_is_flagged():
    assert analyze("What was Apple's revenue in fiscal 2026?", MSFT)["unknown_company"] == "Apple"
    assert analyze("What was NVIDIA revenue?", MSFT)["unknown_company"] == "NVIDIA"


def test_company_named_as_counterparty_is_not_flagged():
    assert analyze("How much did Microsoft invest in OpenAI?", MSFT)["unknown_company"] is None
    assert analyze("What risks does competition from Apple pose?", MSFT)["unknown_company"] is None


def test_people_and_products_are_not_companies():
    assert analyze("How much salary did Satya Nadella receive?", MSFT)["unknown_company"] is None
    assert analyze("How much did Azure revenue grow?", MSFT)["unknown_company"] is None


def test_indexed_company_is_not_flagged():
    analyzer = make_analyzer([{"company": "Microsoft"}, {"company": "Apple"}])
    assert analyzer("What was Apple's revenue in fiscal 2026?")["unknown_company"] is None


def test_indexed_company_is_never_unknown_whatever_its_spelling():
    from finsight.query_analysis import analyze
    for question in ["What was NVIDIA's revenue?", "What was Nvidia's revenue?"]:
        assert analyze(question, {"Microsoft", "NVIDIA"})["unknown_company"] is None
    assert analyze("What was Apple's revenue?", {"Microsoft", "NVIDIA"})["unknown_company"] == "Apple"
