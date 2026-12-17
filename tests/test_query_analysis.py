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


# --- two companies indexed (Phase 18) ---

BOTH = {"Microsoft", "NVIDIA"}
ALIASES = {"Microsoft": ["MSFT"], "NVIDIA": ["NVDA"]}


def test_one_named_company_becomes_a_company_filter():
    result = analyze("What was Nvidia's revenue in fiscal 2026?", BOTH, ALIASES)
    assert result["filters"] == {"company": "NVIDIA"} and not result["comparison"]
    assert analyze("MSFT capex?", BOTH, ALIASES)["filters"] == {"company": "Microsoft"}


def test_two_named_companies_or_comparison_words_mean_per_company_retrieval():
    for question in ["Did Microsoft or NVIDIA grow revenue faster?",
                     "Which company had the higher operating margin?",
                     "What risks do both companies mention?"]:
        result = analyze(question, BOTH, ALIASES)
        assert result["comparison"] and result["companies"] == ["Microsoft", "NVIDIA"], question
        assert "company" not in (result["filters"] or {})


def test_risk_comparison_keeps_the_section_filter():
    result = analyze("What risks do both companies mention?", BOTH, ALIASES)
    assert result["filters"]["item"]("Item 1A")


def test_no_company_named_searches_both_reports():
    result = analyze("What was diluted earnings per share in fiscal year 2025?", BOTH, ALIASES)
    assert result["filters"] is None and not result["comparison"] and result["companies"] == []


def test_comparing_one_company_with_itself_is_not_a_company_comparison():
    result = analyze("Compare Microsoft's revenue in 2025 vs 2026", BOTH, ALIASES)
    assert result["filters"] == {"company": "Microsoft"} and not result["comparison"]


def test_with_one_report_there_is_no_company_filter():
    assert analyze("What was Microsoft's revenue?", {"Microsoft"})["filters"] is None
