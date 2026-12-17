"""Tests for the calculator tool. Pure Python: no API calls."""
import pytest

from finsight.calculator import (
    CALCULATE_TOOL, CalculationError, compute, run_calculation, supported_forms,
)


def op(value, unit="millions", page=50, label="x"):
    return {"label": label, "value": value, "unit": unit, "page": page}


PASSAGES = [
    {"page": 50, "text": "Total revenue\n331,839\n281,724\nOperating income\n155,237\n128,528"},
    {"page": 34, "text": "Microsoft Cloud revenue increased 27% to $214.4 billion."},
]


def test_ratio_is_a_percent():
    result = compute("ratio", op(155237), op(331839))
    assert result["unit"] == "percent"
    assert result["value"] == pytest.approx(46.78, abs=0.01)


def test_growth_rate():
    result = compute("growth_rate", op(155237), op(128528))
    assert result["value"] == pytest.approx(20.78, abs=0.01)


def test_difference_keeps_a_unit():
    result = compute("difference", op(155237), op(128528))
    assert result == {**result, "value": 26709, "unit": "millions"}


def test_units_are_converted_before_dividing():
    # $214.4 billion / $331,839 million: without conversion this would be 0.065%
    result = compute("ratio", op(214.4, "billions", 34), op(331839))
    assert result["value"] == pytest.approx(64.61, abs=0.01)


def test_money_and_percent_cannot_mix():
    with pytest.raises(CalculationError):
        compute("ratio", op(41, "percent"), op(331839))


def test_division_by_zero_refused():
    with pytest.raises(CalculationError):
        compute("growth_rate", op(5), op(0))


def test_unknown_operation_refused():
    with pytest.raises(CalculationError):
        compute("average", op(1), op(2))


def test_run_calculation_verifies_inputs_against_pages():
    ok = run_calculation({"operation": "ratio", "a": op(155237), "b": op(331839)}, PASSAGES)
    assert ok["ok"] and "46.78" in ok["message"]


def test_value_not_on_cited_page_is_refused():
    bad = run_calculation({"operation": "ratio", "a": op(155237, page=34), "b": op(331839)}, PASSAGES)
    assert not bad["ok"] and "does not appear on page 34" in bad["message"]


def test_page_not_in_sources_is_refused():
    bad = run_calculation({"operation": "ratio", "a": op(155237, page=99), "b": op(331839)}, PASSAGES)
    assert not bad["ok"] and "not among the sources" in bad["message"]


def test_malformed_input_is_refused_not_raised():
    bad = run_calculation({"operation": "ratio", "a": op(1)}, PASSAGES)
    assert not bad["ok"]


def test_supported_forms_cover_rounding_and_money_units():
    assert {46.8, 46.78, 47.0, 100.0} <= supported_forms(46.7808, "percent")
    forms = supported_forms(26709, "millions")
    assert 26709 in forms and 26.7 in forms          # $26,709 million = $26.7 billion


def test_tool_schema_shape():
    assert CALCULATE_TOOL["name"] == "calculate"
    schema = CALCULATE_TOOL["input_schema"]
    assert schema["required"] == ["operation", "a", "b"]
    assert schema["properties"]["operation"]["enum"] == ["growth_rate", "difference", "ratio"]


# --- several reports (Phase 18) ---

TWO_REPORTS = [
    {"page": 50, "text": "Operating income 155,237 Revenue 331,839", "document": "MSFT_FY2026_10K.pdf", "fiscal_year": 2026},
    {"page": 50, "text": "Operating income 130,387 Revenue 215,938", "document": "NVDA_FY2026_10K.pdf", "fiscal_year": 2026},
]


def test_two_reports_need_a_source_code():
    result = run_calculation({"operation": "ratio", "a": op(130387), "b": op(215938)}, TWO_REPORTS)
    assert not result["ok"] and "give each input's source code" in result["message"]


def test_source_code_picks_the_right_report():
    a, b = {**op(130387), "source": "NVDA FY2026"}, {**op(215938), "source": "NVDA FY2026"}
    assert run_calculation({"operation": "ratio", "a": a, "b": b}, TWO_REPORTS)["ok"]
    wrong = {**op(130387), "source": "MSFT FY2026"}      # NVIDIA's number, Microsoft's report
    result = run_calculation({"operation": "ratio", "a": wrong, "b": b}, TWO_REPORTS)
    assert not result["ok"] and "does not appear on MSFT FY2026 page 50" in result["message"]
