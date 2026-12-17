"""Deterministic financial arithmetic for the LLM's `calculate` tool.

The model never does arithmetic. It sends two inputs, each copied from a cited
page, and one of three operations. This module checks every input against the
text of its cited page, converts units, computes the result and explains it.
"""
from __future__ import annotations

from finsight.citations import numbers_in, source_code

# Money units scale to plain dollars so that billions and millions can be combined.
MONEY_SCALE = {"units": 1, "thousands": 1e3, "millions": 1e6, "billions": 1e9}
OTHER_UNITS = ("percent", "per_share", "count")
UNITS = tuple(MONEY_SCALE) + OTHER_UNITS

OPERATIONS = {
    "growth_rate": "(a - b) / b x 100: percent change from b (earlier) to a (later)",
    "difference": "a - b, in a's unit",
    "ratio": "a / b x 100: a as a percent of b (margins, shares)",
}

_OPERAND_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "description": "What the number is, e.g. 'Operating income FY2026'"},
        "value": {"type": "number", "description": "The number exactly as written in the source, without $ or commas"},
        "unit": {"type": "string", "enum": list(UNITS),
                 "description": "Unit as stated in the source, e.g. 'millions' for a table '(In millions)'"},
        "page": {"type": "integer", "description": "The page the value was copied from"},
        "source": {"type": "string",
                   "description": "The source code from the source header, e.g. 'MSFT FY2026'. "
                                  "Required when the sources come from more than one report."},
    },
    "required": ["label", "value", "unit", "page"],
}

CALCULATE_TOOL = {
    "name": "calculate",
    "description": (
        "Exact arithmetic on two numbers taken from the sources. Use it for every growth rate, "
        "difference, margin, share or ratio; never calculate in your head. "
        "Operations: " + "; ".join(f"{k} = {v}" for k, v in OPERATIONS.items()) + ". "
        "Copy each input exactly as the source writes it, with its unit, page and source code. "
        "Both inputs must belong to the same company unless you are deliberately comparing companies. "
        "The tool rejects an input whose value does not appear on its page."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": list(OPERATIONS)},
            "a": _OPERAND_SCHEMA,
            "b": _OPERAND_SCHEMA,
        },
        "required": ["operation", "a", "b"],
    },
}


class CalculationError(ValueError):
    """An input or operation the calculator refuses. The message is shown to the model."""


def _in_base_units(operand: dict) -> float:
    return float(operand["value"]) * MONEY_SCALE.get(operand["unit"], 1)


def compute(operation: str, a: dict, b: dict) -> dict:
    """Run one operation on two operands. Returns value, unit and a readable formula."""
    if operation not in OPERATIONS:
        raise CalculationError(f"unknown operation {operation!r}; use one of {list(OPERATIONS)}")
    for operand in (a, b):
        if operand.get("unit") not in UNITS:
            raise CalculationError(f"unknown unit {operand.get('unit')!r}; use one of {list(UNITS)}")

    a_money, b_money = a["unit"] in MONEY_SCALE, b["unit"] in MONEY_SCALE
    if a_money != b_money or (not a_money and a["unit"] != b["unit"]):
        raise CalculationError(f"cannot combine {a['unit']} with {b['unit']}")

    x, y = _in_base_units(a), _in_base_units(b)
    formula_inputs = f"{a['value']:,} {a['unit']} ({_where(a)}), {b['value']:,} {b['unit']} ({_where(b)})"

    if operation == "difference":
        scale = MONEY_SCALE.get(a["unit"], 1)
        return {"value": (x - y) / scale, "unit": a["unit"],
                "formula": f"a - b with {formula_inputs}"}
    if y == 0:
        raise CalculationError("b is zero, so this cannot be divided")
    if operation == "growth_rate":
        return {"value": (x - y) / abs(y) * 100, "unit": "percent",
                "formula": f"(a - b) / b x 100 with {formula_inputs}"}
    return {"value": x / y * 100, "unit": "percent",
            "formula": f"a / b x 100 with {formula_inputs}"}


def _where(operand: dict) -> str:
    return f"{operand['source']} page {operand.get('page')}" if operand.get("source") else f"page {operand.get('page')}"


def verify_operand(operand: dict, page_text: dict[tuple, str]) -> None:
    """Refuse an input whose page was not retrieved or whose value is not on that page.

    `page_text` is keyed by (source code, page). An input without a source code is
    accepted only when all sources come from one report.
    """
    page, code = operand.get("page"), operand.get("source")
    codes = {c for c, _ in page_text}
    if code is None:
        if len(codes) > 1:
            raise CalculationError(
                f"the sources come from several reports ({', '.join(sorted(codes))}); "
                "give each input's source code")
        code = next(iter(codes), None)
    if (code, page) not in page_text:
        raise CalculationError(f"{_where(operand)} is not among the sources; cite a page you were given")
    if float(operand["value"]) not in numbers_in(page_text[(code, page)]):
        raise CalculationError(
            f"{operand['value']} ({operand.get('label', '')}) does not appear on {_where(operand)}; "
            "copy the number exactly as the page writes it"
        )


def supported_forms(value: float, unit: str) -> set[float]:
    """Ways the answer may write a calculator result (rounded, or money in other units)."""
    forms = {round(value, d) for d in (0, 1, 2)}
    if unit == "percent":
        forms.add(100.0)               # the "x 100" in a written-out percent formula
    if unit in MONEY_SCALE:
        base = value * MONEY_SCALE[unit]
        for scale in MONEY_SCALE.values():
            forms |= {round(base / scale, d) for d in (0, 1, 2)}
    return {abs(f) for f in forms}


def run_calculation(tool_input: dict, passages: list[dict]) -> dict:
    """Verify and compute one tool call. Never raises: errors come back as ok=False."""
    page_text: dict[tuple, str] = {}
    for p in passages:
        key = (source_code(p), p["page"])
        page_text[key] = page_text.get(key, "") + "\n" + p["text"]
    record = {"input": tool_input, "ok": False}
    try:
        a, b = tool_input["a"], tool_input["b"]
        verify_operand(a, page_text)
        verify_operand(b, page_text)
        result = compute(tool_input["operation"], a, b)
    except (CalculationError, KeyError, TypeError) as exc:
        record["message"] = f"Calculation refused: {exc}"
        return record
    shown = f"{result['value']:,.2f}"
    record.update(ok=True, **result, message=(
        f"Result: {shown} {result['unit']} = {result['formula']}. "
        "Report it rounded sensibly, show the formula, and cite the source and page of both inputs."
    ))
    return record
