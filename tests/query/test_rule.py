"""Unit tests for ConditionRule.evaluate on numeric and null cells."""

import math

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from imgnet.query.rule import ConditionRule, parse_rule_node

NUMERIC_COMPARISONS = ("<", "<=", ">", ">=")
ALL_COMPARISONS = ("==", "!=", "<", "<=", ">", ">=")


def _evaluate(value: object, comparison: str, rule_value: str, tag: str = "PatientAge") -> bool:
    rule = ConditionRule(
        modality="CT",
        tag=tag,
        comparison=comparison,  # type: ignore[arg-type]
        value=rule_value,
    )
    return rule.evaluate(pd.Series({tag: value}))


def _numeric_cases() -> list[tuple[str, object, bool]]:
    """True and false cases for each numeric operator, on float, int, and float64."""
    cases: list[tuple[str, object, bool]] = []
    below = (40.0, 40, np.float64(40.0))
    above = (60.0, 60, np.float64(60.0))
    equal = (50.0, 50, np.float64(50.0))

    for raw in below:
        cases.extend(
            [
                ("<", raw, True),
                ("<=", raw, True),
                (">", raw, False),
                (">=", raw, False),
            ]
        )
    for raw in above:
        cases.extend(
            [
                ("<", raw, False),
                ("<=", raw, False),
                (">", raw, True),
                (">=", raw, True),
            ]
        )
    for raw in equal:
        cases.extend(
            [
                ("<", raw, False),
                ("<=", raw, True),
                (">", raw, False),
                (">=", raw, True),
            ]
        )
    return cases


@pytest.mark.parametrize(("comparison", "raw", "expected"), _numeric_cases())
def test_numeric_comparisons_on_scalar_numbers(
    comparison: str, raw: object, expected: bool
) -> None:
    assert _evaluate(raw, comparison, "50") is expected


@pytest.mark.parametrize("comparison", ALL_COMPARISONS)
@pytest.mark.parametrize("raw", [float("nan"), None])
def test_nulls_never_match(comparison: str, raw: object) -> None:
    assert _evaluate(raw, comparison, "50") is False


def test_string_numeric_is_compared_as_a_number() -> None:
    assert _evaluate("65.0", ">", "50") is True


def test_non_numeric_string_does_not_match_and_does_not_raise() -> None:
    assert _evaluate("N/A", ">", "50") is False


def test_equality_matches_float_by_its_python_string_form() -> None:
    # 3.0 stringifies as "3.0", and "==" is an unanchored regex, so "3" matches.
    assert _evaluate(3.0, "==", "3", tag="SliceThickness") is True
    assert _evaluate(3.0, "==", r"^3\.0$", tag="SliceThickness") is True


def test_non_numeric_comparison_value_is_rejected_at_parse() -> None:
    # Lark wraps transformer errors in VisitError. Callers should see the
    # pydantic error itself, which is a ValueError.
    with pytest.raises(ValidationError, match="needs a numeric value"):
        parse_rule_node("CT(SliceThickness<abc)")


def test_nan_math_is_null() -> None:
    assert math.isnan(float("nan"))
    assert _evaluate(np.float64("nan"), "!=", "50") is False
