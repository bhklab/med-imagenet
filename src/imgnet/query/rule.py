from __future__ import annotations

import operator
import re
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from lark import Lark, Transformer
from lark.exceptions import VisitError
from pydantic import BaseModel, Field, model_validator

GRAMMAR = r"""
start: modality "(" expr ")"
modality: WORD

?expr: expr "OR" term   -> or_expr
     | term

?term: term "AND" factor -> and_expr
     | factor

?factor: condition
       | "(" expr ")"

condition: WORD OP value

value: ESCAPED_STRING | NUMBER | WORD

OP: "==" | "!=" | "<=" | ">=" | "<" | ">"

%import common.WORD
%import common.NUMBER
%import common.ESCAPED_STRING
%import common.WS
%ignore WS
"""


PARSER = Lark(GRAMMAR, start="start")


def _format_rule_repr(node: ConditionRule | BoolRule, indent: int = 0) -> str:
    """Multiline repr with 2-space indents; nested BoolRule children step in further."""
    pad = " " * indent
    step = 2
    inner = " " * (indent + step)
    child_indent = indent + 2 * step

    if isinstance(node, ConditionRule):
        return (
            f"{pad}ConditionRule(\n"
            f"{inner}modality={repr(node.modality)},\n"
            f"{inner}tag={repr(node.tag)},\n"
            f"{inner}comparison={repr(node.comparison)},\n"
            f"{inner}value={repr(node.value)}\n"
            f"{pad})"
        )

    left = _format_rule_repr(node.left, child_indent)
    right = _format_rule_repr(node.right, child_indent)
    return (
        f"{pad}BoolRule(\n"
        f"{inner}modality={repr(node.modality)},\n"
        f"{inner}op={repr(node.op)},\n"
        f"{inner}left=\n{left},\n"
        f"{inner}right=\n{right}\n"
        f"{pad})"
    )


NUMERIC_OPS = {
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


class NonNumericSkips:
    """Count of non-numeric tokens skipped while evaluating one rule.

    ``_run_query`` passes a fresh instance per collection. The rule object
    itself is shared by every collection thread, so the count cannot live
    on the rule.
    """

    def __init__(self) -> None:
        self.count = 0

    def add(self) -> None:
        self.count += 1


def _is_scalar_null(value: object) -> bool:
    """True for None, NaN, pd.NA, and pd.NaT. Arrays are not scalar nulls."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return False
    return bool(pd.isna(cast("Any", value)))


def _cell_tokens(tag_value: object) -> list[object] | None:
    """Normalise a metadata cell into tokens.

    Returns None for a scalar null. Those never match, including ``!=``.
    Lists and arrays are unpacked before ``pd.isna``: ``pd.isna`` on an
    array returns an array, and using that as a boolean raises.
    """
    if isinstance(tag_value, (list, tuple, np.ndarray)):
        return list(tag_value)

    if tag_value is None or _is_scalar_null(tag_value):
        return None

    if isinstance(tag_value, str):
        stripped = tag_value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            matches = re.findall(
                r"""(['"])(.*?)\1|([^'",\s\[\]]+)""", tag_value
            )
            return [match[1] if match[1] else match[2] for match in matches]
        return [stripped]

    return [tag_value]


class ConditionRule(BaseModel):
    """Leaf: one tag compared to a value."""

    kind: Literal["condition"] = "condition"
    modality: str = Field(
        default="",
        description="The modality the rule applies to (filled after parse).",
    )
    tag: str = Field(description="The metadata tag the rule applies to.")
    value: str | list[str] = Field(
        description="The value to compare against.",
    )
    comparison: Literal[">", "<", ">=", "<=", "==", "!="] = Field(
        description=(
            "== and != are unanchored, case-sensitive regular expressions "
            "(re.search). (?i) makes them case-insensitive; ^...$ anchors "
            "them. < <= > >= compare numbers. Numeric text is parsed; "
            "non-numeric text does not match. Nulls never match."
        ),
    )

    def __repr__(self) -> str:
        return _format_rule_repr(self, 0)

    @model_validator(mode="after")
    def numeric_comparison_value_is_numeric(self) -> ConditionRule:
        """Reject ``<``/``>`` rules whose comparison value is not a number."""
        if self.comparison not in NUMERIC_OPS:
            return self
        if isinstance(self.value, list):
            msg = (
                f"{self.comparison} comparisons only support a numeric "
                "value, not a list."
            )
            raise ValueError(msg)
        try:
            float(self.value)
        except (TypeError, ValueError) as exc:
            msg = (
                f"Comparison {self.comparison!r} needs a numeric value, "
                f"got {self.value!r}."
            )
            raise ValueError(msg) from exc
        return self

    def evaluate(  # noqa: PLR0911, PLR0912
        self,
        row: pd.Series,
        skipped_non_numeric: NonNumericSkips | None = None,
    ) -> bool:
        """Evaluate whether a metadata row (Series indexed by tag names) matches this rule."""
        tokens = _cell_tokens(row.get(self.tag))
        if tokens is None:
            return False

        match self.comparison:
            case "==" | "=":
                patterns = (
                    self.value
                    if isinstance(self.value, list)
                    else [self.value]
                )
                for token in tokens:
                    text = str(token)
                    for pattern in patterns:
                        if re.search(pattern, text):
                            return True
                return False

            case "!=":
                patterns = (
                    self.value
                    if isinstance(self.value, list)
                    else [self.value]
                )
                for token in tokens:
                    text = str(token)
                    for pattern in patterns:
                        if re.search(pattern, text):
                            return False
                return True

            case ">" | "<" | ">=" | "<=":
                op_fn = NUMERIC_OPS[self.comparison]
                if isinstance(self.value, list):
                    msg = (
                        f"{self.comparison} comparison only compatible "
                        "with numeric arguments, not list."
                    )
                    raise ValueError(msg)
                threshold = float(self.value)
                for token in tokens:
                    if token is None or _is_scalar_null(token):
                        return False
                    try:
                        number = float(cast("Any", token))
                    except (TypeError, ValueError):
                        # Dirty text is a non-match. The caller warns once
                        # per rule per collection, not once per row.
                        if skipped_non_numeric is not None:
                            skipped_non_numeric.add()
                        return False
                    if not op_fn(number, threshold):
                        return False
                return True


class BoolRule(BaseModel):
    """Composite: AND / OR of two subtrees."""

    kind: Literal["bool"] = "bool"
    modality: str = Field(
        default="",
        description="The modality the rule applies to (filled after parse).",
    )
    op: Literal["AND", "OR"]
    left: ConditionRule | BoolRule
    right: ConditionRule | BoolRule

    def __repr__(self) -> str:
        return _format_rule_repr(self, 0)

    def evaluate(
        self,
        row: pd.Series,
        skipped_non_numeric: NonNumericSkips | None = None,
    ) -> bool:
        """Evaluate ``row`` with AND/OR of the two subtrees."""
        if self.op == "AND":
            return self.left.evaluate(
                row, skipped_non_numeric
            ) and self.right.evaluate(row, skipped_non_numeric)
        elif self.op == "OR":
            return self.left.evaluate(
                row, skipped_non_numeric
            ) or self.right.evaluate(row, skipped_non_numeric)
        else:
            msg = f"Invalid operator: {self.op}"
            raise ValueError(msg)


def _with_modality(
    node: ConditionRule | BoolRule, modality: str
) -> ConditionRule | BoolRule:
    """Attach modality to every node (no mutable transformer state)."""
    if isinstance(node, ConditionRule):
        return node.model_copy(update={"modality": modality})
    return node.model_copy(
        update={
            "modality": modality,
            "left": _with_modality(node.left, modality),
            "right": _with_modality(node.right, modality),
        }
    )


class RuleTransformer(Transformer):
    """Builds a tree without modality; `start` applies modality in one pass."""

    def modality(self, items: list[object]) -> str:
        return str(items[0])

    def condition(self, items: list[object]) -> ConditionRule:
        tag, op, value = items
        value_s = str(value)
        if value_s.startswith('"') and value_s.endswith('"'):
            value_s = value_s[1:-1]
        return ConditionRule(
            tag=str(tag),
            comparison=str(op),  # type: ignore
            value=value_s,
        )

    def and_expr(self, items: list[ConditionRule | BoolRule]) -> BoolRule:
        return BoolRule(op="AND", left=items[0], right=items[1])

    def or_expr(self, items: list[ConditionRule | BoolRule]) -> BoolRule:
        return BoolRule(op="OR", left=items[0], right=items[1])

    def value(self, items: list[object]) -> object:
        return items[0]

    def start(self, items: list[object]) -> ConditionRule | BoolRule:
        modality, expr = items
        return _with_modality(expr, str(modality))  # type: ignore


def parse_rule_node(string: str) -> ConditionRule | BoolRule:
    tree = PARSER.parse(string)
    try:
        return RuleTransformer().transform(tree)
    except VisitError as exc:
        # Lark wraps the callback's exception. Callers want that error.
        raise exc.orig_exc from None
