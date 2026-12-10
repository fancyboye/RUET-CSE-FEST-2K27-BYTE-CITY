"""Rule Language §1.4 operators with strict JSON typing and missing-fact semantics."""

from __future__ import annotations

import unicodedata
from typing import Any, Callable


def is_strict_int(value: Any) -> bool:
    """Return True iff value is an integer and NOT a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def json_scalar_type(value: Any) -> str | None:
    """Return the strict JSON scalar type tag ('bool', 'int', 'str'), or None if missing/non-scalar."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, str):
        return "str"
    return None


def strict_equal(a: Any, b: Any) -> bool:
    """Strict JSON scalar equality: same JSON type (bool != int) and exact value match."""
    ta = json_scalar_type(a)
    if ta is None:
        return False
    tb = json_scalar_type(b)
    if ta != tb:
        return False
    return a == b


def _nfc_lower(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def op_eq(fact: Any, value: Any) -> bool:
    """Equal: same JSON scalar type and exact value. Strings are case-sensitive, no trimming."""
    return strict_equal(fact, value)


def op_neq(fact: Any, value: Any) -> bool:
    """Not equal: same JSON scalar type and different value. False on missing/null or type mismatch."""
    tf = json_scalar_type(fact)
    if tf is None:
        return False
    tv = json_scalar_type(value)
    if tf != tv:
        return False
    return fact != value


def op_gt(fact: Any, value: Any) -> bool:
    if not (is_strict_int(fact) and is_strict_int(value)):
        return False
    return fact > value


def op_gte(fact: Any, value: Any) -> bool:
    if not (is_strict_int(fact) and is_strict_int(value)):
        return False
    return fact >= value


def op_lt(fact: Any, value: Any) -> bool:
    if not (is_strict_int(fact) and is_strict_int(value)):
        return False
    return fact < value


def op_lte(fact: Any, value: Any) -> bool:
    if not (is_strict_int(fact) and is_strict_int(value)):
        return False
    return fact <= value


def op_in(fact: Any, value: Any) -> bool:
    """True iff fact is a present scalar strictly equal to at least one element of value."""
    if json_scalar_type(fact) is None:
        return False
    if not isinstance(value, (list, tuple)):
        return False
    return any(strict_equal(fact, elem) for elem in value)


def op_not_in(fact: Any, value: Any) -> bool:
    """True iff fact is a present scalar strictly equal to none of the elements of value.

    False if fact is missing/null or non-scalar. True for empty list when fact is present.
    """
    if json_scalar_type(fact) is None:
        return False
    if not isinstance(value, (list, tuple)):
        return False
    return not any(strict_equal(fact, elem) for elem in value)


def op_contains_any(fact: Any, value: Any) -> bool:
    """Unicode NFC + lowercase substring match against a list of strings.

    False if fact is not a string or value is an empty list.
    An empty-string element matches any present string.
    """
    if not isinstance(fact, str):
        return False
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        return False
    fact_norm = _nfc_lower(fact)
    for elem in value:
        if isinstance(elem, str) and _nfc_lower(elem) in fact_norm:
            return True
    return False


def op_is_missing(fact: Any, value: Any = None) -> bool:
    """True iff fact is missing or null (None). Value is ignored. Empty string '' is present."""
    return fact is None


OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    "eq": op_eq,
    "neq": op_neq,
    "gt": op_gt,
    "gte": op_gte,
    "lt": op_lt,
    "lte": op_lte,
    "in": op_in,
    "not_in": op_not_in,
    "contains_any": op_contains_any,
    "is_missing": op_is_missing,
}


def apply_operator(op: str, fact: Any, value: Any = None) -> bool:
    """Apply a Rule Language operator safely. Always returns bool, never raises."""
    fn = OPERATORS.get(op)
    if fn is None:
        return False
    return bool(fn(fact, value))
