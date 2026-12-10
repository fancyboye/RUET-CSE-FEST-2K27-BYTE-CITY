"""Operator and strict-type unit tests (Rule Language §1.4)."""

from rules.evaluator import (
    MISSING,
    compare_values,
    evaluate_condition,
    evaluate_not,
    op_contains_any,
    op_eq,
    op_gt,
    op_gte,
    op_in,
    op_is_missing,
    op_lt,
    op_lte,
    op_neq,
    op_not_in,
)


def test_bool_is_not_number():
    assert op_eq(True, 1) is False
    assert op_eq(1, True) is False
    assert op_eq(False, 0) is False
    assert op_neq(True, 1) is False
    assert op_gt(True, 0) is False
    assert op_gte(True, 1) is False
    assert op_lt(False, 1) is False
    assert op_lte(False, 0) is False


def test_string_is_not_number():
    assert op_eq("7000", 7000) is False
    assert op_neq("7000", 7000) is False
    assert op_gt("7000", 100) is False


def test_missing_and_not_over_missing():
    facts = {}  # counterparty.is_new is missing
    leaf_neq = {"fact": "counterparty.is_new", "op": "neq", "value": True}
    assert evaluate_condition(leaf_neq, facts) is False
    assert evaluate_not(leaf_neq, facts) is True

    leaf_not_in = {"fact": "event.rail", "op": "not_in", "value": ["RTGS"]}
    assert evaluate_condition(leaf_not_in, facts) is False
    assert evaluate_not(leaf_not_in, facts) is True


def test_in_and_not_in_edge_cases():
    assert op_in("RTGS", []) is False
    assert op_not_in("RTGS", []) is True
    assert op_not_in(MISSING, []) is False
    assert op_not_in(None, []) is False
    # Different types in list never equal the fact
    assert op_in(True, [1, "true"]) is False
    assert op_not_in(True, [1, "true"]) is True
    assert op_in(1, [True, "1"]) is False


def test_contains_any_nfc_and_case():
    assert op_contains_any("CASH", ["cash"]) is True
    # NFD vs NFC normalization
    assert op_contains_any("cafe\u0301 bonus", ["CAFÉ"]) is True
    # Empty string element matches any present string
    assert op_contains_any("hello", [""]) is True
    assert op_contains_any("", [""]) is True
    # Empty list is False
    assert op_contains_any("hello", []) is False
    # Non-string fact is False
    assert op_contains_any(12345, ["123"]) is False
    assert op_contains_any(True, ["true"]) is False
    assert op_contains_any(MISSING, [""]) is False


def test_is_missing_operator():
    # Unknown keyword counts as missing -> True
    assert evaluate_condition(
        {"fact": "undefined.risk_score", "op": "is_missing", "value": None},
        {"undefined.risk_score": 99},
    ) is True
    # Empty string "" is present -> is_missing is False
    assert op_is_missing("") is False
    assert evaluate_condition(
        {"fact": "event.memo", "op": "is_missing", "value": None},
        {},
        event={"memo": ""},
    ) is False
    # None is missing -> True
    assert op_is_missing(None) is True


def test_large_integers_exceeding_32_bits():
    big = 10**15
    assert compare_values(big + 1, "gt", big) is True
    assert compare_values(big, "eq", 10**15) is True
    assert compare_values(-big, "lt", 0) is True
