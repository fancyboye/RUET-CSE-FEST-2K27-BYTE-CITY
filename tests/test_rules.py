"""Tests for operators, evaluator, and (later) compiler."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import patch

from app.models.schemas import (
    CompilationError,
    CompiledRule,
    CompiledRuleset,
    RuleOutcome,
)
from app.rule_engine import compiler
from app.rule_engine.compiler import (
    clear_cache,
    compile_ruleset,
    fallback_parse_rule,
    validate_compiled_payload,
    validate_condition,
)
from app.rule_engine.evaluator import combine_matches, eval_condition, evaluate
from app.rule_engine.operators import apply_operator


class DictResolver:
    """Simple FactResolverProtocol stub for unit-testing the evaluator."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def get(self, keyword: str) -> Any:
        return self._data.get(keyword)


def make_hand_compiled_r2() -> CompiledRuleset:
    """Hand-compiled R-ATO-02 and R-ATO-03 from Rule Language §1.7."""
    return CompiledRuleset.from_dict(
        {
            "version": "R-2",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-ATO-02",
                    "priority": 10,
                    "enabled": True,
                    "when": {
                        "all": [
                            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                            {"fact": "counterparty.is_new", "op": "eq", "value": True},
                            {
                                "any": [
                                    {"fact": "event.amount", "op": "gte", "value": 50000},
                                    {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                                ]
                            },
                        ]
                    },
                    "then": {
                        "decision": "DECLINE",
                        "reason": "ACCOUNT_TAKEOVER",
                        "freeze": True,
                    },
                    "stop": True,
                },
                {
                    "id": "R-ATO-03",
                    "priority": 20,
                    "enabled": True,
                    "when": {
                        "all": [
                            {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                        ]
                    },
                    "then": {
                        "decision": "HOLD",
                        "reason": "ACCOUNT_TAKEOVER",
                    },
                    "stop": False,
                },
            ],
        }
    )


class TestOperators(unittest.TestCase):
    def test_missing_fact_false_for_all_except_is_missing(self) -> None:
        for op, val in [
            ("eq", 1),
            ("eq", None),
            ("neq", 1),
            ("neq", None),
            ("gt", 0),
            ("gte", 0),
            ("lt", 0),
            ("lte", 0),
            ("in", [1, 2]),
            ("in", []),
            ("not_in", [1, 2]),
            ("not_in", []),
            ("contains_any", ["abc"]),
            ("contains_any", [""]),
        ]:
            with self.subTest(op=op, val=val):
                self.assertFalse(apply_operator(op, None, val))

        self.assertTrue(apply_operator("is_missing", None, None))
        self.assertTrue(apply_operator("is_missing", None, "ignored"))

    def test_not_flips_missing_and_type_mismatch_to_true(self) -> None:
        resolver = DictResolver({"counterparty.is_new": True})
        # Missing fact -> leaf is False -> not(...) is True
        self.assertTrue(
            eval_condition(
                {"not": {"fact": "f.mins_since_sim_swap", "op": "neq", "value": 10}},
                resolver,
            )
        )
        # Type mismatch (bool vs int) -> leaf is False -> not(...) is True
        self.assertTrue(
            eval_condition(
                {"not": {"fact": "counterparty.is_new", "op": "eq", "value": 1}},
                resolver,
            )
        )

    def test_strict_types_booleans_are_not_numbers(self) -> None:
        self.assertFalse(apply_operator("eq", True, 1))
        self.assertFalse(apply_operator("eq", False, 0))
        self.assertFalse(apply_operator("eq", 1, True))
        self.assertFalse(apply_operator("neq", True, 1))
        self.assertFalse(apply_operator("neq", True, 2))
        self.assertFalse(apply_operator("gt", True, 0))
        self.assertFalse(apply_operator("gte", True, 1))
        self.assertFalse(apply_operator("lt", False, 1))
        self.assertFalse(apply_operator("lte", False, 0))
        self.assertFalse(apply_operator("gt", 2, True))
        self.assertTrue(apply_operator("eq", True, True))
        self.assertTrue(apply_operator("neq", True, False))

    def test_string_equality_exact(self) -> None:
        self.assertTrue(apply_operator("eq", "Cash", "Cash"))
        self.assertFalse(apply_operator("eq", "Cash", "cash"))
        self.assertFalse(apply_operator("eq", "Cash ", "Cash"))
        self.assertTrue(apply_operator("neq", "Cash", "cash"))
        # Empty string is present
        self.assertFalse(apply_operator("is_missing", "", None))
        self.assertTrue(apply_operator("eq", "", ""))

    def test_large_integers_exceeding_32_bits(self) -> None:
        big1 = 10_000_000_000_000
        big2 = 10_000_000_000_001
        self.assertTrue(apply_operator("lt", big1, big2))
        self.assertTrue(apply_operator("lte", big1, big1))
        self.assertTrue(apply_operator("gt", big2, big1))
        self.assertTrue(apply_operator("gte", big2, big2))
        self.assertTrue(apply_operator("eq", big1, 10_000_000_000_000))

    def test_in_and_not_in_strict_types_and_empty_array(self) -> None:
        self.assertFalse(apply_operator("in", True, [1, "true"]))
        self.assertTrue(apply_operator("not_in", True, [1, "true"]))
        self.assertFalse(apply_operator("in", 1, [True, "1"]))
        self.assertTrue(apply_operator("not_in", 1, [True, "1"]))
        self.assertTrue(apply_operator("in", "BD", ["BD", "US"]))
        self.assertFalse(apply_operator("not_in", "BD", ["BD", "US"]))
        self.assertFalse(apply_operator("in", "BD", []))
        self.assertTrue(apply_operator("not_in", "BD", []))
        self.assertFalse(apply_operator("not_in", None, []))

    def test_contains_any_nfc_case_and_empty(self) -> None:
        # Case-insensitive substring
        self.assertTrue(apply_operator("contains_any", "Invest Bonus", ["BONUS", "gift"]))
        self.assertFalse(apply_operator("contains_any", "salary", ["bonus", "gift"]))
        # Empty list is always False
        self.assertFalse(apply_operator("contains_any", "anything", []))
        # Empty-string element matches any present string (including "")
        self.assertTrue(apply_operator("contains_any", "anything", [""]))
        self.assertTrue(apply_operator("contains_any", "", [""]))
        # Non-string fact is False even with [""]
        self.assertFalse(apply_operator("contains_any", 123, [""]))
        self.assertFalse(apply_operator("contains_any", True, [""]))
        self.assertFalse(apply_operator("contains_any", None, [""]))
        # Unicode NFC normalization: NFD "Cafe\u0301" vs NFC "caf\u00e9"
        nfd = "Cafe\u0301 Dhaka"
        nfc = "CAF\u00c9"
        self.assertTrue(apply_operator("contains_any", nfd, [nfc]))
        # Bangla decomposed vs composed (ড়: U+09A1 + U+09BC vs U+09DC)
        self.assertTrue(
            apply_operator("contains_any", "বা\u09a1\u09bcি ভাড়া", ["বা\u09dcি"])
        )


class TestEvaluator(unittest.TestCase):
    def test_empty_all_and_any(self) -> None:
        resolver = DictResolver({})
        self.assertTrue(eval_condition({"all": []}, resolver))
        self.assertFalse(eval_condition({"any": []}, resolver))

    def test_hand_compiled_r2_night0_seq6_matches_r_ato_03(self) -> None:
        ruleset = make_hand_compiled_r2()
        # Night 0 seq 6 facts: amount=15000, mins_since_sim_swap=15,
        # counterparty.is_new=True, out_count_10m=0, failed_logins_45m=2
        resolver = DictResolver(
            {
                "event.amount": 15000,
                "f.mins_since_sim_swap": 15,
                "counterparty.is_new": True,
                "f.out_count_10m": 0,
                "f.failed_logins_45m": 2,
            }
        )
        res = evaluate(ruleset, resolver)
        self.assertEqual(res.decision, "HOLD")
        self.assertEqual(res.reason_codes, ["ACCOUNT_TAKEOVER"])
        self.assertEqual(res.matched_rules, ["R-ATO-03"])
        self.assertFalse(res.freeze_requested)
        # event.amount must NOT appear in facts; all 4 non-event facts must appear
        self.assertEqual(
            res.facts,
            {
                "f.mins_since_sim_swap": 15,
                "counterparty.is_new": True,
                "f.out_count_10m": 0,
                "f.failed_logins_45m": 2,
            },
        )

    def test_hand_compiled_r2_stop_rule_halts_and_requests_freeze(self) -> None:
        ruleset = make_hand_compiled_r2()
        resolver = DictResolver(
            {
                "event.amount": 50000,
                "f.mins_since_sim_swap": 60,
                "counterparty.is_new": True,
                "f.out_count_10m": 0,
                "f.failed_logins_45m": 3,
            }
        )
        res = evaluate(ruleset, resolver)
        self.assertEqual(res.decision, "DECLINE")
        self.assertEqual(res.reason_codes, ["ACCOUNT_TAKEOVER"])
        # R-ATO-02 has stop=True, so R-ATO-03 must NOT be evaluated/matched
        self.assertEqual(res.matched_rules, ["R-ATO-02"])
        self.assertTrue(res.freeze_requested)
        # Facts must still include f.failed_logins_45m from enabled R-ATO-03
        self.assertIn("f.failed_logins_45m", res.facts)
        self.assertEqual(res.facts["f.failed_logins_45m"], 3)

    def test_default_when_no_rule_matches(self) -> None:
        ruleset = make_hand_compiled_r2()
        resolver = DictResolver(
            {
                "event.amount": 5000,
                "f.mins_since_sim_swap": None,
                "counterparty.is_new": False,
                "f.out_count_10m": 0,
                "f.failed_logins_45m": 0,
            }
        )
        res = evaluate(ruleset, resolver)
        self.assertEqual(res.decision, "APPROVE")
        self.assertEqual(res.reason_codes, ["NONE"])
        self.assertEqual(res.matched_rules, [])
        self.assertFalse(res.freeze_requested)
        self.assertIsNone(res.facts["f.mins_since_sim_swap"])

    def test_priority_and_codepoint_id_order_and_disabled_skipped(self) -> None:
        ruleset = CompiledRuleset.from_dict(
            {
                "version": "T-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-b",
                        "priority": 10,
                        "enabled": True,
                        "when": {"all": []},
                        "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
                        "stop": False,
                    },
                    {
                        "id": "R-A",
                        "priority": 10,
                        "enabled": True,
                        "when": {"all": []},
                        "then": {"decision": "HOLD", "reason": "CARD_TESTING"},
                        "stop": False,
                    },
                    {
                        "id": "R-disabled",
                        "priority": 1,
                        "enabled": False,
                        "when": {
                            "fact": "f.out_count_10m",
                            "op": "gte",
                            "value": 0,
                        },
                        "then": {
                            "decision": "DECLINE",
                            "reason": "ACCOUNT_TAKEOVER",
                            "freeze": True,
                        },
                        "stop": True,
                    },
                ],
            }
        )
        res = evaluate(ruleset, DictResolver({"f.out_count_10m": 5}))
        # 'R-A' < 'R-b' in ASCII/Unicode code-point order
        self.assertEqual(res.matched_rules, ["R-A", "R-b"])
        self.assertEqual(res.decision, "HOLD")
        self.assertEqual(res.reason_codes, ["CARD_TESTING", "MULE_ACTIVITY"])
        self.assertFalse(res.freeze_requested)
        # Disabled rule's fact must NOT be in facts
        self.assertEqual(res.facts, {})

    def test_combine_matches_severity_and_dedup(self) -> None:
        r_approve = CompiledRule(
            id="R-1",
            priority=1,
            when={"all": []},
            then=RuleOutcome("APPROVE", "NONE", freeze=False),
            stop=False,
        )
        r_hold = CompiledRule(
            id="R-2",
            priority=2,
            when={"all": []},
            then=RuleOutcome("HOLD", "MULE_ACTIVITY", freeze=False),
            stop=False,
        )
        r_decline = CompiledRule(
            id="R-3",
            priority=3,
            when={"all": []},
            then=RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=True),
            stop=False,
        )
        decision, reasons = combine_matches(
            [r_approve, r_hold, r_decline],
            RuleOutcome("APPROVE", "NONE"),
        )
        self.assertEqual(decision, "DECLINE")
        self.assertEqual(reasons, ["MULE_ACTIVITY"])

    def test_freeze_only_on_decline(self) -> None:
        ruleset = CompiledRuleset(
            version="F-1",
            default=RuleOutcome("APPROVE", "NONE"),
            rules=[
                CompiledRule(
                    id="R-hold",
                    priority=10,
                    when={"all": []},
                    then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=True),
                    stop=False,
                )
            ],
        )
        res = evaluate(ruleset, DictResolver({}))
        self.assertEqual(res.decision, "HOLD")
        self.assertFalse(res.freeze_requested)


class TestCompiler(unittest.TestCase):
    def setUp(self) -> None:
        clear_cache()

    def tearDown(self) -> None:
        clear_cache()

    def test_fallback_parses_r1_and_r2_examples_from_spec(self) -> None:
        r_ato_02_r1 = (
            "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer "
            "to a payee they have never paid before, and on top of both of those either the "
            "amount is 50000 Taka or more or the account has already sent 1 or more outgoing "
            "payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 "
            "minutes before this one, then decline it as an account takeover, freeze the "
            "account, and don't check any further rules."
        )
        r_ato_02_r2 = (
            "Decline it as an account takeover and freeze the account when three things come "
            "together: the customer's latest SIM swap was 60 minutes ago or less, it's a "
            "transfer to a payee this customer has never paid before, and either the amount "
            "is at least 50000 Taka or this account already made at least 1 outgoing payment "
            "(a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before "
            "this one. Once that matches, don't check any further rules."
        )
        r_ato_03_r2 = (
            "If the customer has failed to log in 2 or more times in the 45 minutes before "
            "this event, and their SIM was swapped 60 minutes ago or less, hold it for the "
            "analysts as an account takeover, and keep checking the rest."
        )

        expected_ato_02 = {
            "when": {
                "all": [
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                    {
                        "any": [
                            {"fact": "event.amount", "op": "gte", "value": 50000},
                            {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                        ]
                    },
                ]
            },
            "then": {
                "decision": "DECLINE",
                "reason": "ACCOUNT_TAKEOVER",
                "freeze": True,
            },
            "stop": True,
        }
        expected_ato_03 = {
            "when": {
                "all": [
                    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                ]
            },
            "then": {
                "decision": "HOLD",
                "reason": "ACCOUNT_TAKEOVER",
                "freeze": False,
            },
            "stop": False,
        }

        self.assertEqual(fallback_parse_rule(r_ato_02_r1), expected_ato_02)
        self.assertEqual(fallback_parse_rule(r_ato_02_r2), expected_ato_02)
        self.assertEqual(fallback_parse_rule(r_ato_03_r2), expected_ato_03)

    def test_compile_ruleset_uses_llm_caches_skips_disabled_and_sorts(self) -> None:
        calls: list[str] = []

        def fake_llm(prompt: str) -> str:
            calls.append(prompt)
            if "failed to log in" in prompt:
                return json.dumps(
                    {
                        "when": {
                            "fact": "f.failed_logins_45m",
                            "op": "gte",
                            "value": 2,
                        },
                        "then": {
                            "decision": "HOLD",
                            "reason": "ACCOUNT_TAKEOVER",
                            "freeze": False,
                        },
                        "stop": False,
                    }
                )
            return json.dumps(
                {
                    "when": {
                        "all": [
                            {"fact": "event.amount", "op": "gte", "value": 50000},
                            {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                        ]
                    },
                    "then": {
                        "decision": "DECLINE",
                        "reason": "MULE_ACTIVITY",
                        "freeze": True,
                    },
                    "stop": True,
                }
            )

        raw_ruleset = {
            "version": "R-test",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-20",
                    "priority": 20,
                    "enabled": True,
                    "text": "If the customer has failed to log in 2 or more times in the 45 minutes before this event, hold it as an account takeover, and keep checking the rest.",
                },
                {
                    "id": "R-10",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 50000 Taka or more, and the account has sent 1 or more outgoing payments in the 10 minutes before this one, decline it as mule activity, freeze the account, and don't check any further rules.",
                },
                {
                    "id": "R-disabled",
                    "priority": 1,
                    "enabled": False,
                    "text": "This disabled rule should never be compiled or called.",
                },
            ],
        }

        with patch.object(compiler, "call_llm", side_effect=fake_llm):
            compiled1 = compile_ruleset(raw_ruleset)
            self.assertEqual(len(calls), 2)
            self.assertEqual([r.id for r in compiled1.rules], ["R-10", "R-20"])
            # fact_names excludes event.amount and disabled rules
            self.assertEqual(
                compiled1.fact_names,
                ["f.out_count_10m", "f.failed_logins_45m"],
            )

            # Second compile with same texts must hit cache (0 additional LLM calls)
            compiled2 = compile_ruleset(raw_ruleset)
            self.assertEqual(len(calls), 2)
            self.assertEqual([r.id for r in compiled2.rules], ["R-10", "R-20"])

    def test_unknown_concept_compiles_to_missing_fact_and_does_not_raise(self) -> None:
        raw_ruleset = {
            "version": "R-unk",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-U1",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the customer's risk score is 80 or more, hold it as an account takeover, and keep checking the rest.",
                }
            ],
        }
        with patch.object(compiler, "call_llm", side_effect=RuntimeError("no key")):
            compiled = compile_ruleset(raw_ruleset)
        self.assertEqual(len(compiled.rules), 1)
        leaf = compiled.rules[0].when
        self.assertTrue(leaf["fact"].startswith("unknown."))
        self.assertEqual(leaf["op"], "gte")
        self.assertEqual(leaf["value"], 80)

    def test_validator_rejects_bad_operator_type_keyword_and_deep_nesting(self) -> None:
        # Bad operator
        with self.assertRaises(ValueError):
            validate_condition({"fact": "event.amount", "op": "regex", "value": ".*"})
        # Bool for gt (strict int required)
        with self.assertRaises(ValueError):
            validate_condition({"fact": "event.amount", "op": "gt", "value": True})
        # Non-list for in
        with self.assertRaises(ValueError):
            validate_condition({"fact": "event.rail", "op": "in", "value": "NPSB"})
        # Non-string element for contains_any
        with self.assertRaises(ValueError):
            validate_condition({"fact": "event.memo", "op": "contains_any", "value": [123]})
        # Bare malformed fact keyword
        with self.assertRaises(ValueError):
            validate_condition({"fact": "amount", "op": "gte", "value": 100})
        # Nesting depth 5 allowed, depth 6 rejected
        node: dict[str, Any] = {"fact": "event.amount", "op": "gte", "value": 1}
        for _ in range(5):
            node = {"not": node}
        validate_condition(node)  # depth 5 -> OK
        with self.assertRaises(ValueError):
            validate_condition({"not": node})  # depth 6 -> rejected

        # Invalid decision
        with self.assertRaises(ValueError):
            validate_compiled_payload(
                {
                    "when": {"all": []},
                    "then": {"decision": "BLOCK", "reason": "NONE", "freeze": False},
                    "stop": True,
                }
            )

    def test_compilation_error_when_both_llm_and_fallback_fail(self) -> None:
        bad_ruleset = {
            "version": "R-bad",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-bad-1",
                    "priority": 10,
                    "enabled": True,
                    "text": "gibberish without any valid rule structure",
                }
            ],
        }
        with patch.object(compiler, "call_llm", side_effect=RuntimeError("boom")):
            with self.assertRaises(CompilationError):
                compile_ruleset(bad_ruleset)

    def test_llm_validation_retry_and_curly_apostrophe(self) -> None:
        calls = 0

        def flaky_llm(prompt: str) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                return json.dumps(
                    {
                        "when": {"fact": "event.amount", "op": "bogus_op", "value": 500},
                        "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
                        "stop": False,
                    }
                )
            return json.dumps(
                {
                    "when": {"fact": "event.amount", "op": "gte", "value": 500},
                    "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                    "stop": False,
                }
            )

        raw_ruleset = {
            "version": "R-retry",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-1",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 500 Taka or more, decline it as card testing, freeze the account, and don’t check any further rules.",
                }
            ],
        }
        with patch.object(compiler, "call_llm", side_effect=flaky_llm):
            compiled = compile_ruleset(raw_ruleset)

        self.assertEqual(calls, 2)
        rule = compiled.rules[0]
        # Deterministic regex overrides LLM outcome/stop (including curly apostrophe)
        self.assertEqual(rule.then.decision, "DECLINE")
        self.assertEqual(rule.then.reason, "CARD_TESTING")
        self.assertTrue(rule.then.freeze)
        self.assertTrue(rule.stop)

    def test_quoted_outcome_words_do_not_corrupt_decision(self) -> None:
        rule_text = (
            'If the memo contains any of these, ignoring case: '
            '"decline", "hold", "account takeover", "freeze the account", '
            'then approve it with no fraud reason, and keep checking the rest.'
        )

        def fake_llm(prompt: str, timeout: float = 4.5) -> str:
            return json.dumps(
                {
                    "when": {
                        "fact": "event.memo",
                        "op": "contains_any",
                        "value": ["decline", "hold", "account takeover", "freeze the account"],
                    },
                    "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                    "stop": False,
                }
            )

        raw_ruleset = {
            "version": "R-quoted",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [{"id": "R-Q1", "priority": 10, "enabled": True, "text": rule_text}],
        }
        with patch.object(compiler, "call_llm", side_effect=fake_llm):
            compiled = compile_ruleset(raw_ruleset)

        rule = compiled.rules[0]
        self.assertEqual(rule.then.decision, "APPROVE")
        self.assertEqual(rule.then.reason, "NONE")
        self.assertFalse(rule.then.freeze)
        self.assertFalse(rule.stop)

    def test_retry_skipped_when_budget_below_1_5s(self) -> None:
        seen_timeouts: list[float] = []

        def failing_llm(prompt: str, timeout: float = 4.5) -> str:
            seen_timeouts.append(timeout)
            return json.dumps(
                {
                    "when": {"fact": "event.amount", "op": "bogus_op", "value": 10},
                    "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
                    "stop": False,
                }
            )

        raw_ruleset = {
            "version": "R-tight",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-1",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 100 Taka or more, hold it as card testing, and keep checking the rest.",
                }
            ],
        }
        with patch.object(compiler, "call_llm", side_effect=failing_llm):
            compiled = compile_ruleset(raw_ruleset, budget_seconds=1.0)

        # Only 1 LLM attempt because < 1.5s remained; fallback parser succeeds
        self.assertEqual(len(seen_timeouts), 1)
        self.assertLessEqual(seen_timeouts[0], 1.0)
        self.assertEqual(compiled.rules[0].then.decision, "HOLD")

    def test_gemini_schema_rejection_falls_back_to_plain_json(self) -> None:
        from unittest.mock import MagicMock

        fake_formats: list[dict[str, Any]] = []

        class FakeInteraction:
            output_text = json.dumps(
                {
                    "when": {"all": []},
                    "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                    "stop": False,
                }
            )

        def fake_create(**kwargs: Any) -> FakeInteraction:
            rf = kwargs["response_format"]
            fake_formats.append(rf)
            if "schema" in rf:
                raise RuntimeError("400 INVALID_ARGUMENT: recursive $ref not supported")
            return FakeInteraction()

        fake_client = MagicMock()
        fake_client.interactions.create.side_effect = fake_create

        with (
            patch.dict(
                __import__("os").environ,
                {"GEMINI_API_KEY": "test-key", "LLM_PROVIDER": "gemini"},
                clear=False,
            ),
            patch("google.genai.Client", return_value=fake_client),
        ):
            raw = compiler.call_llm("test prompt", json_schema=compiler.RULE_JSON_SCHEMA, timeout=4.0)

        self.assertEqual(len(fake_formats), 2)
        self.assertIn("schema", fake_formats[0])
        self.assertNotIn("schema", fake_formats[1])
        self.assertEqual(json.loads(raw)["then"]["decision"], "APPROVE")

    @unittest.skipUnless(
        __import__("os").environ.get("GEMINI_API_KEY"),
        "GEMINI_API_KEY not set",
    )
    def test_night0_live_compile_with_gemini(self) -> None:
        import time
        from pathlib import Path

        night0_path = Path(__file__).resolve().parent / "fixtures" / "Night_Watch_Night_0.json"
        night0 = json.loads(night0_path.read_text(encoding="utf-8"))
        r1 = night0["deliveries"][0]["event"]["config"]["rules"]
        r2 = night0["deliveries"][4]["event"]["rules"]

        t0 = time.monotonic()
        c1 = compile_ruleset(r1)
        self.assertLess(time.monotonic() - t0, 6.5)
        self.assertEqual([r.id for r in c1.rules], ["R-ATO-02"])

        t0 = time.monotonic()
        c2 = compile_ruleset(r2)
        self.assertLess(time.monotonic() - t0, 6.5)
        self.assertEqual([r.id for r in c2.rules], ["R-ATO-02", "R-ATO-03"])
        self.assertEqual(
            set(c2.fact_names),
            {
                "counterparty.is_new",
                "f.failed_logins_45m",
                "f.mins_since_sim_swap",
                "f.out_count_10m",
            },
        )


if __name__ == "__main__":
    unittest.main()
