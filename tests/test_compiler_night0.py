"""Compiler tests: Night 0 live LLM compile test + mocked offline unit tests."""

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from rules.compiler import (
    CompilationError,
    clear_compiler_cache,
    compile_rule,
    compile_ruleset,
    extract_decision,
    extract_freeze_flag,
    extract_reason,
    extract_stop_flag,
    get_read_facts,
)

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "specs" / "Night_Watch_Night_0.json"


def _canonical_condition(cond: dict) -> tuple:
    """Normalize a condition tree for order-insensitive comparison inside all/any."""
    if "all" in cond:
        children = sorted((_canonical_condition(c) for c in cond["all"]), key=str)
        return ("all", tuple(children))
    if "any" in cond:
        children = sorted((_canonical_condition(c) for c in cond["any"]), key=str)
        return ("any", tuple(children))
    if "not" in cond:
        return ("not", _canonical_condition(cond["not"]))
    val = cond.get("value")
    val_key = tuple(val) if isinstance(val, list) else val
    return ("leaf", cond.get("fact"), cond.get("op"), type(val).__name__, val_key)


EXPECTED_R_ATO_02_WHEN = {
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
}

EXPECTED_R_ATO_03_WHEN = {
    "all": [
        {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
    ]
}


@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set")
def test_night0_live_compile():
    clear_compiler_cache()
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    r1_ruleset = night0["deliveries"][0]["event"]["config"]["rules"]
    r2_ruleset = night0["deliveries"][4]["event"]["rules"]

    t0 = time.monotonic()
    c1 = compile_ruleset(r1_ruleset)
    t1 = time.monotonic() - t0
    assert t1 < 6.5

    t0 = time.monotonic()
    c2 = compile_ruleset(r2_ruleset)
    t2 = time.monotonic() - t0
    assert t2 < 6.5

    r1_ato_02 = c1["rules"][0]
    r2_ato_02 = c2["rules"][0]
    r2_ato_03 = c2["rules"][1]

    assert _canonical_condition(r1_ato_02["when"]) == _canonical_condition(EXPECTED_R_ATO_02_WHEN)
    assert _canonical_condition(r2_ato_02["when"]) == _canonical_condition(EXPECTED_R_ATO_02_WHEN)
    assert r1_ato_02["then"] == {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True}
    assert r2_ato_02["then"] == {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True}
    assert r1_ato_02["stop"] is True
    assert r2_ato_02["stop"] is True

    assert _canonical_condition(r2_ato_03["when"]) == _canonical_condition(EXPECTED_R_ATO_03_WHEN)
    assert r2_ato_03["then"] == {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False}
    assert r2_ato_03["stop"] is False

    assert get_read_facts(c2) == [
        "counterparty.is_new",
        "f.failed_logins_45m",
        "f.mins_since_sim_swap",
        "f.out_count_10m",
    ]


# ---------------------------------------------------------------------------
# Offline mocked unit tests
# ---------------------------------------------------------------------------
def test_regex_outcome_extractors():
    t1 = "If amount is 100 or more, decline it as an account takeover, freeze the account, and don’t check any further rules."
    assert extract_decision(t1) == "DECLINE"
    assert extract_reason(t1) == "ACCOUNT_TAKEOVER"
    assert extract_freeze_flag(t1) is True
    assert extract_stop_flag(t1) is True

    t2 = "If failed logins is 2 or more, hold it for the analysts as card testing, and keep checking the rest."
    assert extract_decision(t2) == "HOLD"
    assert extract_reason(t2) == "CARD_TESTING"
    assert extract_freeze_flag(t2) is False
    assert extract_stop_flag(t2) is False


def test_validation_retry_and_cache():
    clear_compiler_cache()
    calls = 0

    def fake_llm(system_prompt: str, user_prompt: str, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Invalid operator on first attempt -> triggers retry
            return {
                "when": {"fact": "event.amount", "op": "bogus_op", "value": 500},
                "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
                "stop": False,
            }
        return {
            "when": {"fact": "event.amount", "op": "gte", "value": 500},
            "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
            "stop": False,
        }

    rule = {
        "id": "R-1",
        "priority": 10,
        "enabled": True,
        "text": "If the amount is 500 or more, hold it as card testing, and keep checking the rest.",
    }
    with patch("rules.llm_client.call_gemini_rule_parser", side_effect=fake_llm):
        compiled1 = compile_rule(rule)
        compiled2 = compile_rule(rule)  # Should hit cache!

    assert calls == 2  # 1 failed + 1 retry; second compile_rule hit cache
    assert compiled1 == compiled2
    assert compiled1["when"] == {"fact": "event.amount", "op": "gte", "value": 500}


def test_disabled_rule_skipped_and_unknown_fact_passthrough():
    clear_compiler_cache()

    def fake_llm(system_prompt: str, user_prompt: str, **kwargs):
        return {
            "when": {
                "all": [
                    {"fact": "undefined.risk_score", "op": "gte", "value": 80},
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                ]
            },
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": True,
        }

    ruleset = {
        "version": "R-TEST",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-OFF",
                "priority": 5,
                "enabled": False,
                "text": "This disabled rule has no valid outcome words at all!",
            },
            {
                "id": "R-ON",
                "priority": 10,
                "enabled": True,
                "text": "If risk score is 80 or more and SIM swap was 60 minutes ago or less, decline it as an account takeover, and don't check any further rules.",
            },
        ],
    }

    with patch("rules.llm_client.call_gemini_rule_parser", side_effect=fake_llm):
        compiled = compile_ruleset(ruleset)

    assert len(compiled["rules"]) == 2
    assert compiled["rules"][0] == {"id": "R-OFF", "priority": 5, "enabled": False}
    assert compiled["read_facts"] == ["f.mins_since_sim_swap"]


def test_compilation_error_after_retry():
    clear_compiler_cache()

    def always_bad(system_prompt: str, user_prompt: str, **kwargs):
        return {"when": {"fact": "event.amount", "op": "bad_op", "value": 10}, "then": {}, "stop": False}

    ruleset = {
        "version": "R-BAD",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-1",
                "priority": 10,
                "enabled": True,
                "text": "If amount is 10 or more, hold it as card testing, and keep checking the rest.",
            }
        ],
    }
    with patch("rules.llm_client.call_gemini_rule_parser", side_effect=always_bad):
        with pytest.raises(CompilationError):
            compile_ruleset(ruleset)
