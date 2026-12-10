"""Rule evaluator unit tests and Night 0 seq 6 evaluation test."""

import json
from pathlib import Path

from rules.evaluator import build_explanation, evaluate_condition, evaluate_rules

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "specs" / "Night_Watch_Night_0.json"


def _compiled_r2_ruleset() -> dict:
    return {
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
                    "freeze": False,
                },
                "stop": False,
            },
        ],
    }


def test_night0_seq6_evaluation():
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    seq6_event = night0["deliveries"][5]["event"]
    facts = {
        "f.mins_since_sim_swap": 15,
        "counterparty.is_new": True,
        "f.out_count_10m": 0,
        "f.failed_logins_45m": 2,
    }
    res = evaluate_rules(seq6_event, facts, _compiled_r2_ruleset())
    assert res["decision"] == "HOLD"
    assert res["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert res["matched_rules"] == ["R-ATO-03"]
    assert res["freeze"] is False

    expl = build_explanation(res, facts)
    assert expl == (
        "HOLD by R-ATO-03 (ACCOUNT_TAKEOVER); "
        "facts: f.mins_since_sim_swap=15, counterparty.is_new=true, "
        "f.out_count_10m=0, f.failed_logins_45m=2."
    )


def test_priority_and_id_tiebreak_and_disabled_skipped():
    ruleset = {
        "version": "T-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-B",
                "priority": 10,
                "enabled": True,
                "when": {"all": []},
                "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": False,
            },
            {
                "id": "R-A",
                "priority": 10,
                "enabled": True,
                "when": {"all": []},
                "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
                "stop": False,
            },
            {
                "id": "R-DISABLED",
                "priority": 1,
                "enabled": False,
                "when": {"all": []},
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": True,
            },
        ],
    }
    res = evaluate_rules({}, {}, ruleset)
    assert res["matched_rules"] == ["R-A", "R-B"]
    assert res["reason_codes"] == ["CARD_TESTING", "MULE_ACTIVITY"]


def test_stop_flag_behaviour():
    ruleset = {
        "version": "T-2",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-1",
                "priority": 10,
                "enabled": True,
                "when": {"fact": "event.amount", "op": "gte", "value": 1000},
                "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
                "stop": True,
            },
            {
                "id": "R-2",
                "priority": 20,
                "enabled": True,
                "when": {"all": []},
                "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
                "stop": False,
            },
        ],
    }
    # When R-1 matches, stop=True halts R-2
    res_match = evaluate_rules({"amount": 2000}, {}, ruleset)
    assert res_match["matched_rules"] == ["R-1"]
    assert res_match["decision"] == "HOLD"

    # When R-1 does not match, stop=True has no effect and R-2 runs
    res_nomatch = evaluate_rules({"amount": 500}, {}, ruleset)
    assert res_nomatch["matched_rules"] == ["R-2"]
    assert res_nomatch["decision"] == "DECLINE"
    assert res_nomatch["freeze"] is True


def test_default_when_nothing_matches():
    ruleset = {
        "version": "T-3",
        "default": {"decision": "HOLD", "reason": "NONE"},
        "rules": [
            {
                "id": "R-1",
                "priority": 10,
                "enabled": True,
                "when": {"any": []},
                "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": True},
                "stop": True,
            }
        ],
    }
    res = evaluate_rules({}, {}, ruleset)
    assert res["decision"] == "HOLD"
    assert res["reason_codes"] == ["NONE"]
    assert res["matched_rules"] == []
    assert res["freeze"] is False


def test_empty_all_any_and_depth_5_nesting():
    assert evaluate_condition({"all": []}, {}) is True
    assert evaluate_condition({"any": []}, {}) is False

    # Depth 6 total (5 levels of nesting above leaf)
    deep_cond = {
        "all": [
            {
                "any": [
                    {
                        "not": {
                            "all": [
                                {
                                    "any": [
                                        {"fact": "event.amount", "op": "lt", "value": 10}
                                    ]
                                }
                            ]
                        }
                    }
                ]
            }
        ]
    }
    assert evaluate_condition(deep_cond, {}, event={"amount": 100}) is True
    assert evaluate_condition(deep_cond, {}, event={"amount": 5}) is False


def test_event_path_resolution():
    ev = {"memo": "", "customer": "not-a-dict", "rail": None}
    # Empty string is present
    assert evaluate_condition({"fact": "event.memo", "op": "eq", "value": ""}, {}, event=ev) is True
    # Null value is missing
    assert evaluate_condition({"fact": "event.rail", "op": "is_missing", "value": None}, {}, event=ev) is True
    # Non-dict intermediate is missing
    assert evaluate_condition(
        {"fact": "event.customer.segment", "op": "is_missing", "value": None}, {}, event=ev
    ) is True
    # Absent path is missing
    assert evaluate_condition(
        {"fact": "event.merchant.country", "op": "is_missing", "value": None}, {}, event=ev
    ) is True


def test_multi_match_combine_decisions_assumption():
    # ASSUMPTION: multi-match combine_decisions uses DECLINE > HOLD > APPROVE
    # and deduplicates reason_codes in evaluation order.
    ruleset = {
        "version": "T-MULTI",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-1",
                "priority": 10,
                "enabled": True,
                "when": {"all": []},
                "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": False,
            },
            {
                "id": "R-2",
                "priority": 20,
                "enabled": True,
                "when": {"all": []},
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": False,
            },
            {
                "id": "R-3",
                "priority": 30,
                "enabled": True,
                "when": {"all": []},
                "then": {"decision": "APPROVE", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": False,
            },
        ],
    }
    res = evaluate_rules({}, {}, ruleset)
    assert res["decision"] == "DECLINE"
    assert res["reason_codes"] == ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER"]
    assert res["matched_rules"] == ["R-1", "R-2", "R-3"]
    assert res["freeze"] is True
