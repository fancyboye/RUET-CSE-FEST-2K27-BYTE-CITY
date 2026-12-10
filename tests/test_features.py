"""Tests for FactResolver: event.<path>, built-in facts, windows, counts, and mins-since."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from app.event_processor.features import FEATURE_SPECS, FactResolver
from app.models.interfaces import SessionStateSnapshot
from app.rule_engine.compiler import clear_cache, compile_ruleset
from app.rule_engine.evaluator import evaluate
from tests.test_rules import make_hand_compiled_r2


def _customer(
    cid: str = "C-113",
    avg_monthly_out: int = 30000,
    home_geo: str = "Rajshahi",
) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 1460,
        "last_active_days": 1,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def _night0_seq6_event() -> dict[str, Any]:
    """Full money event from Problem Statement §7.8 (Night 0 seq 6)."""
    return {
        "session_id": "S-014",
        "seq": 6,
        "type": "TRANSFER",
        "ts": "2026-12-10T23:20:00+06:00",
        "received_at": "2026-12-10T23:20:03+06:00",
        "customer": _customer(),
        "account_id": "A-113",
        "amount": 15000,
        "rail": "NPSB",
        "device_id": "D-ff02",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": "X-771",
            "bank": "Eastern Bank",
            "name": "Rakib Traders",
            "first_seen": None,
        },
        "memo": "invest bonus",
    }


class TestNight0Seq6(unittest.TestCase):
    def test_night0_seq6_facts_and_end_to_end_eval(self) -> None:
        history = [
            {
                "session_id": "S-014",
                "seq": 2,
                "type": "SIM_SWAP",
                "ts": "2026-12-10T23:05:00+06:00",
                "customer": _customer(),
            },
            {
                "session_id": "S-014",
                "seq": 3,
                "type": "LOGIN",
                "ts": "2026-12-10T23:06:00+06:00",
                "customer": _customer(),
                "device_id": "D-ff02",
                "geo": "Dhaka",
                "success": False,
            },
            {
                "session_id": "S-014",
                "seq": 4,
                "type": "LOGIN",
                "ts": "2026-12-10T23:07:30+06:00",
                "customer": _customer(),
                "device_id": "D-ff02",
                "geo": "Dhaka",
                "success": False,
            },
        ]
        event = _night0_seq6_event()
        state = SessionStateSnapshot(balances={"A-113": 100000})
        resolver = FactResolver(event, history, state)

        self.assertEqual(resolver.get("f.mins_since_sim_swap"), 15)
        self.assertIs(resolver.get("counterparty.is_new"), True)
        self.assertEqual(resolver.get("f.out_count_10m"), 0)
        self.assertEqual(resolver.get("f.failed_logins_45m"), 2)

        # Built-in checks on the same event
        self.assertEqual(resolver.get("account.balance"), 100000)
        self.assertEqual(resolver.get("txn.hour"), 23)
        self.assertIs(resolver.get("txn.geo_is_home"), False)
        self.assertEqual(resolver.get("txn.amount_pct_of_monthly_avg"), 50)
        self.assertIsNone(resolver.get("counterparty.first_seen_days"))
        self.assertIs(resolver.get("counterparty.confirmed_fraud"), False)
        self.assertIsNone(resolver.get("counterparty.mins_since_beneficiary_add"))

        # End-to-end with hand-compiled R-2 ruleset
        res = evaluate(make_hand_compiled_r2(), resolver)
        self.assertEqual(res.decision, "HOLD")
        self.assertEqual(res.reason_codes, ["ACCOUNT_TAKEOVER"])
        self.assertEqual(res.matched_rules, ["R-ATO-03"])
        self.assertFalse(res.freeze_requested)
        self.assertEqual(
            res.facts,
            {
                "f.mins_since_sim_swap": 15,
                "counterparty.is_new": True,
                "f.out_count_10m": 0,
                "f.failed_logins_45m": 2,
            },
        )

    def test_night0_fixture_end_to_end(self) -> None:
        fixture = Path("tests/fixtures/Night_Watch_Night_0.json")
        self.assertTrue(fixture.exists(), "Night_Watch_Night_0.json fixture missing")
        data = json.loads(fixture.read_text(encoding="utf-8"))
        deliveries = data["deliveries"]

        # Sort valid events by seq (reordering the ooo wave [4, 3] -> 3, 4)
        events_by_seq: dict[int, dict[str, Any]] = {}
        expected_by_seq: dict[int, dict[str, Any]] = {}
        for d in deliveries:
            ev = d["event"]
            seq = ev["seq"]
            events_by_seq[seq] = ev
            expected_by_seq[seq] = d["body"]

        # Compile R-1 (seq 1 SESSION_START) and R-2 (seq 5 RULES_UPDATE)
        clear_cache()
        compiled_r1 = compile_ruleset(events_by_seq[1]["config"]["rules"])
        self.assertEqual([r.id for r in compiled_r1.rules], ["R-ATO-02"])

        compiled_r2 = compile_ruleset(events_by_seq[5]["rules"])
        self.assertEqual([r.id for r in compiled_r2.rules], ["R-ATO-02", "R-ATO-03"])

        # Replay history before seq 6 in seq order (1..5)
        history = [events_by_seq[s] for s in sorted(events_by_seq) if s < 6]
        balances = {
            a["account_id"]: a["balance"]
            for a in events_by_seq[1]["config"]["accounts"]
        }
        state = SessionStateSnapshot(balances=balances)

        resolver = FactResolver(events_by_seq[6], history, state)
        result = evaluate(compiled_r2, resolver)
        expected_seq6 = expected_by_seq[6]

        self.assertEqual(result.decision, expected_seq6["decision"])
        self.assertEqual(result.reason_codes, expected_seq6["reason_codes"])
        self.assertEqual(result.matched_rules, expected_seq6["matched_rules"])
        self.assertFalse(result.freeze_requested)
        self.assertEqual(result.facts, expected_seq6["facts"])


class TestEventFieldsAndBuiltins(unittest.TestCase):
    def test_event_paths_and_unknown_keywords(self) -> None:
        ev = _night0_seq6_event()
        ev["memo"] = ""  # empty string is present, NOT None
        resolver = FactResolver(ev, [], None)
        self.assertEqual(resolver.get("event.amount"), 15000)
        self.assertEqual(resolver.get("event.customer.segment"), "SALARIED")
        self.assertEqual(resolver.get("event.memo"), "")
        self.assertIsNone(resolver.get("event.merchant.category"))
        # Envelope fields not in keyword table -> None
        self.assertIsNone(resolver.get("event.received_at"))
        self.assertIsNone(resolver.get("event.seq"))
        # Unknown features / undefined windows -> None
        self.assertIsNone(resolver.get("f.failed_logins_10m"))
        self.assertIsNone(resolver.get("f.out_count_45m"))
        self.assertIsNone(resolver.get("f.risk_score"))

    def test_dhaka_timezone_midnight_conversion(self) -> None:
        # 2026-12-10T20:30:00+00:00 == 2026-12-11T02:30:00+06:00 (Dhaka)
        ev = _night0_seq6_event()
        ev["ts"] = "2026-12-10T20:30:00+00:00"
        ev["counterparty"]["first_seen"] = "2026-12-09"
        resolver = FactResolver(ev, [], None)
        self.assertEqual(resolver.get("txn.hour"), 2)
        # 2026-12-11 minus 2026-12-09 == 2 days in Dhaka calendar
        self.assertEqual(resolver.get("counterparty.first_seen_days"), 2)
        self.assertIs(resolver.get("counterparty.is_new"), False)

    def test_amount_pct_zero_avg_and_floor(self) -> None:
        ev = _night0_seq6_event()
        ev["amount"] = 100
        ev["customer"] = _customer(avg_monthly_out=300)
        self.assertEqual(FactResolver(ev, [], None).get("txn.amount_pct_of_monthly_avg"), 33)

        ev2 = _night0_seq6_event()
        ev2["amount"] = 500
        ev2["customer"] = _customer(avg_monthly_out=0)
        # max(1, 0) = 1 -> 500 * 100 // 1 = 50000
        self.assertEqual(FactResolver(ev2, [], None).get("txn.amount_pct_of_monthly_avg"), 50000)

    def test_builtins_restricted_by_event_type(self) -> None:
        card_ev = {
            "seq": 10,
            "type": "CARD_TXN",
            "ts": "2026-12-10T23:00:00+06:00",
            "customer": _customer(),
            "account_id": "A-113",
            "amount": 500,
            "card_id": "CARD-1",
            "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
            "entry_mode": "POS",
        }
        r = FactResolver(card_ev, [], SessionStateSnapshot(balances={"A-113": 5000}))
        self.assertEqual(r.get("account.balance"), 5000)
        self.assertEqual(r.get("txn.hour"), 23)
        self.assertIsNone(r.get("txn.geo_is_home"))  # CARD_TXN has no geo
        self.assertIsNone(r.get("counterparty.is_new"))
        self.assertIsNone(r.get("counterparty.confirmed_fraud"))
        self.assertIsNone(r.get("counterparty.mins_since_beneficiary_add"))

    def test_confirmed_fraud_from_state_and_history(self) -> None:
        ev = _night0_seq6_event()
        # Via state
        st = SessionStateSnapshot(confirmed_fraud_payees={"X-771"})
        self.assertIs(FactResolver(ev, [], st).get("counterparty.confirmed_fraud"), True)

        # Via ANALYST_VERDICT in history (even with state=None)
        history = [
            {
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:00:00+06:00",
                "customer": _customer("C-999"),
                "account_id": "A-999",
                "amount": 1000,
                "counterparty": {"account_id": "X-771", "bank": "B", "name": "N", "first_seen": None},
            },
            {
                "seq": 3,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:30:00+06:00",
                "ref_seq": 2,
                "verdict": "FRAUD",
            },
        ]
        self.assertIs(FactResolver(ev, history, None).get("counterparty.confirmed_fraud"), True)

    def test_mins_since_beneficiary_add(self) -> None:
        history = [
            {
                "seq": 1,
                "type": "BENEFICIARY_ADD",
                "ts": "2026-12-10T23:00:00+06:00",
                "customer": _customer("C-113"),
                "beneficiary": {"account_id": "X-771", "bank": "B", "name": "N"},
            },
            {
                "seq": 2,
                "type": "BENEFICIARY_ADD",
                "ts": "2026-12-10T23:10:30+06:00",
                "customer": _customer("C-113"),
                "beneficiary": {"account_id": "X-771", "bank": "B", "name": "N"},
            },
            {
                "seq": 3,
                "type": "BENEFICIARY_ADD",
                "ts": "2026-12-10T23:19:00+06:00",
                "customer": _customer("C-OTHER"),
                "beneficiary": {"account_id": "X-771", "bank": "B", "name": "N"},
            },
        ]
        ev = _night0_seq6_event()  # ts = 23:20:00 -> 9 min 30 sec since 23:10:30 -> floored to 9
        self.assertEqual(
            FactResolver(ev, history, None).get("counterparty.mins_since_beneficiary_add"),
            9,
        )


class TestFeatureWindowsAndAggregations(unittest.TestCase):
    def test_inclusive_window_boundaries(self) -> None:
        # Current event at 23:20:00; 10m window is [23:10:00, 23:20:00] inclusive
        history = [
            {
                "seq": 1,
                "type": "BILL_PAY",
                "ts": "2026-12-10T23:09:59+06:00",  # 1s BEFORE window -> excluded
                "account_id": "A-113",
                "amount": 100,
            },
            {
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T23:10:00+06:00",  # exact start -> included
                "account_id": "A-113",
                "amount": 200,
            },
            {
                "seq": 3,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:20:00+06:00",  # exact end -> included
                "account_id": "A-113",
                "amount": 300,
            },
            {
                "seq": 4,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:20:01+06:00",  # 1s AFTER t -> excluded
                "account_id": "A-113",
                "amount": 400,
            },
            {
                "seq": 5,
                "type": "SALARY_CREDIT",  # money-in, NOT outgoing -> excluded
                "ts": "2026-12-10T23:15:00+06:00",
                "account_id": "A-113",
                "amount": 50000,
            },
        ]
        ev = _night0_seq6_event()
        r = FactResolver(ev, history, None)
        self.assertEqual(r.get("f.out_count_10m"), 2)
        # 15m window [23:05:00, 23:20:00] includes seq 1, 2, 3
        self.assertEqual(r.get("f.out_count_15m"), 3)
        self.assertEqual(r.get("f.out_sum_15m"), 600)

    def test_include_current_vs_exclude_current(self) -> None:
        history = [
            {
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:00:00+06:00",
                "account_id": "A-113",
                "amount": 10000,
                "counterparty": {"account_id": "X-771", "first_seen": None},
            },
            {
                "seq": 3,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:05:00+06:00",
                "account_id": "A-200",
                "amount": 5000,
                "counterparty": {"account_id": "X-771", "first_seen": None},
            },
        ]
        ev = _night0_seq6_event()  # account A-113, amount 15000, cp X-771
        r = FactResolver(ev, history, None)
        self.assertEqual(r.get("f.out_sum_30m"), 10000)
        self.assertEqual(r.get("f.out_sum_30m_inc"), 25000)
        # Distinct senders to X-771: earlier has A-113 & A-200 (2); current is A-113 (already seen -> still 2)
        self.assertEqual(r.get("f.payers_60m"), 2)
        self.assertEqual(r.get("f.senders_to_cp_60m"), 2)
        # With new sender A-300: payers_60m=2, senders_to_cp_60m=3
        ev_new_sender = dict(ev, account_id="A-300")
        r2 = FactResolver(ev_new_sender, history, None)
        self.assertEqual(r2.get("f.payers_60m"), 2)
        self.assertEqual(r2.get("f.senders_to_cp_60m"), 3)

    def test_missing_key_returns_none_not_zero(self) -> None:
        # TRANSFER has no card_id -> card features must be None, NOT 0
        ev = _night0_seq6_event()
        r = FactResolver(ev, [], None)
        self.assertIsNone(r.get("f.card_30m"))
        self.assertIsNone(r.get("f.card_max_120m"))
        self.assertIsNone(r.get("f.small_card_10m"))

        # Empty history WITH key present -> count/sum/distinct=0, max/latest/mins_since=None
        self.assertEqual(r.get("f.out_count_10m"), 0)
        self.assertEqual(r.get("f.out_sum_30m"), 0)
        self.assertEqual(r.get("f.payers_60m"), 0)
        self.assertIsNone(r.get("f.cash_max_45m"))
        self.assertIsNone(r.get("f.last_memo"))
        self.assertIsNone(r.get("f.mins_since_out"))

    def test_latest_memo_does_not_fall_back_to_older_event(self) -> None:
        history = [
            {
                "seq": 1,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:00:00+06:00",
                "account_id": "A-113",
                "amount": 1000,
                "memo": "old memo",
            },
            {
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:10:00+06:00",
                "account_id": "A-113",
                "amount": 2000,
                # no memo on latest transfer
            },
        ]
        ev = _night0_seq6_event()
        self.assertIsNone(FactResolver(ev, history, None).get("f.last_memo"))

    def test_mins_since_flooring(self) -> None:
        history = [
            {
                "seq": 1,
                "type": "SIM_SWAP",
                "ts": "2026-12-10T23:19:01+06:00",  # 59s before 23:20:00 -> 0 mins
                "customer": _customer(),
            }
        ]
        ev = _night0_seq6_event()
        self.assertEqual(FactResolver(ev, history, None).get("f.mins_since_sim_swap"), 0)

        history[0]["ts"] = "2026-12-10T23:19:00+06:00"  # 60s -> 1 min
        self.assertEqual(FactResolver(ev, history, None).get("f.mins_since_sim_swap"), 1)

    def test_filters_dev_big_small_card_out_new_sum_and_distinct_types(self) -> None:
        history = [
            {
                "seq": 1,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:00:00+06:00",
                "account_id": "A-113",
                "device_id": "D-ff02",
                "amount": 9999,  # < 10000 -> excluded from dev_big_60m
                "counterparty": {"account_id": "X-1", "first_seen": "2026-01-01"},
            },
            {
                "seq": 2,
                "type": "MFS_CASHOUT",
                "ts": "2026-12-10T23:05:00+06:00",
                "account_id": "A-113",
                "device_id": "D-ff02",
                "amount": 10000,  # == 10000 -> included in dev_big_60m
                "agent_id": "AG-1",
            },
            {
                "seq": 3,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:10:00+06:00",
                "account_id": "A-113",
                "device_id": "D-ff02",
                "amount": 25000,
                "counterparty": {"account_id": "X-2", "first_seen": None},
            },
            {
                "seq": 4,
                "type": "MFS_CASHOUT",
                "ts": "2026-12-10T23:12:00+06:00",
                "account_id": "A-113",
                "amount": 500,
                "agent_id": 1,  # int 1
            },
            {
                "seq": 5,
                "type": "MFS_CASHOUT",
                "ts": "2026-12-10T23:13:00+06:00",
                "account_id": "A-113",
                "amount": 500,
                "agent_id": True,  # bool True differs from int 1!
            },
        ]
        ev = _night0_seq6_event()
        r = FactResolver(ev, history, None)
        self.assertEqual(r.get("f.dev_big_60m"), 2)
        self.assertEqual(r.get("f.out_new_sum_90m"), 25000)
        # agents_90m: "AG-1", 1, True -> 3 distinct values (current event is TRANSFER, does not qualify)
        self.assertEqual(r.get("f.agents_90m"), 3)

    def test_tr_max_60m_recovered_from_pdf(self) -> None:
        ev = _night0_seq6_event()  # ts = 23:20:00, account A-113, amount 15000
        # Empty history -> Missing (None)
        self.assertIsNone(FactResolver(ev, [], None).get("f.tr_max_60m"))

        history = [
            {
                "seq": 1,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:19:59+06:00",  # 1s before 60m window -> excluded
                "account_id": "A-113",
                "amount": 99999,
            },
            {
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:20:00+06:00",  # exact start of 60m window -> included
                "account_id": "A-113",
                "amount": 7000,
            },
            {
                "seq": 3,
                "type": "MFS_CASHOUT",  # not TRANSFER -> excluded
                "ts": "2026-12-10T23:00:00+06:00",
                "account_id": "A-113",
                "amount": 50000,
            },
            {
                "seq": 4,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:05:00+06:00",
                "account_id": "A-OTHER",  # different account -> excluded
                "amount": 80000,
            },
            {
                "seq": 5,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:10:00+06:00",
                "account_id": "A-113",
                "amount": 12000,
            },
        ]
        # Current event (15000) does NOT count -> max of earlier qualifying transfers is 12000
        self.assertEqual(FactResolver(ev, history, None).get("f.tr_max_60m"), 12000)

    def test_all_49_documented_features_present_in_spec_table(self) -> None:
        self.assertEqual(len(FEATURE_SPECS), 49)


class TestCoordinatedWrapperFunctions(unittest.TestCase):
    def test_all_section_cde_functions_callable_and_consistent(self) -> None:
        from app.event_processor import features as fmod
        from app.event_processor.processor import add_event_to_history, clear_session_history

        clear_session_history()
        ev = _night0_seq6_event()
        sim = {
            "session_id": "S-014",
            "seq": 2,
            "type": "SIM_SWAP",
            "ts": "2026-12-10T23:05:00+06:00",
            "customer": _customer(),
        }
        fail1 = {
            "session_id": "S-014",
            "seq": 3,
            "type": "LOGIN",
            "ts": "2026-12-10T23:06:00+06:00",
            "customer": _customer(),
            "device_id": "D-ff02",
            "success": False,
        }
        fail2 = {
            "session_id": "S-014",
            "seq": 4,
            "type": "LOGIN",
            "ts": "2026-12-10T23:07:00+06:00",
            "customer": _customer(),
            "device_id": "D-ff02",
            "success": False,
        }
        add_event_to_history(sim)
        add_event_to_history(fail1)
        add_event_to_history(fail2)

        try:
            # Section C single-arg calls pull session history automatically
            self.assertEqual(fmod.calculate_mins_since_sim_swap(ev), 15)
            self.assertEqual(fmod.calculate_failed_logins(ev, 45), 2)
            self.assertIsNone(fmod.calculate_failed_logins(ev, 10))  # undefined window -> None
            self.assertEqual(fmod.calculate_out_count(ev, 10), 0)
            self.assertIsNone(fmod.calculate_out_count(ev, 45))  # undefined window -> None
            self.assertEqual(fmod.calculate_out_sum(ev, 30), 0)
            self.assertIsNone(fmod.calculate_out_sum(ev, 10))  # undefined window -> None
            self.assertIsNone(fmod.calculate_tr_max_60m(ev))

            # Verify every single Section C function exists
            section_c_names = [
                "calculate_agents_90m", "calculate_bills_20m", "calculate_card_30m",
                "calculate_card_cnt_5m", "calculate_card_count_10m", "calculate_card_max_120m",
                "calculate_card_max_30m", "calculate_card_txn_15m", "calculate_cash_count_60m",
                "calculate_cash_max_45m", "calculate_cashouts_10m", "calculate_cp_senders_30m",
                "calculate_cust_amt_60m", "calculate_dev_big_60m", "calculate_dev_fail_30m",
                "calculate_dev_people_60m", "calculate_devices_60m", "calculate_failed_25m",
                "calculate_failed_logins", "calculate_last_memo", "calculate_last_out_memo",
                "calculate_last_reset_method", "calculate_mins_since_device_change",
                "calculate_mins_since_fail", "calculate_mins_since_login",
                "calculate_mins_since_out", "calculate_mins_since_reset",
                "calculate_mins_since_sim_swap", "calculate_new_device",
                "calculate_out_cnt_60m", "calculate_out_count", "calculate_out_new_sum_90m",
                "calculate_out_sum_30m_inc", "calculate_out_sum", "calculate_payers_60m",
                "calculate_senders_15m", "calculate_senders_to_cp_60m",
                "calculate_small_card_10m", "calculate_tr_max_60m",
            ]
            for fn_name in section_c_names:
                self.assertTrue(callable(getattr(fmod, fn_name, None)), f"Missing {fn_name}")

            # Section D built-in wrappers
            state = SessionStateSnapshot(balances={"A-113": 80000})
            self.assertEqual(fmod.calculate_account_balance(ev, state=state), 80000)
            self.assertEqual(fmod.calculate_txn_hour(ev), 23)
            self.assertIs(fmod.calculate_geo_is_home(ev), False)
            self.assertEqual(fmod.calculate_amount_pct_of_monthly_avg(ev), 50)
            self.assertIs(fmod.calculate_counterparty_is_new(ev), True)
            self.assertIsNone(fmod.calculate_first_seen_days(ev))
            self.assertIs(fmod.check_counterparty_confirmed_fraud(ev), False)
            self.assertIsNone(fmod.calculate_mins_since_beneficiary_add(ev))

            # Section E general helpers
            self.assertEqual(fmod.get_event_field(ev, "event.customer.segment"), "SALARIED")
            self.assertEqual(fmod.get_event_field(ev, "amount"), 15000)
            builtins = fmod.calculate_builtin_facts(ev, state=state)
            self.assertEqual(len(builtins), 8)
            self.assertEqual(builtins["account.balance"], 80000)

            r2 = make_hand_compiled_r2()
            req = fmod.get_required_facts(r2)
            self.assertEqual(
                req,
                ["f.mins_since_sim_swap", "counterparty.is_new", "f.out_count_10m", "f.failed_logins_45m"],
            )
            facts = fmod.calculate_facts(ev, r2)
            self.assertEqual(
                facts,
                {
                    "f.mins_since_sim_swap": 15,
                    "counterparty.is_new": True,
                    "f.out_count_10m": 0,
                    "f.failed_logins_45m": 2,
                },
            )
            self.assertEqual(
                fmod.calculate_all_features(ev, ["f.mins_since_sim_swap"]),
                {"f.mins_since_sim_swap": 15},
            )

            hist = [sim, fail1, fail2]
            self.assertEqual(len(fmod.get_events_in_time_window(hist, ev, 15)), 3)
            self.assertEqual(fmod.get_latest_matching_event(hist, ev, "LOGIN")["seq"], 4)
            self.assertEqual(fmod.count_matching_events(hist, ev, {"type": "LOGIN"}), 2)
            self.assertEqual(fmod.sum_matching_amounts(hist, ev), 0)
            self.assertIsNone(fmod.get_maximum_amount(hist, ev))
            self.assertEqual(fmod.count_distinct_values(hist, ev, "device_id"), 1)
        finally:
            clear_session_history()


if __name__ == "__main__":
    unittest.main()
