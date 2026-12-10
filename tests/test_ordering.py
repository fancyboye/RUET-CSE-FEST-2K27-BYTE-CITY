"""Tests for Section A (processor.py) and Section B (ordering.py)."""

from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from app.event_processor.ordering import (
    buffer_event,
    check_duplicate,
    check_payload_mismatch,
    check_sequence_gap,
    configure_session_ordering,
    get_next_expected_seq,
    get_previous_response,
    handle_late_event,
    handle_sequence_timeout,
    mark_sequence_processed,
    process_events_in_order,
    receive_event,
    reset_ordering_state,
    store_event_response,
)
from app.event_processor.processor import (
    add_event_to_history,
    classify_event,
    clear_session_history,
    get_account_history,
    get_active_ruleset,
    get_counterparty_history,
    get_customer_history,
    get_device_history,
    get_event_history,
    is_money_event,
    is_money_in_event,
    is_money_out_event,
    is_non_money_event,
    process_event,
)
from app.rule_engine import compiler
from app.rule_engine.compiler import clear_cache


def _session_start(session_id: str, gap_timeout_ms: int = 100) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:30:00+06:00",
        "received_at": "2026-12-10T22:30:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:30:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 50000}
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def _login(session_id: str, seq: int, ts: str, cid: str = "C-1", device: str = "D-1") -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "LOGIN",
        "ts": ts,
        "received_at": ts,
        "customer": {"id": cid},
        "device_id": device,
        "geo": "Dhaka",
        "success": False,
    }


class TestProcessorAndHistory(unittest.TestCase):
    def setUp(self) -> None:
        clear_session_history()
        reset_ordering_state()
        clear_cache()

    def tearDown(self) -> None:
        clear_session_history()
        reset_ordering_state()
        clear_cache()

    def test_event_classification_helpers(self) -> None:
        for t in ("SALARY_CREDIT", "REMITTANCE_IN"):
            ev = {"type": t}
            self.assertEqual(classify_event(ev), t)
            self.assertTrue(is_money_event(ev))
            self.assertTrue(is_money_in_event(ev))
            self.assertFalse(is_money_out_event(ev))
            self.assertFalse(is_non_money_event(ev))

        for t in ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"):
            ev = {"type": t}
            self.assertEqual(classify_event(ev), t)
            self.assertTrue(is_money_event(ev))
            self.assertFalse(is_money_in_event(ev))
            self.assertTrue(is_money_out_event(ev))
            self.assertFalse(is_non_money_event(ev))

        for t in ("LOGIN", "SIM_SWAP", "SESSION_START", "RULES_UPDATE", "ANALYST_VERDICT"):
            ev = {"type": t}
            self.assertEqual(classify_event(ev), t)
            self.assertFalse(is_money_event(ev))
            self.assertFalse(is_money_in_event(ev))
            self.assertFalse(is_money_out_event(ev))
            self.assertTrue(is_non_money_event(ev))

        self.assertIsNone(classify_event({"type": "BOGUS"}))
        self.assertFalse(is_non_money_event({"type": "BOGUS"}))

    def test_history_queries_and_session_isolation(self) -> None:
        e1 = _login("S-A", 2, "2026-12-10T22:40:00+06:00", cid="C-1", device="D-1")
        e2 = {
            "session_id": "S-A",
            "seq": 3,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:45:00+06:00",
            "customer": {"id": "C-1"},
            "account_id": "A-1",
            "device_id": "D-1",
            "amount": 5000,
            "counterparty": {"account_id": "X-99", "first_seen": None},
        }
        e3 = _login("S-B", 2, "2026-12-10T22:40:00+06:00", cid="C-1", device="D-1")

        add_event_to_history(e1)
        add_event_to_history(e2)
        add_event_to_history(e2)  # duplicate seq ignored
        add_event_to_history(e3)

        self.assertEqual(len(get_event_history("S-A")), 2)
        self.assertEqual(len(get_event_history("S-B")), 1)
        self.assertEqual(len(get_customer_history("C-1", session_id="S-A")), 2)
        self.assertEqual(len(get_account_history("A-1", session_id="S-A")), 1)
        self.assertEqual(len(get_device_history("D-1", session_id="S-A")), 2)
        self.assertEqual(len(get_counterparty_history("X-99", session_id="S-A")), 1)
        self.assertEqual(len(get_counterparty_history("X-99", session_id="S-B")), 0)


class TestOrderingAndDuplicates(unittest.TestCase):
    def setUp(self) -> None:
        clear_session_history()
        reset_ordering_state()
        clear_cache()

    def tearDown(self) -> None:
        clear_session_history()
        reset_ordering_state()
        clear_cache()

    def test_night0_live_ooo_wave_concurrent(self) -> None:
        """Replay Night_Watch_Night_0.json with concurrent ooo wave [4, 3]."""
        fixture = Path("tests/fixtures/Night_Watch_Night_0.json")
        data = json.loads(fixture.read_text(encoding="utf-8"))
        deliveries = {d["event"]["seq"]: d for d in data["deliveries"]}

        # seq 1 & seq 2 in order
        s1, b1 = receive_event(deliveries[1]["event"])
        self.assertEqual((s1, b1), (200, deliveries[1]["body"]))
        s2, b2 = receive_event(deliveries[2]["event"])
        self.assertEqual((s2, b2), (200, deliveries[2]["body"]))

        # Out-of-order wave [4, 3]: seq 4 arrives BEFORE seq 3
        results: dict[int, tuple[int, dict[str, Any]]] = {}

        def send_seq4() -> None:
            results[4] = receive_event(deliveries[4]["event"])

        t4 = threading.Thread(target=send_seq4)
        t4.start()
        time.sleep(0.05)  # 50ms stagger (spec: <= 100ms)
        self.assertTrue(check_sequence_gap("S-014"))
        self.assertEqual(get_next_expected_seq("S-014"), 3)

        results[3] = receive_event(deliveries[3]["event"])
        t4.join(timeout=2.0)
        self.assertFalse(t4.is_alive())
        self.assertEqual(results[3], (200, deliveries[3]["body"]))
        self.assertEqual(results[4], (200, deliveries[4]["body"]))
        self.assertEqual(get_next_expected_seq("S-014"), 5)

        # Verify history has seq 1, 2, 3, 4 in strict seq order
        self.assertEqual([e["seq"] for e in get_event_history("S-014")], [1, 2, 3, 4])

        # seq 5 RULES_UPDATE -> seq 6 TRANSFER -> seq 7 SESSION_END
        s5, b5 = receive_event(deliveries[5]["event"])
        self.assertEqual((s5, b5), (200, deliveries[5]["body"]))

        s6, b6 = receive_event(deliveries[6]["event"])
        expected6 = deliveries[6]["body"]
        self.assertEqual(s6, 200)
        self.assertEqual(b6["decision"], expected6["decision"])
        self.assertEqual(b6["reason_codes"], expected6["reason_codes"])
        self.assertEqual(b6["matched_rules"], expected6["matched_rules"])
        self.assertEqual(b6["actions"], expected6["actions"])
        self.assertEqual(b6["facts"], expected6["facts"])

        # Duplicate of seq 6 must replay exact original response
        self.assertTrue(check_duplicate(deliveries[6]["event"]))
        self.assertFalse(check_payload_mismatch(deliveries[6]["event"]))
        s6_dup, b6_dup = receive_event(deliveries[6]["event"])
        self.assertEqual((s6_dup, b6_dup), (s6, b6))

        s7, b7 = receive_event(deliveries[7]["event"])
        self.assertEqual((s7, b7), (200, deliveries[7]["body"]))

    def test_duplicate_and_payload_mismatch(self) -> None:
        sid = "S-DUP"
        ev1 = _session_start(sid)
        ev2 = _login(sid, 2, "2026-12-10T22:40:00+06:00")
        ev2_diff = dict(ev2, geo="Chattogram")

        receive_event(ev1)
        status, body = receive_event(ev2)
        self.assertEqual(status, 200)
        self.assertTrue(check_duplicate(ev2))
        self.assertFalse(check_payload_mismatch(ev2))
        self.assertEqual(get_previous_response(sid, 2), (200, body))

        # Same seq, different payload -> 409 PAYLOAD_MISMATCH
        self.assertTrue(check_payload_mismatch(ev2_diff))
        st_err, err_body = receive_event(ev2_diff)
        self.assertEqual((st_err, err_body), (409, {"error": "PAYLOAD_MISMATCH"}))

    def test_gap_timeout_and_late_stale_seq(self) -> None:
        sid = "S-GAP"
        receive_event(_session_start(sid, gap_timeout_ms=80))
        receive_event(_login(sid, 2, "2026-12-10T22:40:00+06:00"))

        # seq 3 is DROPPED; seq 4 arrives and times out after ~80ms
        ev4 = _login(sid, 4, "2026-12-10T22:45:00+06:00")
        t0 = time.monotonic()
        st4, b4 = receive_event(ev4)
        elapsed_ms = (time.monotonic() - t0) * 1000
        self.assertEqual(st4, 200)
        self.assertEqual(b4["decision"], "ACK")
        self.assertGreaterEqual(elapsed_ms, 60)
        self.assertEqual(get_next_expected_seq(sid), 5)

        # Late copy of dropped seq 3 arrives -> 409 STALE_SEQ, not added to history
        ev3_late = _login(sid, 3, "2026-12-10T22:42:00+06:00")
        st3, b3 = receive_event(ev3_late)
        self.assertEqual((st3, b3), (409, {"error": "STALE_SEQ"}))
        self.assertEqual([e["seq"] for e in get_event_history(sid)], [1, 2, 4])

    def test_422_compilation_failed_takes_seq_turn_and_preserves_previous_rules(self) -> None:
        sid = "S-422"
        receive_event(_session_start(sid))
        prev_rules = get_active_ruleset(sid)

        bad_update = {
            "session_id": sid,
            "seq": 2,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:40:00+06:00",
            "received_at": "2026-12-10T22:40:00+06:00",
            "rules": {
                "version": "R-bad",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-X",
                        "priority": 10,
                        "enabled": True,
                        "text": "totally unparseable nonsense",
                    }
                ],
            },
        }
        with patch.object(compiler, "call_llm", side_effect=RuntimeError("no key")):
            st, body = receive_event(bad_update)
        self.assertEqual((st, body), (422, {"error": "COMPILATION_FAILED"}))
        # Event still took seq 2's turn!
        self.assertEqual(get_next_expected_seq(sid), 3)
        # Duplicate gets exact same 422
        self.assertEqual(receive_event(bad_update), (422, {"error": "COMPILATION_FAILED"}))
        # Previous ruleset stays in force
        self.assertIs(get_active_ruleset(sid), prev_rules)

    def test_low_level_ordering_helpers_directly(self) -> None:
        sid = "S-LOW"
        configure_session_ordering(sid, gap_timeout_ms=500)
        self.assertEqual(get_next_expected_seq(sid), 1)
        self.assertFalse(check_sequence_gap(sid))

        ev3 = _login(sid, 3, "2026-12-10T22:45:00+06:00")
        buffer_event(ev3)
        self.assertTrue(check_sequence_gap(sid))

        skipped = handle_sequence_timeout(sid)
        self.assertEqual(skipped, [1, 2])
        self.assertEqual(get_next_expected_seq(sid), 4)
        self.assertEqual(handle_late_event(_login(sid, 2, "2026-12-10T22:40:00+06:00")), (409, {"error": "STALE_SEQ"}))

        store_event_response(sid, 10, {"decision": "ACK"})
        mark_sequence_processed(sid, 10)
        self.assertEqual(get_previous_response(sid, 10), (200, {"decision": "ACK"}))
        self.assertEqual(process_events_in_order(sid), [])


if __name__ == "__main__":
    unittest.main()
