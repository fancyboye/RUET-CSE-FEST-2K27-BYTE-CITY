"""Member 3 comprehensive test suite: Banking Ledger, Holds, Analyst Verdicts,
Freezing, API Validation, Session Isolation, Concurrency, and Night 0 End-to-End HTTP Flow.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import clear_all_sessions, get_session
from app.banking.analyst import check_counterparty_fraud
from app.banking.freeze import is_account_frozen
from app.banking.holds import get_hold, get_hold_count_for_hour, get_hold_hour, is_hold_open
from app.banking.ledger import get_account_balance, get_available_balance, get_opening_balance
from app.main import app


@pytest.fixture(autouse=True)
def reset_sessions():
    clear_all_sessions()
    yield
    clear_all_sessions()


@pytest.fixture
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# Helpers (Natural-English Rules Compiled by Member 1's Real Compiler)
# ---------------------------------------------------------------------------


def make_customer(cid: str = "C-100", home_geo: str = "Dhaka") -> Dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 365,
        "last_active_days": 1,
        "avg_monthly_out": 30000,
        "home_geo": home_geo,
    }


def make_session_start(
    session_id: str = "S-TEST-1",
    accounts: Optional[List[Dict[str, Any]]] = None,
    rules: Optional[Dict[str, Any]] = None,
    hold_capacity_per_hour: int = 5,
    gap_timeout_ms: int = 200,
    ts: str = "2026-12-10T22:00:00+06:00",
) -> Dict[str, Any]:
    if accounts is None:
        accounts = [
            {"account_id": "A-100", "customer_id": "C-100", "balance": 100000},
            {"account_id": "A-200", "customer_id": "C-200", "balance": 20000},
        ]
    if rules is None:
        rules = {
            "version": "R-1",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [],
        }
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": ts,
        "received_at": ts,
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts,
            "rules": rules,
        },
    }


def make_transfer(
    session_id: str,
    seq: int,
    account_id: str = "A-100",
    customer_id: str = "C-100",
    amount: int = 10000,
    rail: str = "NPSB",
    cp_account_id: str = "X-999",
    ts: str = "2026-12-10T22:10:00+06:00",
    first_seen: Optional[str] = None,
    memo: Optional[str] = "payment",
) -> Dict[str, Any]:
    ev: Dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer(customer_id),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_account_id,
            "bank": "Byte City Bank" if rail == "INTERNAL" else "Eastern Bank",
            "name": "Receiver",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


# ---------------------------------------------------------------------------
# 1. Health Endpoint & 2. SESSION_START
# ---------------------------------------------------------------------------


def test_health_endpoint(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_session_start_initializes_isolated_state(client: TestClient):
    res = client.post("/decide", json=make_session_start("S-001"))
    assert res.status_code == 200
    assert res.json() == {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }
    session = get_session("S-001")
    assert session is not None
    assert get_opening_balance(session, "A-100") == 100000
    assert get_available_balance(session, "A-100") == 100000
    assert session.hold_capacity_per_hour == 5
    assert session.gap_timeout_ms == 200


# ---------------------------------------------------------------------------
# 3. Session Isolation
# ---------------------------------------------------------------------------


def test_session_isolation(client: TestClient):
    freeze_rules = {
        "version": "R-freeze",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-FREEZE",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 50000 Taka or more, then decline it as an account takeover, freeze the account, and don't check any further rules.",
            }
        ],
    }
    assert client.post("/decide", json=make_session_start("S-A", rules=freeze_rules)).status_code == 200
    assert client.post("/decide", json=make_session_start("S-B")).status_code == 200

    # Freeze A-100 in S-A
    r_a = client.post("/decide", json=make_transfer("S-A", seq=2, amount=60000))
    assert r_a.status_code == 200
    assert r_a.json()["decision"] == "DECLINE"
    assert r_a.json()["actions"] == [{"type": "FREEZE", "account_id": "A-100"}]

    # S-B's A-100 remains completely unaffected and unfrozen
    r_b = client.post("/decide", json=make_transfer("S-B", seq=2, amount=60000))
    assert r_b.status_code == 200
    assert r_b.json()["decision"] == "APPROVE"
    assert r_b.json()["balance_after"] == 40000
    assert not is_account_frozen(get_session("S-B"), "A-100")
    assert get_available_balance(get_session("S-A"), "A-100") == 100000


# ---------------------------------------------------------------------------
# 4. Incoming Money (SALARY_CREDIT & REMITTANCE_IN)
# ---------------------------------------------------------------------------


def test_incoming_money_skips_rules_and_credits(client: TestClient):
    decline_all_rules = {
        "version": "R-decline",
        "default": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER"},
        "rules": [],
    }
    assert client.post("/decide", json=make_session_start("S-IN", rules=decline_all_rules)).status_code == 200

    salary = {
        "session_id": "S-IN",
        "seq": 2,
        "type": "SALARY_CREDIT",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "customer": make_customer("C-100"),
        "account_id": "A-100",
        "amount": 25000,
        "source": "ACME Corp",
    }
    r1 = client.post("/decide", json=salary)
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["decision"] == "APPROVE"
    assert b1["reason_codes"] == ["NONE"]
    assert b1["matched_rules"] == []
    assert b1["actions"] == []
    assert b1["balance_after"] == 125000
    assert "explanation" in b1

    remit = {
        "session_id": "S-IN",
        "seq": 3,
        "type": "REMITTANCE_IN",
        "ts": "2026-12-10T22:06:00+06:00",
        "received_at": "2026-12-10T22:06:00+06:00",
        "customer": make_customer("C-100"),
        "account_id": "A-100",
        "amount": 15000,
        "source_country": "UAE",
    }
    r2 = client.post("/decide", json=remit)
    assert r2.status_code == 200
    assert r2.json()["decision"] == "APPROVE"
    assert r2.json()["balance_after"] == 140000


# ---------------------------------------------------------------------------
# 5, 6, 7. Approved, Held, Declined Outgoing Transactions
# ---------------------------------------------------------------------------


def test_outgoing_approve_hold_decline(client: TestClient):
    rules = {
        "version": "R-mix",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-DEC",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 50000 Taka or more, then decline it as an account takeover, and don't check any further rules.",
            },
            {
                "id": "R-HOLD",
                "priority": 20,
                "enabled": True,
                "text": "If the amount is 20000 Taka or more, then hold it for the analysts as mule activity, and keep checking the rest.",
            },
        ],
    }
    assert client.post("/decide", json=make_session_start("S-OUT", rules=rules)).status_code == 200

    # Approved: 10000 -> 90000
    r_app = client.post("/decide", json=make_transfer("S-OUT", seq=2, amount=10000))
    assert r_app.json()["decision"] == "APPROVE"
    assert r_app.json()["balance_after"] == 90000

    # Held: 25000 -> available 65000, ledger balance still 90000
    r_hold = client.post("/decide", json=make_transfer("S-OUT", seq=3, amount=25000))
    assert r_hold.json()["decision"] == "HOLD"
    assert r_hold.json()["reason_codes"] == ["MULE_ACTIVITY"]
    assert r_hold.json()["matched_rules"] == ["R-HOLD"]
    assert r_hold.json()["balance_after"] == 65000
    session = get_session("S-OUT")
    assert get_account_balance(session, "A-100") == 90000
    assert get_available_balance(session, "A-100") == 65000
    assert is_hold_open(session, 3)

    # Declined: 55000 -> balance unchanged (65000)
    r_dec = client.post("/decide", json=make_transfer("S-OUT", seq=4, amount=55000))
    assert r_dec.json()["decision"] == "DECLINE"
    assert r_dec.json()["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert r_dec.json()["actions"] == []
    assert r_dec.json()["balance_after"] == 65000


# ---------------------------------------------------------------------------
# 8. Insufficient Funds
# ---------------------------------------------------------------------------


def test_insufficient_funds(client: TestClient):
    assert client.post("/decide", json=make_session_start("S-INS")).status_code == 200
    r = client.post("/decide", json=make_transfer("S-INS", seq=2, amount=150000))
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert body["matched_rules"] == []
    assert body["actions"] == []
    assert body["balance_after"] == 100000


# ---------------------------------------------------------------------------
# 9 & 10. Frozen Account Rejecting Money-Out & Receiving Money-In
# ---------------------------------------------------------------------------


def test_frozen_account_blocks_out_allows_in(client: TestClient):
    rules = {
        "version": "R-frz",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-FRZ",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 40000 Taka or more, then decline it as an account takeover, freeze the account, and don't check any further rules.",
            }
        ],
    }
    assert client.post("/decide", json=make_session_start("S-FRZ", rules=rules)).status_code == 200

    # Trigger freeze
    r1 = client.post("/decide", json=make_transfer("S-FRZ", seq=2, amount=50000))
    assert r1.json()["decision"] == "DECLINE"
    assert r1.json()["actions"] == [{"type": "FREEZE", "account_id": "A-100"}]
    assert is_account_frozen(get_session("S-FRZ"), "A-100")

    # Later money-out must be declined with ACCOUNT_FROZEN
    r2 = client.post("/decide", json=make_transfer("S-FRZ", seq=3, amount=1000))
    assert r2.json()["decision"] == "DECLINE"
    assert r2.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert r2.json()["matched_rules"] == []
    assert r2.json()["actions"] == []
    assert r2.json()["balance_after"] == 100000

    # Incoming money must STILL be credited into frozen account
    salary = {
        "session_id": "S-FRZ",
        "seq": 4,
        "type": "SALARY_CREDIT",
        "ts": "2026-12-10T22:15:00+06:00",
        "received_at": "2026-12-10T22:15:00+06:00",
        "customer": make_customer("C-100"),
        "account_id": "A-100",
        "amount": 5000,
        "source": "Employer",
    }
    r3 = client.post("/decide", json=salary)
    assert r3.json()["decision"] == "APPROVE"
    assert r3.json()["reason_codes"] == ["NONE"]
    assert r3.json()["balance_after"] == 105000


# ---------------------------------------------------------------------------
# 11, 12, 13. INTERNAL Transfers: APPROVE, HOLD -> LEGIT, HOLD -> FRAUD
# ---------------------------------------------------------------------------


def test_internal_transfer_approve(client: TestClient):
    assert client.post("/decide", json=make_session_start("S-INT1")).status_code == 200
    r = client.post(
        "/decide",
        json=make_transfer("S-INT1", seq=2, amount=30000, rail="INTERNAL", cp_account_id="A-200"),
    )
    assert r.json()["decision"] == "APPROVE"
    assert r.json()["balance_after"] == 70000
    session = get_session("S-INT1")
    assert get_available_balance(session, "A-100") == 70000
    assert get_available_balance(session, "A-200") == 50000


def test_internal_transfer_hold_then_legit(client: TestClient):
    hold_rules = {
        "version": "R-h",
        "default": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
        "rules": [],
    }
    assert client.post("/decide", json=make_session_start("S-INT2", rules=hold_rules)).status_code == 200
    r = client.post(
        "/decide",
        json=make_transfer("S-INT2", seq=2, amount=15000, rail="INTERNAL", cp_account_id="A-200"),
    )
    assert r.json()["decision"] == "HOLD"
    assert r.json()["balance_after"] == 85000
    session = get_session("S-INT2")
    assert get_available_balance(session, "A-200") == 20000

    verdict = {
        "session_id": "S-INT2",
        "seq": 3,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:20:00+06:00",
        "received_at": "2026-12-10T22:20:00+06:00",
        "ref_seq": 2,
        "verdict": "LEGIT",
    }
    rv = client.post("/decide", json=verdict)
    assert rv.status_code == 200
    assert rv.json()["decision"] == "ACK"
    assert get_account_balance(session, "A-100") == 85000
    assert get_available_balance(session, "A-100") == 85000
    assert get_available_balance(session, "A-200") == 35000
    assert not is_hold_open(session, 2)


def test_internal_transfer_hold_then_fraud(client: TestClient):
    hold_rules = {
        "version": "R-h",
        "default": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
        "rules": [],
    }
    assert client.post("/decide", json=make_session_start("S-INT3", rules=hold_rules)).status_code == 200
    r = client.post(
        "/decide",
        json=make_transfer("S-INT3", seq=2, amount=15000, rail="INTERNAL", cp_account_id="A-200"),
    )
    assert r.json()["decision"] == "HOLD"
    session = get_session("S-INT3")
    assert get_available_balance(session, "A-100") == 85000
    assert get_available_balance(session, "A-200") == 20000

    verdict = {
        "session_id": "S-INT3",
        "seq": 3,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:20:00+06:00",
        "received_at": "2026-12-10T22:20:00+06:00",
        "ref_seq": 2,
        "verdict": "FRAUD",
    }
    assert client.post("/decide", json=verdict).status_code == 200
    assert get_available_balance(session, "A-100") == 100000
    assert get_available_balance(session, "A-200") == 20000
    assert not is_hold_open(session, 2)
    assert check_counterparty_fraud(session, "A-200")


# ---------------------------------------------------------------------------
# 14. Hold Capacity Exhaustion
# ---------------------------------------------------------------------------


def test_hold_capacity_exhaustion_and_no_restore(client: TestClient):
    hold_rules = {
        "version": "R-cap",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-H1",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 1000 Taka or more, then hold it for the analysts as an account takeover, and keep checking the rest.",
            }
        ],
    }
    assert (
        client.post(
            "/decide", json=make_session_start("S-CAP", rules=hold_rules, hold_capacity_per_hour=1)
        ).status_code
        == 200
    )

    r1 = client.post(
        "/decide",
        json=make_transfer("S-CAP", seq=2, amount=5000, ts="2026-12-10T22:10:00+06:00"),
    )
    assert r1.json()["decision"] == "HOLD"
    assert r1.json()["matched_rules"] == ["R-H1"]

    # Resolve hold: capacity must NOT be restored
    verdict = {
        "session_id": "S-CAP",
        "seq": 3,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:15:00+06:00",
        "received_at": "2026-12-10T22:15:00+06:00",
        "ref_seq": 2,
        "verdict": "FRAUD",
    }
    assert client.post("/decide", json=verdict).status_code == 200

    # Second HOLD in same Dhaka hour -> converted to APPROVE with HOLD_CAPACITY_EXCEEDED
    r2 = client.post(
        "/decide",
        json=make_transfer("S-CAP", seq=4, amount=5000, ts="2026-12-10T22:30:00+06:00"),
    )
    b2 = r2.json()
    assert b2["decision"] == "APPROVE"
    assert b2["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert b2["matched_rules"] == ["R-H1"]
    assert b2["balance_after"] == 95000
    session = get_session("S-CAP")
    assert get_hold(session, 4) is None
    assert get_hold_count_for_hour(session, get_hold_hour("2026-12-10T22:30:00+06:00")) == 1

    # Next Dhaka hour (23:xx) -> fresh capacity
    r3 = client.post(
        "/decide",
        json=make_transfer("S-CAP", seq=5, amount=5000, ts="2026-12-10T23:05:00+06:00"),
    )
    assert r3.json()["decision"] == "HOLD"
    assert get_hold(session, 5) is not None


# ---------------------------------------------------------------------------
# 15 & 16. Repeated Analyst Verdict & Fraud-Confirmed Counterparty
# ---------------------------------------------------------------------------


def test_repeated_verdict_and_fraud_confirmed_counterparty(client: TestClient):
    rules = {
        "version": "R-cp",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-CP-FRAUD",
                "priority": 10,
                "enabled": True,
                "text": "If the payee is confirmed as a fraudster, then decline it as mule activity, and don't check any further rules.",
            }
        ],
    }
    assert client.post("/decide", json=make_session_start("S-CP", rules=rules)).status_code == 200

    r1 = client.post(
        "/decide",
        json=make_transfer("S-CP", seq=2, amount=10000, cp_account_id="X-BAD"),
    )
    assert r1.json()["decision"] == "APPROVE"
    assert r1.json()["balance_after"] == 90000

    # FRAUD verdict on seq 2 (even though it was APPROVE): no money effect, marks X-BAD as fraud
    v1 = {
        "session_id": "S-CP",
        "seq": 3,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:20:00+06:00",
        "received_at": "2026-12-10T22:20:00+06:00",
        "ref_seq": 2,
        "verdict": "FRAUD",
    }
    assert client.post("/decide", json=v1).status_code == 200
    assert get_available_balance(get_session("S-CP"), "A-100") == 90000

    # Repeated verdict on seq 2: still no money effect
    v2 = dict(v1, seq=4, ts="2026-12-10T22:21:00+06:00", received_at="2026-12-10T22:21:00+06:00")
    assert client.post("/decide", json=v2).status_code == 200
    assert get_available_balance(get_session("S-CP"), "A-100") == 90000

    # Future transfer to X-BAD exposes counterparty.confirmed_fraud == True -> DECLINED
    r2 = client.post(
        "/decide",
        json=make_transfer("S-CP", seq=5, amount=5000, cp_account_id="X-BAD"),
    )
    b2 = r2.json()
    assert b2["decision"] == "DECLINE"
    assert b2["reason_codes"] == ["MULE_ACTIVITY"]
    assert b2["matched_rules"] == ["R-CP-FRAUD"]
    assert b2["facts"]["counterparty.confirmed_fraud"] is True
    assert b2["balance_after"] == 90000


# ---------------------------------------------------------------------------
# 17. Invalid Requests Do Not Modify State or Consume seq
# ---------------------------------------------------------------------------


def test_invalid_requests_return_exact_400_and_preserve_state(client: TestClient):
    assert client.post("/decide", json=make_session_start("S-VAL")).status_code == 200

    r = client.post("/decide", content=b"{bad json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

    r = client.post("/decide", content=b"[1, 2, 3]", headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

    bad = make_transfer("S-VAL", seq=2)
    del bad["amount"]
    r = client.post("/decide", json=bad)
    assert r.status_code == 400 and r.json() == {"error": "MISSING_FIELD"}

    r = client.post("/decide", json=make_transfer("S-VAL", seq=2, amount=-50))
    assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

    bad_bool = make_transfer("S-VAL", seq=2)
    bad_bool["amount"] = True
    r = client.post("/decide", json=bad_bool)
    assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

    r = client.post("/decide", json=make_transfer("S-VAL", seq=2, rail="SWIFT"))
    assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

    bad_type = make_transfer("S-VAL", seq=2)
    bad_type["type"] = "CRYPTO_SWAP"
    r = client.post("/decide", json=bad_type)
    assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

    r = client.post("/decide", json=make_transfer("S-NONEXISTENT", seq=2))
    assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

    r = client.post("/decide", json=make_transfer("S-VAL", seq=2, account_id="A-NOPE"))
    assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

    r = client.post(
        "/decide",
        json=make_transfer("S-VAL", seq=2, rail="INTERNAL", cp_account_id="A-NOPE"),
    )
    assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

    # seq=2 must STILL be unconsumed and balance untouched
    r_ok = client.post("/decide", json=make_transfer("S-VAL", seq=2, amount=10000))
    assert r_ok.status_code == 200
    assert r_ok.json()["decision"] == "APPROVE"
    assert r_ok.json()["balance_after"] == 90000


# ---------------------------------------------------------------------------
# 18. RULES_UPDATE Success and 422 Failure
# ---------------------------------------------------------------------------


def test_rules_update_success_and_422_failure(client: TestClient):
    initial_rules = {
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-OLD",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 50000 Taka or more, then hold it for the analysts as an account takeover, and keep checking the rest.",
            }
        ],
    }
    assert client.post("/decide", json=make_session_start("S-RU", rules=initial_rules)).status_code == 200

    # Failed RULES_UPDATE (missing default -> CompilationError) -> 422, consumes seq=2, preserves R-1
    bad_update = {
        "session_id": "S-RU",
        "seq": 2,
        "type": "RULES_UPDATE",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "rules": {"version": "R-BAD"},
    }
    r_fail = client.post("/decide", json=bad_update)
    assert r_fail.status_code == 422
    assert r_fail.json() == {"error": "COMPILATION_FAILED"}

    # Duplicate of failed RULES_UPDATE gets exact same 422
    r_dup = client.post("/decide", json=bad_update)
    assert r_dup.status_code == 422
    assert r_dup.json() == {"error": "COMPILATION_FAILED"}

    # Previous ruleset R-1 is still active on seq=3
    r_tx = client.post("/decide", json=make_transfer("S-RU", seq=3, amount=60000))
    assert r_tx.status_code == 200
    assert r_tx.json()["decision"] == "HOLD"
    assert r_tx.json()["matched_rules"] == ["R-OLD"]

    # Successful RULES_UPDATE on seq=4 replaces active ruleset
    good_update = {
        "session_id": "S-RU",
        "seq": 4,
        "type": "RULES_UPDATE",
        "ts": "2026-12-10T22:12:00+06:00",
        "received_at": "2026-12-10T22:12:00+06:00",
        "rules": {
            "version": "R-2",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-NEW",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 5000 Taka or more, then decline it as mule activity, and don't check any further rules.",
                }
            ],
        },
    }
    r_ok = client.post("/decide", json=good_update)
    assert r_ok.status_code == 200
    assert r_ok.json()["decision"] == "ACK"

    r_tx2 = client.post("/decide", json=make_transfer("S-RU", seq=5, amount=6000))
    assert r_tx2.json()["decision"] == "DECLINE"
    assert r_tx2.json()["matched_rules"] == ["R-NEW"]


# ---------------------------------------------------------------------------
# 19. Concurrent Withdrawals (30 concurrent requests, zero double-spend)
# ---------------------------------------------------------------------------


def test_concurrent_withdrawals_prevent_negative_balance(client: TestClient):
    start = make_session_start(
        "S-CONC",
        accounts=[{"account_id": "A-100", "customer_id": "C-100", "balance": 10000}],
        gap_timeout_ms=500,
    )
    assert client.post("/decide", json=start).status_code == 200

    events = [
        make_transfer(
            "S-CONC",
            seq=i + 2,
            amount=1000,
            ts=f"2026-12-10T22:10:{i:02d}+06:00",
        )
        for i in range(30)
    ]

    def send_one(ev: Dict[str, Any]):
        return client.post("/decide", json=ev)

    with ThreadPoolExecutor(max_workers=15) as pool:
        responses = list(pool.map(send_one, events))

    assert all(r.status_code == 200 for r in responses)
    decisions = [r.json()["decision"] for r in responses]
    assert decisions.count("APPROVE") == 10
    assert decisions.count("DECLINE") == 20
    for r in responses:
        if r.json()["decision"] == "DECLINE":
            assert r.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]

    session = get_session("S-CONC")
    assert get_available_balance(session, "A-100") == 0
    assert get_account_balance(session, "A-100") == 0


# ---------------------------------------------------------------------------
# 20. Out-of-Order, Duplicates, 409 Errors, and Full Night 0 HTTP End-to-End
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_out_of_order_duplicates_and_409_errors():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        r1 = await ac.post("/decide", json=make_session_start("S-OOO", gap_timeout_ms=300))
        assert r1.status_code == 200

        ev2 = make_transfer("S-OOO", seq=2, amount=10000, ts="2026-12-10T22:01:00+06:00")
        ev3 = make_transfer("S-OOO", seq=3, amount=20000, ts="2026-12-10T22:02:00+06:00")

        async def send_ev2_delayed():
            await asyncio.sleep(0.05)
            return await ac.post("/decide", json=ev2)

        r3, r2 = await asyncio.gather(
            ac.post("/decide", json=ev3),
            send_ev2_delayed(),
        )
        assert r2.status_code == 200 and r2.json()["balance_after"] == 90000
        assert r3.status_code == 200 and r3.json()["balance_after"] == 70000

        # Duplicate replay
        r2_dup = await ac.post("/decide", json=ev2)
        assert r2_dup.status_code == 200
        assert r2_dup.json() == r2.json()
        assert get_available_balance(get_session("S-OOO"), "A-100") == 70000

        # PAYLOAD_MISMATCH
        ev2_diff = dict(ev2, amount=9999)
        r_mis = await ac.post("/decide", json=ev2_diff)
        assert r_mis.status_code == 409
        assert r_mis.json() == {"error": "PAYLOAD_MISMATCH"}

        # Dropped seq 4 -> gap timeout -> late seq 4 gets STALE_SEQ
        ev5 = make_transfer("S-OOO", seq=5, amount=5000, ts="2026-12-10T22:05:00+06:00")
        r5 = await ac.post("/decide", json=ev5)
        assert r5.status_code == 200
        assert r5.json()["balance_after"] == 65000

        ev4_late = make_transfer("S-OOO", seq=4, amount=5000, ts="2026-12-10T22:04:00+06:00")
        r4_stale = await ac.post("/decide", json=ev4_late)
        assert r4_stale.status_code == 409
        assert r4_stale.json() == {"error": "STALE_SEQ"}


@pytest.mark.asyncio
async def test_night_0_full_http_end_to_end():
    """Replay the official Night_Watch_Night_0.json fixture over POST /decide,
    including the concurrent out-of-order [4, 3] wave, and verify every graded field."""
    fixture_path = Path(__file__).parent / "fixtures" / "Night_Watch_Night_0.json"
    night0 = json.loads(fixture_path.read_text(encoding="utf-8"))
    deliveries = night0["deliveries"]
    by_seq = {d["event"]["seq"]: d for d in deliveries}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        # seq 1 & 2 sequential
        for seq in (1, 2):
            d = by_seq[seq]
            r = await ac.post("/decide", json=d["event"])
            assert r.status_code == d["status"]
            assert r.json() == d["body"]

        # Out-of-order wave [4, 3]
        async def send_seq3_after_stagger():
            await asyncio.sleep(0.05)
            return await ac.post("/decide", json=by_seq[3]["event"])

        r4, r3 = await asyncio.gather(
            ac.post("/decide", json=by_seq[4]["event"]),
            send_seq3_after_stagger(),
        )
        assert r4.status_code == by_seq[4]["status"] and r4.json() == by_seq[4]["body"]
        assert r3.status_code == by_seq[3]["status"] and r3.json() == by_seq[3]["body"]

        # seq 5 (RULES_UPDATE), seq 6 (TRANSFER), seq 7 (SESSION_END)
        for seq in (5, 6, 7):
            d = by_seq[seq]
            r = await ac.post("/decide", json=d["event"])
            assert r.status_code == d["status"]
            got = r.json()
            expected = d["body"]
            assert got["decision"] == expected["decision"]
            assert got["reason_codes"] == expected["reason_codes"]
            assert got["matched_rules"] == expected["matched_rules"]
            assert got["actions"] == expected["actions"]
            if "balance_after" in expected:
                assert got["balance_after"] == expected["balance_after"]
            if "facts" in expected:
                assert got["facts"] == expected["facts"]
            if "explanation" in expected:
                assert isinstance(got["explanation"], str) and len(got["explanation"]) > 0
