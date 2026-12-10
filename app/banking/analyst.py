"""Member 3: Analyst verdict processing (FRAUD / LEGIT)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, Optional, Set

from app.banking.holds import get_hold, is_hold_open, resolve_hold
from app.banking.ledger import (
    capture_reserved_funds,
    credit_account,
    release_reserved_funds,
)
from app.models.schemas import EventType, VALID_VERDICTS, Verdict


def _get_lock(session: Any):
    lock = getattr(session, "lock", None)
    if lock is None and isinstance(session, dict):
        lock = session.get("lock")
    return lock if lock is not None else nullcontext()


def _get_fraud_counterparties(session: Any) -> Set[str]:
    if isinstance(session, dict):
        return session["fraud_counterparties"]
    return session.fraud_counterparties


def _get_events_by_seq(session: Any) -> Dict[int, Dict[str, Any]]:
    if isinstance(session, dict):
        return session["events_by_seq"]
    return session.events_by_seq


def validate_verdict(verdict: Any) -> bool:
    """Return True if `verdict` is a valid analyst verdict (FRAUD or LEGIT)."""
    return isinstance(verdict, str) and verdict in VALID_VERDICTS


def get_referenced_event(session: Any, ref_seq: int) -> Optional[Dict[str, Any]]:
    """Look up an earlier processed event by its sequence number."""
    with _get_lock(session):
        return _get_events_by_seq(session).get(int(ref_seq))


def mark_counterparty_as_fraud(session: Any, counterparty_account_id: str) -> None:
    """Permanently mark a payee account_id as confirmed fraud for this session."""
    if not counterparty_account_id:
        return
    with _get_lock(session):
        _get_fraud_counterparties(session).add(counterparty_account_id)


def check_counterparty_fraud(session: Any, counterparty_account_id: Optional[str]) -> bool:
    """Return True if `counterparty_account_id` has been confirmed as fraud in this session."""
    if not counterparty_account_id:
        return False
    with _get_lock(session):
        return counterparty_account_id in _get_fraud_counterparties(session)


def apply_fraud_verdict(
    session: Any,
    ref_seq: int,
    referenced_event: Optional[Dict[str, Any]],
    verdict_ts: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply a FRAUD verdict to `ref_seq`."""
    result: Dict[str, Any] = {
        "ref_seq": int(ref_seq),
        "verdict": Verdict.FRAUD.value,
        "money_effect": False,
        "counterparty_marked": False,
    }

    with _get_lock(session):
        if is_hold_open(session, ref_seq):
            hold = get_hold(session, ref_seq)
            if hold is not None:
                release_reserved_funds(session, hold["account_id"], hold["amount"])
                resolve_hold(session, ref_seq, Verdict.FRAUD.value, resolved_ts=verdict_ts)
                result["money_effect"] = True

        if referenced_event is not None and referenced_event.get("type") == EventType.TRANSFER.value:
            counterparty = referenced_event.get("counterparty")
            if isinstance(counterparty, dict) and counterparty.get("account_id"):
                mark_counterparty_as_fraud(session, counterparty["account_id"])
                result["counterparty_marked"] = True

    return result


def apply_legit_verdict(
    session: Any,
    ref_seq: int,
    referenced_event: Optional[Dict[str, Any]],
    verdict_ts: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply a LEGIT verdict to `ref_seq`."""
    result: Dict[str, Any] = {
        "ref_seq": int(ref_seq),
        "verdict": Verdict.LEGIT.value,
        "money_effect": False,
        "receiver_credited": False,
    }

    with _get_lock(session):
        if is_hold_open(session, ref_seq):
            hold = get_hold(session, ref_seq)
            if hold is not None:
                capture_reserved_funds(session, hold["account_id"], hold["amount"])
                if hold.get("is_internal") and hold.get("counterparty_account_id"):
                    credit_account(session, hold["counterparty_account_id"], hold["amount"])
                    result["receiver_credited"] = True
                resolve_hold(session, ref_seq, Verdict.LEGIT.value, resolved_ts=verdict_ts)
                result["money_effect"] = True

    return result


def process_analyst_verdict(session: Any, event: Dict[str, Any]) -> Dict[str, Any]:
    """Process an ANALYST_VERDICT event atomically within the session."""
    ref_seq = int(event["ref_seq"])
    verdict = event["verdict"]
    verdict_ts = event.get("ts")

    if not validate_verdict(verdict):
        raise ValueError(f"Invalid analyst verdict: {verdict!r}")

    with _get_lock(session):
        referenced_event = get_referenced_event(session, ref_seq)
        if verdict == Verdict.FRAUD.value:
            return apply_fraud_verdict(session, ref_seq, referenced_event, verdict_ts=verdict_ts)
        return apply_legit_verdict(session, ref_seq, referenced_event, verdict_ts=verdict_ts)
