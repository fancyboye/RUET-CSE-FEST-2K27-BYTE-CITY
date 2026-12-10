"""Member 3: Hold lifecycle and Dhaka-hour hold capacity management."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.models.schemas import Decision, EventType, HoldStatus, Rail, ReasonCode, Verdict

DHAKA_TZ = timezone(timedelta(hours=6))


def _get_lock(session: Any):
    lock = getattr(session, "lock", None)
    if lock is None and isinstance(session, dict):
        lock = session.get("lock")
    return lock if lock is not None else nullcontext()


def _get_holds(session: Any) -> Dict[int, Dict[str, Any]]:
    if isinstance(session, dict):
        return session["holds"]
    return session.holds


def _get_hold_counts(session: Any) -> Dict[str, int]:
    if isinstance(session, dict):
        return session["hold_counts_by_hour"]
    return session.hold_counts_by_hour


def _get_hold_capacity_limit(session: Any) -> int:
    if isinstance(session, dict):
        return int(session["hold_capacity_per_hour"])
    return int(session.hold_capacity_per_hour)


def get_hold_hour(ts: str) -> str:
    """Return the Dhaka-time hour bucket (YYYY-MM-DDTHH) for an ISO timestamp."""
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=DHAKA_TZ)
    dhaka_dt = dt.astimezone(DHAKA_TZ)
    return dhaka_dt.strftime("%Y-%m-%dT%H")


def get_hold_count_for_hour(session: Any, hour_key: str) -> int:
    """Return the number of final HOLDs already consumed in `hour_key`."""
    with _get_lock(session):
        return _get_hold_counts(session).get(hour_key, 0)


def check_hold_capacity(session: Any, ts: str) -> bool:
    """Return True if another HOLD can be accepted in the event's Dhaka hour."""
    with _get_lock(session):
        hour_key = get_hold_hour(ts)
        limit = _get_hold_capacity_limit(session)
        return get_hold_count_for_hour(session, hour_key) < limit


def record_hold_capacity(session: Any, ts: str) -> int:
    """Consume one unit of hold capacity for the event's Dhaka hour (never restored)."""
    with _get_lock(session):
        hour_key = get_hold_hour(ts)
        counts = _get_hold_counts(session)
        counts[hour_key] = counts.get(hour_key, 0) + 1
        return counts[hour_key]


def create_hold(
    session: Any,
    event: Dict[str, Any],
    decision_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create and store a hold record for a final HOLD on a money-out event."""
    seq = int(event["seq"])
    event_type = event["type"]
    is_transfer = event_type == EventType.TRANSFER.value
    rail = event.get("rail") if is_transfer else None
    counterparty = event.get("counterparty") if is_transfer else None
    counterparty_account_id = counterparty.get("account_id") if isinstance(counterparty, dict) else None
    is_internal = bool(is_transfer and rail == Rail.INTERNAL.value)

    hold_record: Dict[str, Any] = {
        "seq": seq,
        "account_id": event["account_id"],
        "amount": int(event["amount"]),
        "event_type": event_type,
        "event": deepcopy(event),
        "rail": rail,
        "counterparty_account_id": counterparty_account_id,
        "is_internal": is_internal,
        "status": HoldStatus.OPEN.value,
        "created_at": event["ts"],
        "resolved_at": None,
        "resolution": None,
        "decision_info": deepcopy(decision_info) if decision_info is not None else {},
    }

    with _get_lock(session):
        _get_holds(session)[seq] = hold_record
    return hold_record


def get_hold(session: Any, seq: int) -> Optional[Dict[str, Any]]:
    """Retrieve a hold record by its original event sequence number."""
    with _get_lock(session):
        return _get_holds(session).get(int(seq))


def is_hold_open(session: Any, seq: int) -> bool:
    """Return True if a hold exists for `seq` and is currently OPEN."""
    with _get_lock(session):
        hold = _get_holds(session).get(int(seq))
        return hold is not None and hold.get("status") == HoldStatus.OPEN.value


def resolve_hold(
    session: Any,
    seq: int,
    verdict: str,
    resolved_ts: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Mark an open hold as RELEASED (FRAUD) or CAPTURED (LEGIT)."""
    with _get_lock(session):
        hold = _get_holds(session).get(int(seq))
        if hold is None or hold.get("status") != HoldStatus.OPEN.value:
            return None

        if verdict == Verdict.FRAUD.value:
            hold["status"] = HoldStatus.RELEASED.value
        elif verdict == Verdict.LEGIT.value:
            hold["status"] = HoldStatus.CAPTURED.value
        else:
            raise ValueError(f"Invalid hold resolution verdict: {verdict!r}")

        hold["resolution"] = verdict
        hold["resolved_at"] = resolved_ts
        return hold


def apply_hold_capacity_rule(
    session: Any,
    event: Dict[str, Any],
    decision: str,
    reason_codes: List[str],
    matched_rules: List[str],
) -> Tuple[str, List[str], List[str]]:
    """Apply Step 5 of the decision pipeline (hold capacity check)."""
    if decision != Decision.HOLD.value:
        return decision, list(reason_codes), list(matched_rules)

    with _get_lock(session):
        if check_hold_capacity(session, event["ts"]):
            record_hold_capacity(session, event["ts"])
            return Decision.HOLD.value, list(reason_codes), list(matched_rules)

        return (
            Decision.APPROVE.value,
            [ReasonCode.HOLD_CAPACITY_EXCEEDED.value],
            list(matched_rules),
        )
