"""Event processing, classification, and per-session history store (Section A).

Implements:
- process_event(event)
- classify_event(event)
- is_money_event(event), is_money_in_event(event), is_money_out_event(event), is_non_money_event(event)
- add_event_to_history(event)
- get_event_history(session_id)
- get_customer_history(customer_id)
- get_account_history(account_id)
- get_device_history(device_id)
- get_counterparty_history(account_id)
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Optional

from app.event_processor.features import FactResolver, get_nested
from app.models.interfaces import (
    EVENT_TYPES,
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    MONEY_TYPES,
    CompilationError,
    CompiledRuleset,
    EvalResult,
    RuleOutcome,
)
from app.rule_engine.compiler import compile_ruleset
from app.rule_engine.evaluator import evaluate

_ACK_RESPONSE: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}

_HISTORY_LOCK = threading.RLock()
_SESSION_HISTORY: dict[str, list[dict[str, Any]]] = {}
_SESSION_SEEN_SEQS: dict[str, set[int]] = {}
_SESSION_RULESETS: dict[str, CompiledRuleset] = {}


def clear_session_history(session_id: Optional[str] = None) -> None:
    """Clear stored history and active rulesets (for one session, or all if session_id is None)."""
    with _HISTORY_LOCK:
        if session_id is None:
            _SESSION_HISTORY.clear()
            _SESSION_SEEN_SEQS.clear()
            _SESSION_RULESETS.clear()
        else:
            _SESSION_HISTORY.pop(session_id, None)
            _SESSION_SEEN_SEQS.pop(session_id, None)
            _SESSION_RULESETS.pop(session_id, None)


def get_active_ruleset(session_id: str) -> Optional[CompiledRuleset]:
    """Return the currently active CompiledRuleset for a session, if any."""
    with _HISTORY_LOCK:
        return _SESSION_RULESETS.get(session_id)


def set_active_ruleset(session_id: str, compiled: CompiledRuleset) -> None:
    """Set the active CompiledRuleset for a session."""
    with _HISTORY_LOCK:
        _SESSION_RULESETS[session_id] = compiled


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def classify_event(event: Mapping[str, Any]) -> Optional[str]:
    """Identify the event type, returning None if missing or unknown."""
    ev_type = event.get("type")
    if isinstance(ev_type, str) and ev_type in EVENT_TYPES:
        return ev_type
    return None


def is_money_in_event(event: Mapping[str, Any]) -> bool:
    """Return True for SALARY_CREDIT and REMITTANCE_IN."""
    return event.get("type") in MONEY_IN_TYPES


def is_money_out_event(event: Mapping[str, Any]) -> bool:
    """Return True for money-out events (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY)."""
    return event.get("type") in MONEY_OUT_TYPES


def is_money_event(event: Mapping[str, Any]) -> bool:
    """Return True if the event carries money (money-in or money-out)."""
    return event.get("type") in MONEY_TYPES


def is_non_money_event(event: Mapping[str, Any]) -> bool:
    """Return True for valid non-money events."""
    ev_type = classify_event(event)
    return ev_type is not None and ev_type not in MONEY_TYPES


# ---------------------------------------------------------------------------
# Per-session history storage and filtered queries
# ---------------------------------------------------------------------------

def add_event_to_history(event: Mapping[str, Any]) -> None:
    """Add a valid, non-duplicate processed event to its session's history (in seq order)."""
    session_id = event.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("Event must carry a non-empty string session_id")

    seq = event.get("seq")
    with _HISTORY_LOCK:
        seen = _SESSION_SEEN_SEQS.setdefault(session_id, set())
        if isinstance(seq, int) and not isinstance(seq, bool):
            if seq in seen:
                return
            seen.add(seq)
        hist = _SESSION_HISTORY.setdefault(session_id, [])
        hist.append(dict(event))
        # Maintain seq order if events carry integer seq
        if len(hist) >= 2:
            prev_seq = hist[-2].get("seq")
            if (
                isinstance(seq, int)
                and not isinstance(seq, bool)
                and isinstance(prev_seq, int)
                and not isinstance(prev_seq, bool)
                and seq < prev_seq
            ):
                hist.sort(key=lambda e: e.get("seq", 0))


def get_event_history(session_id: str) -> list[dict[str, Any]]:
    """Retrieve a snapshot list of the session's processed history in seq order."""
    with _HISTORY_LOCK:
        return list(_SESSION_HISTORY.get(session_id, ()))


def _iter_history(session_id: Optional[str]) -> list[dict[str, Any]]:
    with _HISTORY_LOCK:
        if session_id is not None:
            return list(_SESSION_HISTORY.get(session_id, ()))
        combined: list[dict[str, Any]] = []
        for hist in _SESSION_HISTORY.values():
            combined.extend(hist)
        return combined


def get_customer_history(
    customer_id: str,
    session_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve processed events for a customer (scoped to session_id when provided)."""
    return [
        ev
        for ev in _iter_history(session_id)
        if get_nested(ev, "customer.id") == customer_id
    ]


def get_account_history(
    account_id: str,
    session_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve processed events for an account (scoped to session_id when provided)."""
    return [
        ev
        for ev in _iter_history(session_id)
        if ev.get("account_id") == account_id
    ]


def get_device_history(
    device_id: str,
    session_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve processed events associated with a device (scoped to session_id when provided)."""
    return [
        ev
        for ev in _iter_history(session_id)
        if ev.get("device_id") == device_id
    ]


def get_counterparty_history(
    account_id: str,
    session_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve processed TRANSFER events associated with a payee account_id."""
    return [
        ev
        for ev in _iter_history(session_id)
        if ev.get("type") == "TRANSFER"
        and get_nested(ev, "counterparty.account_id") == account_id
    ]


# ---------------------------------------------------------------------------
# Main event-processing entrypoint
# ---------------------------------------------------------------------------

def process_event(
    event: Mapping[str, Any],
    *,
    ruleset: Optional[CompiledRuleset] = None,
    state: Any = None,
    money_handler: Optional[Callable[[Mapping[str, Any], Callable[[], EvalResult]], dict[str, Any]]] = None,
    on_session_start: Optional[Callable[[Mapping[str, Any], Optional[CompiledRuleset]], None]] = None,
    on_rules_update: Optional[Callable[[Mapping[str, Any], CompiledRuleset], None]] = None,
    on_analyst_verdict: Optional[Callable[[Mapping[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Process one valid, in-order event and record it in session history.

    - SESSION_START: compiles config.rules (on CompilationError, installs empty ruleset
      with the ruleset's default per Rule Language §1.8 and re-raises CompilationError).
    - RULES_UPDATE: compiles rules (on CompilationError, preserves previous ruleset
      per Rule Language §1.8 and re-raises CompilationError).
    - Money-in events: delegates to money_handler if given, else returns APPROVE/NONE.
    - Money-out events: evaluates against prior history (before adding current event
      to history) via FactResolver + evaluate, or delegates to money_handler(event, eval_fn).
    - Non-money events: records in history and returns standard ACK.
    """
    ev_type = classify_event(event)
    if ev_type is None:
        raise ValueError(f"Unknown event type: {event.get('type')!r}")

    session_id = str(event.get("session_id", ""))

    if ev_type == "SESSION_START":
        config = event.get("config") or {}
        raw_rules = config.get("rules")
        try:
            compiled = compile_ruleset(raw_rules)
        except CompilationError:
            # Rule Language §1.8: night still exists with config/accounts, no rules (uses default)
            default_raw = (raw_rules or {}).get("default", {"decision": "APPROVE", "reason": "NONE"})
            fallback_empty = CompiledRuleset(
                version=str((raw_rules or {}).get("version", "")),
                default=RuleOutcome.from_dict(default_raw),
                rules=[],
                fact_names=[],
            )
            set_active_ruleset(session_id, fallback_empty)
            if on_session_start is not None:
                on_session_start(event, fallback_empty)
            add_event_to_history(event)
            raise
        set_active_ruleset(session_id, compiled)
        if on_session_start is not None:
            on_session_start(event, compiled)
        add_event_to_history(event)
        return dict(_ACK_RESPONSE)

    if ev_type == "RULES_UPDATE":
        raw_rules = event.get("rules")
        try:
            compiled = compile_ruleset(raw_rules)
        except CompilationError:
            # Rule Language §1.8: previous ruleset stays in force; event still takes its seq turn
            add_event_to_history(event)
            raise
        set_active_ruleset(session_id, compiled)
        if on_rules_update is not None:
            on_rules_update(event, compiled)
        add_event_to_history(event)
        return dict(_ACK_RESPONSE)

    if ev_type == "ANALYST_VERDICT":
        if on_analyst_verdict is not None:
            on_analyst_verdict(event)
        add_event_to_history(event)
        return dict(_ACK_RESPONSE)

    if is_non_money_event(event):
        add_event_to_history(event)
        return dict(_ACK_RESPONSE)

    # Money-in events: no rule evaluation (Problem Statement §10.2 step 1)
    if is_money_in_event(event):
        if money_handler is not None:
            response = money_handler(
                event,
                lambda: EvalResult(
                    decision="APPROVE",
                    reason_codes=["NONE"],
                    matched_rules=[],
                    freeze_requested=False,
                    facts={},
                    explanation="Money coming in approved.",
                ),
            )
        else:
            response = {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "explanation": "Money coming in approved.",
            }
        add_event_to_history(event)
        return response

    # Money-out events: evaluate using history BEFORE appending current event
    prior_history = get_event_history(session_id)
    active = ruleset if ruleset is not None else get_active_ruleset(session_id)
    if active is None:
        active = CompiledRuleset(
            version="",
            default=RuleOutcome("APPROVE", "NONE"),
            rules=[],
            fact_names=[],
        )

    def _run_rule_engine() -> EvalResult:
        resolver = FactResolver(event, prior_history, state)
        return evaluate(active, resolver)

    if money_handler is not None:
        response = money_handler(event, _run_rule_engine)
    else:
        eval_res = _run_rule_engine()
        actions = (
            [{"type": "FREEZE", "account_id": event["account_id"]}]
            if eval_res.freeze_requested and "account_id" in event
            else []
        )
        response = {
            "decision": eval_res.decision,
            "reason_codes": eval_res.reason_codes,
            "matched_rules": eval_res.matched_rules,
            "actions": actions,
            "facts": eval_res.facts,
            "explanation": eval_res.explanation,
        }

    add_event_to_history(event)
    return response
