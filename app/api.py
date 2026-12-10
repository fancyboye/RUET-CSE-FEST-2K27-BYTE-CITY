"""Member 3: HTTP endpoints, request validation, session management, and pipeline orchestration.

Directly integrates:
- Member 1 (`app.rule_engine`): `compile_ruleset`, `evaluate`
- Member 2 (`app.event_processor`): `ordering.receive_event`, `history`, `features.FactResolver`
- Member 3 (`app.banking`): `ledger`, `holds`, `analyst`, `freeze`
"""

from __future__ import annotations

import json
import re
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import anyio
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from app.banking.analyst import process_analyst_verdict
from app.banking.freeze import apply_freeze_action, check_frozen_account
from app.banking.holds import apply_hold_capacity_rule, create_hold
from app.banking.ledger import (
    apply_money_decision,
    check_sufficient_funds,
    get_available_balance,
    process_money_in,
)
from app.event_processor import history as event_history
from app.event_processor import ordering as event_ordering
from app.event_processor.features import FactResolver
from app.models.schemas import (
    CompilationError,
    CompiledRuleset,
    Decision,
    ErrorCode,
    EventType,
    MONEY_EVENT_TYPES,
    MONEY_IN_TYPES,
    Rail,
    ReasonCode,
    RuleOutcome,
    SessionStateSnapshot,
    VALID_AGE_BANDS,
    VALID_CUSTOMER_SEGMENTS,
    VALID_ENTRY_MODES,
    VALID_EVENT_TYPES,
    VALID_RAILS,
    VALID_VERDICTS,
)
from app.rule_engine.compiler import compile_ruleset
from app.rule_engine.evaluator import evaluate

router = APIRouter()

_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_THREAD_LIMITER = anyio.CapacityLimiter(256)


# ---------------------------------------------------------------------------
# Validation Error & Session State
# ---------------------------------------------------------------------------


class APIValidationError(Exception):
    """Structured HTTP validation error with exact status and error code."""

    def __init__(self, status_code: int, error_code: str) -> None:
        super().__init__(error_code)
        self.status_code = status_code
        self.error_code = error_code


@dataclass
class SessionState:
    """Isolated per-session banking and runtime state."""

    session_id: str
    night_start: str
    night_end: str
    hold_capacity_per_hour: int
    gap_timeout_ms: int
    accounts: Dict[str, Dict[str, Any]]
    active_ruleset: CompiledRuleset
    holds: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    hold_counts_by_hour: Dict[str, int] = field(default_factory=dict)
    frozen_accounts: Set[str] = field(default_factory=set)
    fraud_counterparties: Set[str] = field(default_factory=set)
    events_by_seq: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    responses_by_seq: Dict[int, Tuple[int, Dict[str, Any]]] = field(default_factory=dict)
    active: bool = True
    lock: threading.RLock = field(default_factory=threading.RLock)


_sessions_lock = threading.RLock()
_sessions: Dict[str, SessionState] = {}


# ---------------------------------------------------------------------------
# Session Management Functions
# ---------------------------------------------------------------------------


def initialize_accounts(accounts_config: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Build isolated per-account balance records from config.accounts."""
    accounts: Dict[str, Dict[str, Any]] = {}
    for acc in accounts_config:
        account_id = acc["account_id"]
        opening = int(acc["balance"])
        accounts[account_id] = {
            "account_id": account_id,
            "customer_id": acc["customer_id"],
            "opening_balance": opening,
            "balance": opening,
            "reserved": 0,
        }
    return accounts


def initialize_session_rules(raw_rules: Mapping[str, Any]) -> Tuple[CompiledRuleset, bool]:
    """Compile a ruleset using Member 1's compiler.

    Returns (CompiledRuleset, True) on success.
    On CompilationError, returns a fallback empty-rules CompiledRuleset preserving
    the ruleset's `default` outcome, and False.
    """
    try:
        compiled = compile_ruleset(raw_rules)
        return compiled, True
    except (CompilationError, Exception):
        default_raw = raw_rules.get("default") if isinstance(raw_rules, Mapping) else None
        if isinstance(default_raw, Mapping):
            default_outcome = RuleOutcome(
                decision=str(default_raw.get("decision", Decision.APPROVE.value)),
                reason=str(default_raw.get("reason", ReasonCode.NONE.value)),
            )
        else:
            default_outcome = RuleOutcome(
                decision=Decision.APPROVE.value,
                reason=ReasonCode.NONE.value,
            )
        version = str(raw_rules.get("version", "fallback")) if isinstance(raw_rules, Mapping) else "fallback"
        fallback = CompiledRuleset(version=version, default=default_outcome, rules=[], fact_names=[])
        return fallback, False


def initialize_session_history(session_id: str) -> None:
    """Initialize isolated event history in Member 2's history module."""
    event_history.clear_session_history(session_id)


def create_session(event: Mapping[str, Any]) -> Tuple[SessionState, bool]:
    """Create and register a new isolated session from a SESSION_START event.

    Even if rule compilation fails (422), the session exists with its config,
    accounts, and fallback empty ruleset per Rule Language Section 1.8.
    """
    session_id = str(event["session_id"])
    config = event["config"]

    accounts = initialize_accounts(config["accounts"])
    compiled_rules, rules_ok = initialize_session_rules(config["rules"])
    gap_timeout_ms = int(config["gap_timeout_ms"])

    session = SessionState(
        session_id=session_id,
        night_start=str(config["night_start"]),
        night_end=str(config["night_end"]),
        hold_capacity_per_hour=int(config["hold_capacity_per_hour"]),
        gap_timeout_ms=gap_timeout_ms,
        accounts=accounts,
        active_ruleset=compiled_rules,
    )

    with _sessions_lock:
        _sessions[session_id] = session

    initialize_session_history(session_id)
    event_history.set_active_ruleset(session_id, compiled_rules)
    event_ordering.configure_session_ordering(session_id, gap_timeout_ms=gap_timeout_ms)
    return session, rules_ok


def get_session(session_id: str) -> Optional[SessionState]:
    """Return the SessionState for `session_id`, or None if unknown."""
    with _sessions_lock:
        return _sessions.get(session_id)


def update_session_state(
    session: SessionState,
    seq: int,
    event: Mapping[str, Any],
    status_code: int,
    response_body: Dict[str, Any],
) -> None:
    """Atomically store a processed event and its final response under `seq`."""
    ev_copy = deepcopy(dict(event))
    with session.lock:
        session.events_by_seq[int(seq)] = ev_copy
        session.responses_by_seq[int(seq)] = (status_code, deepcopy(response_body))
    event_history.add_event_to_history(ev_copy)


def close_session(session_id: str) -> bool:
    """Mark a session as closed (inactive) upon SESSION_END while keeping state for duplicates."""
    session = get_session(session_id)
    if session is None:
        return False
    with session.lock:
        session.active = False
    return True


def remove_session(session_id: str) -> bool:
    """Completely remove a session and its associated history/ordering state."""
    with _sessions_lock:
        removed = _sessions.pop(session_id, None)
    event_history.clear_session_history(session_id)
    event_ordering.reset_ordering_state(session_id)
    return removed is not None


def is_session_active(session_id: str) -> bool:
    """Return True if the session exists and has not been closed."""
    session = get_session(session_id)
    if session is None:
        return False
    with session.lock:
        return session.active


def clear_all_sessions() -> None:
    """Helper for test cleanup: remove all active and closed sessions."""
    with _sessions_lock:
        _sessions.clear()
    event_history.clear_session_history()
    event_ordering.reset_ordering_state()


# ---------------------------------------------------------------------------
# Response & Explanation Builders
# ---------------------------------------------------------------------------


def build_error_response(status_code: int, error_code: str) -> JSONResponse:
    """Build a strict JSON error response: {"error": "<CODE>"}."""
    return JSONResponse(status_code=status_code, content={"error": error_code})


def build_explanation(
    decision: str,
    reason_codes: List[str],
    matched_rules: List[str],
    facts: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a concise, human-readable explanation faithful to rules and facts."""
    reasons_str = ", ".join(reason_codes) if reason_codes else ReasonCode.NONE.value
    if matched_rules:
        rules_str = ", ".join(matched_rules)
        prefix = f"{decision} by {rules_str} ({reasons_str})"
    else:
        prefix = f"{decision} ({reasons_str})"

    if facts:
        fact_parts = []
        for k, v in facts.items():
            if isinstance(v, bool):
                v_str = "true" if v else "false"
            elif v is None:
                v_str = "null"
            else:
                v_str = str(v)
            fact_parts.append(f"{k}={v_str}")
        return f"{prefix}; facts: {', '.join(fact_parts)}."
    return f"{prefix}."


def build_success_response(
    decision: str,
    reason_codes: List[str],
    matched_rules: Optional[List[str]] = None,
    actions: Optional[List[Dict[str, str]]] = None,
    balance_after: Optional[int] = None,
    facts: Optional[Dict[str, Any]] = None,
    explanation: Optional[str] = None,
    include_facts: bool = False,
) -> Dict[str, Any]:
    """Construct a schema-compliant 200 OK response payload."""
    body: Dict[str, Any] = {
        "decision": decision,
        "reason_codes": list(reason_codes) if reason_codes else [ReasonCode.NONE.value],
        "matched_rules": list(matched_rules) if matched_rules is not None else [],
        "actions": list(actions) if actions is not None else [],
    }
    if balance_after is not None:
        body["balance_after"] = int(balance_after)
    if include_facts and facts is not None:
        body["facts"] = facts
    if explanation is not None:
        body["explanation"] = explanation
    return body


# ---------------------------------------------------------------------------
# Request Parsing & Strict Validation
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_timestamp(val: Any) -> bool:
    if not isinstance(val, str) or not _TIMESTAMP_RE.match(val):
        return False
    try:
        datetime.fromisoformat(val)
        return True
    except ValueError:
        return False


def _is_valid_date(val: Any) -> bool:
    if not isinstance(val, str) or not _DATE_RE.match(val):
        return False
    try:
        date.fromisoformat(val)
        return True
    except ValueError:
        return False


def _require_key(obj: Dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise APIValidationError(400, ErrorCode.MISSING_FIELD.value)
    return obj[key]


def _require_str(obj: Dict[str, Any], key: str, non_empty: bool = False) -> str:
    val = _require_key(obj, key)
    if not isinstance(val, str) or (non_empty and not val):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    return val


def _require_pos_int(obj: Dict[str, Any], key: str) -> int:
    val = _require_key(obj, key)
    if not _is_strict_int(val) or val <= 0:
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    return val


def _require_nonneg_int(obj: Dict[str, Any], key: str) -> int:
    val = _require_key(obj, key)
    if not _is_strict_int(val) or val < 0:
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    return val


def _require_timestamp(obj: Dict[str, Any], key: str) -> str:
    val = _require_key(obj, key)
    if not _is_valid_timestamp(val):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    return val


def _validate_customer(event: Dict[str, Any]) -> None:
    customer = _require_key(event, "customer")
    if not isinstance(customer, dict):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    _require_str(customer, "id", non_empty=True)
    seg = _require_str(customer, "segment")
    if seg not in VALID_CUSTOMER_SEGMENTS:
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    age_band = _require_str(customer, "age_band")
    if age_band not in VALID_AGE_BANDS:
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    _require_nonneg_int(customer, "account_age_days")
    _require_nonneg_int(customer, "last_active_days")
    _require_nonneg_int(customer, "avg_monthly_out")
    _require_str(customer, "home_geo", non_empty=True)


def _validate_counterparty(event: Dict[str, Any]) -> Dict[str, Any]:
    cp = _require_key(event, "counterparty")
    if not isinstance(cp, dict):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    _require_str(cp, "account_id", non_empty=True)
    _require_str(cp, "bank", non_empty=True)
    _require_str(cp, "name", non_empty=True)
    if "first_seen" not in cp:
        raise APIValidationError(400, ErrorCode.MISSING_FIELD.value)
    if cp["first_seen"] is not None and not _is_valid_date(cp["first_seen"]):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    return cp


def _validate_beneficiary(event: Dict[str, Any]) -> None:
    ben = _require_key(event, "beneficiary")
    if not isinstance(ben, dict):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    _require_str(ben, "account_id", non_empty=True)
    _require_str(ben, "bank", non_empty=True)
    _require_str(ben, "name", non_empty=True)


def _validate_merchant(event: Dict[str, Any]) -> None:
    merchant = _require_key(event, "merchant")
    if not isinstance(merchant, dict):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    _require_str(merchant, "id", non_empty=True)
    _require_str(merchant, "category", non_empty=True)
    _require_str(merchant, "country", non_empty=True)


def _validate_optional_memo(event: Dict[str, Any]) -> None:
    if "memo" in event and event["memo"] is not None:
        if not isinstance(event["memo"], str):
            raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)


def _validate_session_config(event: Dict[str, Any]) -> None:
    cfg = _require_key(event, "config")
    if not isinstance(cfg, dict):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    _require_timestamp(cfg, "night_start")
    _require_timestamp(cfg, "night_end")
    _require_nonneg_int(cfg, "hold_capacity_per_hour")
    _require_nonneg_int(cfg, "gap_timeout_ms")
    accounts = _require_key(cfg, "accounts")
    if not isinstance(accounts, list):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    for acc in accounts:
        if not isinstance(acc, dict):
            raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
        _require_str(acc, "account_id", non_empty=True)
        _require_str(acc, "customer_id", non_empty=True)
        _require_nonneg_int(acc, "balance")
    rules = _require_key(cfg, "rules")
    if not isinstance(rules, dict):
        raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)


def parse_request_body(raw_body: bytes) -> Dict[str, Any]:
    """Parse raw HTTP body bytes into a JSON object, or raise 400 MALFORMED_JSON."""
    if not raw_body:
        raise APIValidationError(400, ErrorCode.MALFORMED_JSON.value)
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise APIValidationError(400, ErrorCode.MALFORMED_JSON.value)
    if not isinstance(parsed, dict):
        raise APIValidationError(400, ErrorCode.MALFORMED_JSON.value)
    return parsed


def validate_event(event: Dict[str, Any]) -> None:
    """Validate envelope, event type, event-specific fields, session, and accounts.

    Raises APIValidationError (HTTP 400) on any invalid input without modifying state.
    """
    session_id = _require_str(event, "session_id", non_empty=True)
    _require_pos_int(event, "seq")
    event_type = _require_str(event, "type", non_empty=True)
    _require_timestamp(event, "ts")
    _require_timestamp(event, "received_at")

    if event_type not in VALID_EVENT_TYPES:
        raise APIValidationError(400, ErrorCode.UNKNOWN_TYPE.value)

    if event_type == EventType.SESSION_START.value:
        _validate_session_config(event)
    elif event_type == EventType.SESSION_END.value:
        pass
    elif event_type == EventType.RULES_UPDATE.value:
        rules = _require_key(event, "rules")
        if not isinstance(rules, dict):
            raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    elif event_type == EventType.ANALYST_VERDICT.value:
        _require_pos_int(event, "ref_seq")
        verdict = _require_str(event, "verdict")
        if verdict not in VALID_VERDICTS:
            raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    elif event_type == EventType.LOGIN.value:
        _validate_customer(event)
        _require_str(event, "device_id", non_empty=True)
        _require_str(event, "geo", non_empty=True)
        success = _require_key(event, "success")
        if not isinstance(success, bool):
            raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    elif event_type == EventType.SIM_SWAP.value:
        _validate_customer(event)
    elif event_type == EventType.DEVICE_CHANGE.value:
        _validate_customer(event)
        _require_str(event, "old_device_id", non_empty=True)
        _require_str(event, "new_device_id", non_empty=True)
    elif event_type == EventType.PASSWORD_RESET.value:
        _validate_customer(event)
        _require_str(event, "device_id", non_empty=True)
        _require_str(event, "method", non_empty=True)
    elif event_type == EventType.BENEFICIARY_ADD.value:
        _validate_customer(event)
        _validate_beneficiary(event)
    elif event_type == EventType.SALARY_CREDIT.value:
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_pos_int(event, "amount")
        _require_str(event, "source", non_empty=True)
    elif event_type == EventType.REMITTANCE_IN.value:
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_pos_int(event, "amount")
        _require_str(event, "source_country", non_empty=True)
    elif event_type == EventType.TRANSFER.value:
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_pos_int(event, "amount")
        rail = _require_str(event, "rail")
        if rail not in VALID_RAILS:
            raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
        _require_str(event, "device_id", non_empty=True)
        _require_str(event, "geo", non_empty=True)
        _validate_counterparty(event)
        _validate_optional_memo(event)
    elif event_type == EventType.MFS_CASHOUT.value:
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_pos_int(event, "amount")
        _require_str(event, "agent_id", non_empty=True)
        _require_str(event, "geo", non_empty=True)
        _validate_optional_memo(event)
    elif event_type == EventType.CARD_TXN.value:
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_pos_int(event, "amount")
        _require_str(event, "card_id", non_empty=True)
        _validate_merchant(event)
        entry_mode = _require_str(event, "entry_mode")
        if entry_mode not in VALID_ENTRY_MODES:
            raise APIValidationError(400, ErrorCode.INVALID_FIELD.value)
    elif event_type == EventType.BILL_PAY.value:
        _validate_customer(event)
        _require_str(event, "account_id", non_empty=True)
        _require_pos_int(event, "amount")
        _require_str(event, "biller_category", non_empty=True)

    if event_type != EventType.SESSION_START.value:
        session = get_session(session_id)
        if session is None:
            raise APIValidationError(400, ErrorCode.UNKNOWN_SESSION.value)

        if event_type in MONEY_EVENT_TYPES:
            account_id = event["account_id"]
            with session.lock:
                if account_id not in session.accounts:
                    raise APIValidationError(400, ErrorCode.UNKNOWN_ACCOUNT.value)
                if event_type == EventType.TRANSFER.value and event["rail"] == Rail.INTERNAL.value:
                    receiver_id = event["counterparty"]["account_id"]
                    if receiver_id not in session.accounts:
                        raise APIValidationError(400, ErrorCode.UNKNOWN_ACCOUNT.value)


# ---------------------------------------------------------------------------
# Central Decision Pipeline (Executed in seq order via Member 2's ordering)
# ---------------------------------------------------------------------------


def _default_ack_response() -> Dict[str, Any]:
    return build_success_response(
        decision=Decision.ACK.value,
        reason_codes=[ReasonCode.NONE.value],
        matched_rules=[],
        actions=[],
    )


def _build_state_snapshot(session: SessionState) -> SessionStateSnapshot:
    balances = {
        acc_id: int(acc["balance"]) - int(acc["reserved"])
        for acc_id, acc in session.accounts.items()
    }
    return SessionStateSnapshot(
        balances=balances,
        confirmed_fraud_payees=set(session.fraud_counterparties),
    )


def _execute_money_pipeline(
    session: SessionState,
    event: Dict[str, Any],
) -> Tuple[int, Dict[str, Any]]:
    """Run the exact 10-step central decision pipeline atomically under session.lock."""
    event_type = event["type"]
    account_id = event["account_id"]
    amount = int(event["amount"])

    # Step 1: Incoming money (SALARY_CREDIT / REMITTANCE_IN) — always APPROVE, skip rules.
    if event_type in MONEY_IN_TYPES:
        balance_after = process_money_in(session, event)
        explanation = build_explanation(Decision.APPROVE.value, [ReasonCode.NONE.value], [])
        return 200, build_success_response(
            decision=Decision.APPROVE.value,
            reason_codes=[ReasonCode.NONE.value],
            matched_rules=[],
            actions=[],
            balance_after=balance_after,
            explanation=explanation,
        )

    # Step 2: Frozen account — DECLINE with ACCOUNT_FROZEN.
    if check_frozen_account(session, account_id):
        balance_after = get_available_balance(session, account_id)
        explanation = build_explanation(
            Decision.DECLINE.value, [ReasonCode.ACCOUNT_FROZEN.value], []
        )
        return 200, build_success_response(
            decision=Decision.DECLINE.value,
            reason_codes=[ReasonCode.ACCOUNT_FROZEN.value],
            matched_rules=[],
            actions=[],
            balance_after=balance_after,
            explanation=explanation,
        )

    # Step 3: Insufficient funds — DECLINE with INSUFFICIENT_FUNDS.
    if not check_sufficient_funds(session, account_id, amount):
        balance_after = get_available_balance(session, account_id)
        explanation = build_explanation(
            Decision.DECLINE.value, [ReasonCode.INSUFFICIENT_FUNDS.value], []
        )
        return 200, build_success_response(
            decision=Decision.DECLINE.value,
            reason_codes=[ReasonCode.INSUFFICIENT_FUNDS.value],
            matched_rules=[],
            actions=[],
            balance_after=balance_after,
            explanation=explanation,
        )

    # Step 4: Obtain facts from Member 2's FactResolver using live banking snapshot.
    prior_history = event_history.get_event_history(session.session_id)
    snapshot = _build_state_snapshot(session)
    resolver = FactResolver(event, prior_history, state=snapshot)

    # Step 5: Evaluate active rules using Member 1's rule engine.
    eval_res = evaluate(session.active_ruleset, resolver)
    decision = eval_res.decision
    reason_codes = list(eval_res.reason_codes)
    matched_rules = list(eval_res.matched_rules)
    should_freeze = bool(eval_res.freeze_requested)
    facts = dict(eval_res.facts)

    # Step 6: Apply hold-capacity rules.
    decision, reason_codes, matched_rules = apply_hold_capacity_rule(
        session=session,
        event=event,
        decision=decision,
        reason_codes=reason_codes,
        matched_rules=matched_rules,
    )

    # Step 7: Apply freezing when required (only on final DECLINE with freeze=True).
    actions = apply_freeze_action(
        session=session,
        account_id=account_id,
        decision=decision,
        should_freeze=should_freeze,
    )

    # Step 8 & 9: Apply final financial decision and calculate balance_after.
    balance_after = apply_money_decision(session, event, decision)
    if decision == Decision.HOLD.value:
        create_hold(
            session,
            event,
            decision_info={
                "decision": decision,
                "reason_codes": reason_codes,
                "matched_rules": matched_rules,
            },
        )

    explanation = build_explanation(decision, reason_codes, matched_rules, facts=facts)
    body = build_success_response(
        decision=decision,
        reason_codes=reason_codes,
        matched_rules=matched_rules,
        actions=actions,
        balance_after=balance_after,
        facts=facts,
        explanation=explanation,
        include_facts=True,
    )
    return 200, body


def _process_ordered_event(event: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Callback invoked by Member 2's ordering engine in strict seq order."""
    ev = dict(event)
    session_id = str(ev["session_id"])
    seq = int(ev["seq"])
    event_type = str(ev["type"])

    if event_type == EventType.SESSION_START.value:
        session, rules_ok = create_session(ev)
        if rules_ok:
            status_code, body = 200, _default_ack_response()
        else:
            status_code, body = 422, {"error": ErrorCode.COMPILATION_FAILED.value}
        update_session_state(session, seq, ev, status_code, body)
        return status_code, body

    session = get_session(session_id)
    if session is None:
        return 400, {"error": ErrorCode.UNKNOWN_SESSION.value}

    with session.lock:
        if seq in session.responses_by_seq:
            return session.responses_by_seq[seq]

        if event_type in MONEY_EVENT_TYPES:
            status_code, body = _execute_money_pipeline(session, ev)
        elif event_type == EventType.RULES_UPDATE.value:
            compiled, ok = initialize_session_rules(ev["rules"])
            if ok:
                session.active_ruleset = compiled
                event_history.set_active_ruleset(session_id, compiled)
                status_code, body = 200, _default_ack_response()
            else:
                # Preserve previous active ruleset; consume seq turn with 422.
                status_code, body = 422, {"error": ErrorCode.COMPILATION_FAILED.value}
        elif event_type == EventType.ANALYST_VERDICT.value:
            process_analyst_verdict(session, ev)
            status_code, body = 200, _default_ack_response()
        elif event_type == EventType.SESSION_END.value:
            session.active = False
            status_code, body = 200, _default_ack_response()
        else:
            status_code, body = 200, _default_ack_response()

        update_session_state(session, seq, ev, status_code, body)
        return status_code, body


def _receive_with_pipeline(event: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    return event_ordering.receive_event(event, process_fn=_process_ordered_event, wait=True)


# ---------------------------------------------------------------------------
# HTTP Endpoints & FastAPI App
# ---------------------------------------------------------------------------


@router.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint required by the Night Watch API contract."""
    return {"status": "ok"}


@router.post("/decide")
async def decide_event(request: Request) -> JSONResponse:
    """Main Night Watch event decision endpoint."""
    try:
        raw_body = await request.body()
        event = parse_request_body(raw_body)
        validate_event(event)
    except APIValidationError as exc:
        return build_error_response(exc.status_code, exc.error_code)

    status_code, body = await anyio.to_thread.run_sync(
        _receive_with_pipeline,
        event,
        limiter=_THREAD_LIMITER,
    )
    return JSONResponse(status_code=status_code, content=body)


app = FastAPI(
    title="Night Watch Fraud Detection Engine",
    description="Byte City Bank real-time fraud detection and banking ledger service.",
    version="1.0.0",
)
app.include_router(router)
