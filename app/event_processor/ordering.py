"""Event ordering, buffering, gap timeout, and duplicate handling (Section B).

Implements Problem Statement §6, §6.2, §7.2, §8.4 and Rule Language §1.8:
- receive_event(event)
- check_duplicate(event)
- check_payload_mismatch(event)
- buffer_event(event)
- get_next_expected_seq(session_id)
- process_events_in_order(session_id)
- check_sequence_gap(session_id)
- handle_sequence_timeout(session_id)
- handle_late_event(event)
- mark_sequence_processed(session_id, seq)
- store_event_response(session_id, seq, response)
- get_previous_response(session_id, seq)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

from app.event_processor.processor import process_event
from app.models.interfaces import CompilationError

DEFAULT_GAP_TIMEOUT_MS = 1500

ResponsePair = tuple[int, dict[str, Any]]
ProcessFn = Callable[[Mapping[str, Any]], Any]


@dataclass
class SessionOrderingState:
    """Isolated per-session sequencing, buffering, and idempotency state."""

    session_id: str
    gap_timeout_ms: int = DEFAULT_GAP_TIMEOUT_MS
    next_expected_seq: int = 1
    processed_seqs: set[int] = field(default_factory=set)
    given_up_seqs: set[int] = field(default_factory=set)
    buffer: dict[int, dict[str, Any]] = field(default_factory=dict)
    payloads: dict[int, str] = field(default_factory=dict)
    responses: dict[int, ResponsePair] = field(default_factory=dict)
    gap_started_at: Optional[float] = None
    cond: threading.Condition = field(
        default_factory=lambda: threading.Condition(threading.RLock())
    )


_SESSIONS_LOCK = threading.Lock()
_SESSIONS: dict[str, SessionOrderingState] = {}


def _canonical_payload(event: Mapping[str, Any]) -> str:
    return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _get_session(session_id: str) -> SessionOrderingState:
    with _SESSIONS_LOCK:
        st = _SESSIONS.get(session_id)
        if st is None:
            st = SessionOrderingState(session_id=session_id)
            _SESSIONS[session_id] = st
        return st


def reset_ordering_state(session_id: Optional[str] = None) -> None:
    """Reset ordering state for one session or all sessions (useful in tests)."""
    with _SESSIONS_LOCK:
        if session_id is None:
            _SESSIONS.clear()
        else:
            _SESSIONS.pop(session_id, None)


def configure_session_ordering(session_id: str, gap_timeout_ms: int = DEFAULT_GAP_TIMEOUT_MS) -> None:
    """Configure gap_timeout_ms for a session."""
    st = _get_session(session_id)
    with st.cond:
        st.gap_timeout_ms = int(gap_timeout_ms)


def _normalize_response(raw: Any) -> ResponsePair:
    if (
        isinstance(raw, tuple)
        and len(raw) == 2
        and isinstance(raw[0], int)
        and isinstance(raw[1], dict)
    ):
        return raw[0], raw[1]
    if isinstance(raw, dict):
        return 200, raw
    raise TypeError(f"Unsupported process_fn response: {raw!r}")


def _default_process(event: Mapping[str, Any]) -> ResponsePair:
    try:
        body = process_event(event)
        return 200, body
    except CompilationError:
        return 422, {"error": "COMPILATION_FAILED"}


# ---------------------------------------------------------------------------
# Required Section B Functions
# ---------------------------------------------------------------------------

def check_duplicate(event: Mapping[str, Any]) -> bool:
    """Return True if this event's sequence number already exists (processed or buffered)."""
    session_id = str(event.get("session_id", ""))
    seq = event.get("seq")
    if not session_id or not isinstance(seq, int) or isinstance(seq, bool):
        return False
    st = _get_session(session_id)
    with st.cond:
        return (
            seq in st.payloads
            or seq in st.processed_seqs
            or seq in st.responses
            or seq in st.buffer
        )


def check_payload_mismatch(event: Mapping[str, Any]) -> bool:
    """Return True if this sequence number already exists with a different payload."""
    session_id = str(event.get("session_id", ""))
    seq = event.get("seq")
    if not session_id or not isinstance(seq, int) or isinstance(seq, bool):
        return False
    st = _get_session(session_id)
    incoming = _canonical_payload(event)
    with st.cond:
        existing = st.payloads.get(seq)
        if existing is None:
            return False
        return existing != incoming


def buffer_event(event: Mapping[str, Any]) -> None:
    """Store an out-of-order event waiting for an earlier sequence number."""
    session_id = str(event["session_id"])
    seq = int(event["seq"])
    st = _get_session(session_id)
    canonical = _canonical_payload(event)
    with st.cond:
        if seq not in st.payloads:
            st.payloads[seq] = canonical
        st.buffer[seq] = dict(event)
        if seq > st.next_expected_seq and st.gap_started_at is None:
            st.gap_started_at = time.monotonic()


def get_next_expected_seq(session_id: str) -> int:
    """Return the next sequence number expected for this session."""
    st = _get_session(session_id)
    with st.cond:
        return st.next_expected_seq


def mark_sequence_processed(session_id: str, seq: int) -> None:
    """Mark a sequence number as processed and advance next_expected_seq if contiguous."""
    st = _get_session(session_id)
    with st.cond:
        st.processed_seqs.add(seq)
        st.buffer.pop(seq, None)
        if seq == st.next_expected_seq:
            st.next_expected_seq += 1
            while (
                st.next_expected_seq in st.processed_seqs
                or st.next_expected_seq in st.given_up_seqs
            ):
                st.next_expected_seq += 1
            # Reset gap timer if a new gap remains, else clear it
            if st.buffer and min(st.buffer) > st.next_expected_seq:
                st.gap_started_at = time.monotonic()
            else:
                st.gap_started_at = None
        st.cond.notify_all()


def store_event_response(
    session_id: str,
    seq: int,
    response: Any,
) -> None:
    """Save the response for a processed sequence number (for duplicate replay)."""
    st = _get_session(session_id)
    pair = _normalize_response(response)
    with st.cond:
        st.responses[seq] = pair
        st.cond.notify_all()


def get_previous_response(session_id: str, seq: int) -> Optional[ResponsePair]:
    """Return the original (status, body) response stored for a duplicate sequence, or None."""
    st = _get_session(session_id)
    with st.cond:
        return st.responses.get(seq)


def check_sequence_gap(session_id: str) -> bool:
    """Return True if at least one buffered event is waiting behind a missing sequence."""
    st = _get_session(session_id)
    with st.cond:
        if not st.buffer:
            return False
        return st.next_expected_seq not in st.buffer and min(st.buffer) > st.next_expected_seq


def handle_late_event(event: Mapping[str, Any]) -> ResponsePair:
    """Handle an event arriving after its sequence slot was already given up (409 STALE_SEQ)."""
    return 409, {"error": "STALE_SEQ"}


def process_events_in_order(
    session_id: str,
    process_fn: Optional[ProcessFn] = None,
) -> list[tuple[int, ResponsePair]]:
    """Process all contiguous buffered events starting from next_expected_seq in seq order."""
    handler = process_fn if process_fn is not None else _default_process
    st = _get_session(session_id)
    results: list[tuple[int, ResponsePair]] = []

    with st.cond:
        while st.next_expected_seq in st.buffer:
            seq = st.next_expected_seq
            ev = st.buffer.pop(seq)
            if ev.get("type") == "SESSION_START":
                cfg = ev.get("config") or {}
                if isinstance(cfg.get("gap_timeout_ms"), int):
                    st.gap_timeout_ms = cfg["gap_timeout_ms"]
            try:
                raw_resp = handler(ev)
                pair = _normalize_response(raw_resp)
            except CompilationError:
                pair = (422, {"error": "COMPILATION_FAILED"})
            store_event_response(session_id, seq, pair)
            mark_sequence_processed(session_id, seq)
            results.append((seq, pair))

        st.cond.notify_all()

    return results


def handle_sequence_timeout(
    session_id: str,
    process_fn: Optional[ProcessFn] = None,
) -> list[int]:
    """Give up on missing sequence(s) after gap_timeout_ms and drain contiguous buffered events.

    Returns the list of missing sequence numbers that were given up.
    """
    st = _get_session(session_id)
    skipped: list[int] = []

    with st.cond:
        if not st.buffer:
            st.gap_started_at = None
            return skipped
        min_buffered = min(st.buffer.keys())
        if min_buffered <= st.next_expected_seq:
            process_events_in_order(session_id, process_fn)
            return skipped

        for missing_seq in range(st.next_expected_seq, min_buffered):
            if missing_seq not in st.processed_seqs:
                st.given_up_seqs.add(missing_seq)
                skipped.append(missing_seq)

        st.next_expected_seq = min_buffered
        st.gap_started_at = None
        process_events_in_order(session_id, process_fn)
        st.cond.notify_all()

    return skipped


def receive_event(
    event: Mapping[str, Any],
    process_fn: Optional[ProcessFn] = None,
    *,
    wait: bool = True,
) -> ResponsePair:
    """Receive, order, deduplicate, and process one incoming event synchronously.

    - Duplicate with different payload -> (409, {"error": "PAYLOAD_MISMATCH"})
    - Duplicate with same payload -> exact original (status, body)
    - Late event for a given-up seq -> (409, {"error": "STALE_SEQ"})
    - In-order event -> processes immediately + drains any buffered successors
    - Out-of-order event -> buffers and waits up to config.gap_timeout_ms for missing
      predecessor(s); on timeout gives up on the gap and processes in seq order.
    """
    session_id = str(event["session_id"])
    seq = int(event["seq"])
    st = _get_session(session_id)
    canonical = _canonical_payload(event)

    with st.cond:
        # 1. Existing seq: check payload mismatch vs idempotent duplicate replay
        if seq in st.payloads:
            if st.payloads[seq] != canonical:
                return 409, {"error": "PAYLOAD_MISMATCH"}
            prev = st.responses.get(seq)
            if prev is not None:
                return prev
            # Duplicate of an event still buffered/waiting: fall through to wait loop
        else:
            # 2. Stale / late event whose slot was already given up
            if seq < st.next_expected_seq or seq in st.given_up_seqs:
                return handle_late_event(event)

            # Register valid new event
            if event.get("type") == "SESSION_START":
                cfg = event.get("config") or {}
                if isinstance(cfg.get("gap_timeout_ms"), int):
                    st.gap_timeout_ms = cfg["gap_timeout_ms"]
            buffer_event(event)

        # 3. If this event (or earlier buffered events) is now ready, drain immediately
        if st.next_expected_seq in st.buffer:
            process_events_in_order(session_id, process_fn)
            if seq in st.responses:
                return st.responses[seq]

        if not wait:
            return 202, {"status": "BUFFERED", "seq": seq}

        # 4. Out-of-order wait loop respecting gap_timeout_ms
        while seq not in st.responses:
            if st.next_expected_seq in st.buffer:
                process_events_in_order(session_id, process_fn)
                continue

            if st.gap_started_at is None:
                st.gap_started_at = time.monotonic()

            timeout_sec = max(0.0, st.gap_timeout_ms / 1000.0)
            elapsed = time.monotonic() - st.gap_started_at
            remaining = timeout_sec - elapsed

            if remaining <= 0:
                handle_sequence_timeout(session_id, process_fn)
                continue

            st.cond.wait(timeout=remaining)

        return st.responses[seq]
