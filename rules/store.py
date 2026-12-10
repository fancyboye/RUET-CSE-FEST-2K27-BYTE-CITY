"""Thread-safe per-session ruleset store for Night Watch."""

from __future__ import annotations

import logging
import threading
from typing import Any

from rules.compiler import CompilationError, compile_ruleset

logger = logging.getLogger(__name__)

_store_lock = threading.Lock()
_session_locks: dict[str, threading.Lock] = {}
_active_rulesets: dict[str, dict[str, Any]] = {}


def _get_session_lock(session_id: str) -> threading.Lock:
    with _store_lock:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _session_locks[session_id] = lock
        return lock


def _empty_default_ruleset(ruleset: dict[str, Any]) -> dict[str, Any]:
    """Fallback compiled ruleset with no rules that preserves the default outcome."""
    default = ruleset.get("default") or {}
    return {
        "version": ruleset.get("version", ""),
        "default": {
            "decision": default.get("decision", "APPROVE"),
            "reason": default.get("reason", "NONE"),
        },
        "rules": [],
        "read_facts": [],
    }


def load_initial_rules(
    session_id: str, ruleset: dict[str, Any]
) -> tuple[bool, dict[str, Any] | None]:
    """Handle SESSION_START: compile and store the active ruleset.

    On compilation failure, store an empty-rules fallback that preserves
    ``ruleset['default']`` and return ``(False, None)``.
    """
    lock = _get_session_lock(session_id)
    try:
        compiled = compile_ruleset(ruleset)
    except CompilationError as exc:
        logger.warning("SESSION_START compilation failed for %s: %s", session_id, exc)
        with lock:
            _active_rulesets[session_id] = _empty_default_ruleset(ruleset)
        return False, None

    with lock:
        _active_rulesets[session_id] = compiled
    return True, compiled


def update_ruleset(
    session_id: str, new_ruleset: dict[str, Any]
) -> tuple[bool, dict[str, Any] | None]:
    """Handle RULES_UPDATE: compile and replace the active ruleset.

    On compilation failure, keep the previous active ruleset intact and return
    ``(False, None)``.
    """
    lock = _get_session_lock(session_id)
    try:
        compiled = compile_ruleset(new_ruleset)
    except CompilationError as exc:
        logger.warning("RULES_UPDATE compilation failed for %s: %s", session_id, exc)
        return False, None

    with lock:
        _active_rulesets[session_id] = compiled
    return True, compiled


def get_active_ruleset(session_id: str) -> dict[str, Any] | None:
    """Return the active compiled ruleset for *session_id*, or None."""
    lock = _get_session_lock(session_id)
    with lock:
        return _active_rulesets.get(session_id)


def handle_compilation_failure(
    session_id: str,
    kind: str,
    ruleset: dict[str, Any],
    error: Exception,
) -> tuple[int, dict[str, str]]:
    """Log *error*, apply fallback for *kind* in {SESSION_START, RULES_UPDATE}, return 422."""
    logger.error(
        "Compilation failure (%s) for session %s: %s", kind, session_id, error
    )
    if kind == "SESSION_START":
        lock = _get_session_lock(session_id)
        with lock:
            _active_rulesets[session_id] = _empty_default_ruleset(ruleset)
    elif kind != "RULES_UPDATE":
        raise ValueError(f"Unknown compilation failure kind: {kind!r}")
    # For RULES_UPDATE, keep the existing active ruleset untouched.
    return 422, {"error": "COMPILATION_FAILED"}


def clear_session(session_id: str) -> None:
    """Remove stored ruleset and lock for *session_id*."""
    with _store_lock:
        _active_rulesets.pop(session_id, None)
        _session_locks.pop(session_id, None)
