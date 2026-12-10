"""Member 3: Account freeze state and action handling."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Set

from app.models.schemas import Decision


def _get_lock(session: Any):
    lock = getattr(session, "lock", None)
    if lock is None and isinstance(session, dict):
        lock = session.get("lock")
    return lock if lock is not None else nullcontext()


def _get_frozen_accounts(session: Any) -> Set[str]:
    if isinstance(session, dict):
        return session["frozen_accounts"]
    return session.frozen_accounts


def freeze_account(session: Any, account_id: str) -> None:
    """Permanently freeze `account_id` for the remainder of the session."""
    with _get_lock(session):
        _get_frozen_accounts(session).add(account_id)


def is_account_frozen(session: Any, account_id: str) -> bool:
    """Return True if `account_id` is currently frozen in this session."""
    with _get_lock(session):
        return account_id in _get_frozen_accounts(session)


def check_frozen_account(session: Any, account_id: str) -> bool:
    """Check whether `account_id` is frozen (pipeline Step 2 helper)."""
    return is_account_frozen(session, account_id)


def apply_freeze_action(
    session: Any,
    account_id: str,
    decision: str,
    should_freeze: bool,
) -> List[Dict[str, str]]:
    """Apply Step 6 of the decision pipeline."""
    if decision == Decision.DECLINE.value and bool(should_freeze):
        freeze_account(session, account_id)
        return [{"type": "FREEZE", "account_id": account_id}]
    return []
