"""Member 3: Banking ledger operations with atomic per-session locking.

Maintains per-account opening balance, posted ledger balance, and reserved hold
amounts so that available_balance = balance - reserved is always exact and never
goes negative.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict

from app.models.schemas import Decision, EventType, MONEY_IN_TYPES, Rail


class LedgerError(Exception):
    """Base exception for banking ledger errors."""


class UnknownAccountError(LedgerError):
    """Raised when an account_id does not exist in the session."""


class InsufficientFundsError(LedgerError):
    """Raised when an operation would cause a negative available balance."""


def _get_lock(session: Any):
    lock = getattr(session, "lock", None)
    if lock is None and isinstance(session, dict):
        lock = session.get("lock")
    return lock if lock is not None else nullcontext()


def _get_accounts(session: Any) -> Dict[str, Dict[str, Any]]:
    if isinstance(session, dict):
        return session["accounts"]
    return session.accounts


def _require_account(session: Any, account_id: str) -> Dict[str, Any]:
    accounts = _get_accounts(session)
    account = accounts.get(account_id)
    if account is None:
        raise UnknownAccountError(f"Unknown account: {account_id}")
    return account


def _validate_positive_amount(amount: int) -> None:
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        raise ValueError(f"Amount must be a positive integer, got {amount!r}")


def get_opening_balance(session: Any, account_id: str) -> int:
    """Return the account's opening balance from SESSION_START."""
    with _get_lock(session):
        account = _require_account(session, account_id)
        return int(account["opening_balance"])


def get_account_balance(session: Any, account_id: str) -> int:
    """Return the account's current posted ledger balance (before subtracting open holds)."""
    with _get_lock(session):
        account = _require_account(session, account_id)
        return int(account["balance"])


def get_available_balance(session: Any, account_id: str) -> int:
    """Return the account's available balance: posted balance minus reserved holds."""
    with _get_lock(session):
        account = _require_account(session, account_id)
        return int(account["balance"]) - int(account["reserved"])


def check_sufficient_funds(session: Any, account_id: str, amount: int) -> bool:
    """Return True if the account's available balance can cover `amount`."""
    _validate_positive_amount(amount)
    with _get_lock(session):
        return get_available_balance(session, account_id) >= amount


def credit_account(session: Any, account_id: str, amount: int) -> int:
    """Credit `amount` to `account_id` and return the updated available balance."""
    _validate_positive_amount(amount)
    with _get_lock(session):
        account = _require_account(session, account_id)
        account["balance"] += amount
        return account["balance"] - account["reserved"]


def debit_account(session: Any, account_id: str, amount: int) -> int:
    """Debit `amount` from `account_id`, preventing negative available balance."""
    _validate_positive_amount(amount)
    with _get_lock(session):
        account = _require_account(session, account_id)
        available = account["balance"] - account["reserved"]
        if available < amount:
            raise InsufficientFundsError(
                f"Account {account_id} has available balance {available}, cannot debit {amount}"
            )
        account["balance"] -= amount
        return account["balance"] - account["reserved"]


def reserve_funds(session: Any, account_id: str, amount: int) -> int:
    """Reserve `amount` for a HOLD, reducing available balance without posting final debit."""
    _validate_positive_amount(amount)
    with _get_lock(session):
        account = _require_account(session, account_id)
        available = account["balance"] - account["reserved"]
        if available < amount:
            raise InsufficientFundsError(
                f"Account {account_id} has available balance {available}, cannot reserve {amount}"
            )
        account["reserved"] += amount
        return account["balance"] - account["reserved"]


def release_reserved_funds(session: Any, account_id: str, amount: int) -> int:
    """Release `amount` of previously reserved funds (e.g., on FRAUD verdict)."""
    _validate_positive_amount(amount)
    with _get_lock(session):
        account = _require_account(session, account_id)
        if account["reserved"] < amount:
            raise LedgerError(
                f"Account {account_id} has reserved {account['reserved']}, cannot release {amount}"
            )
        account["reserved"] -= amount
        return account["balance"] - account["reserved"]


def capture_reserved_funds(session: Any, account_id: str, amount: int) -> int:
    """Capture `amount` of reserved funds into a final debit (e.g., on LEGIT verdict)."""
    _validate_positive_amount(amount)
    with _get_lock(session):
        account = _require_account(session, account_id)
        if account["reserved"] < amount:
            raise LedgerError(
                f"Account {account_id} has reserved {account['reserved']}, cannot capture {amount}"
            )
        if account["balance"] < amount:
            raise InsufficientFundsError(
                f"Account {account_id} has balance {account['balance']}, cannot capture {amount}"
            )
        account["reserved"] -= amount
        account["balance"] -= amount
        return account["balance"] - account["reserved"]


def process_money_in(session: Any, event: Dict[str, Any]) -> int:
    """Credit incoming money (SALARY_CREDIT or REMITTANCE_IN), even if account is frozen."""
    event_type = event.get("type")
    if event_type not in MONEY_IN_TYPES:
        raise ValueError(f"Event type {event_type!r} is not a money-in event")
    account_id = event["account_id"]
    amount = event["amount"]
    with _get_lock(session):
        return credit_account(session, account_id, amount)


def process_internal_transfer(
    session: Any,
    sender_account_id: str,
    receiver_account_id: str,
    amount: int,
    decision: str,
) -> int:
    """Apply an INTERNAL transfer atomically for APPROVE, HOLD, or DECLINE."""
    _validate_positive_amount(amount)
    with _get_lock(session):
        _require_account(session, sender_account_id)
        _require_account(session, receiver_account_id)

        if decision == Decision.APPROVE.value:
            debit_account(session, sender_account_id, amount)
            credit_account(session, receiver_account_id, amount)
            return get_available_balance(session, sender_account_id)
        if decision == Decision.HOLD.value:
            return reserve_funds(session, sender_account_id, amount)
        if decision == Decision.DECLINE.value:
            return get_available_balance(session, sender_account_id)
        raise ValueError(f"Unsupported transfer decision: {decision!r}")


def apply_money_decision(session: Any, event: Dict[str, Any], decision: str) -> int:
    """Apply the final decision for a money-out event and return `balance_after`."""
    account_id = event["account_id"]
    amount = event["amount"]
    event_type = event.get("type")

    with _get_lock(session):
        if event_type == EventType.TRANSFER.value and event.get("rail") == Rail.INTERNAL.value:
            receiver_id = event["counterparty"]["account_id"]
            return process_internal_transfer(
                session=session,
                sender_account_id=account_id,
                receiver_account_id=receiver_id,
                amount=amount,
                decision=decision,
            )

        if decision == Decision.APPROVE.value:
            return debit_account(session, account_id, amount)
        if decision == Decision.HOLD.value:
            return reserve_funds(session, account_id, amount)
        if decision == Decision.DECLINE.value:
            return get_available_balance(session, account_id)
        raise ValueError(f"Unsupported money decision: {decision!r}")
