"""Shared contract for Night Watch between rule_engine, event_processor, and server/ledger.

Do not break backwards compatibility without coordinating with the team.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable

DECISIONS: tuple[str, ...] = ("APPROVE", "HOLD", "DECLINE")

RULE_REASONS: tuple[str, ...] = (
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
)

SYSTEM_REASONS: tuple[str, ...] = (
    "ACCOUNT_FROZEN",
    "INSUFFICIENT_FUNDS",
    "HOLD_CAPACITY_EXCEEDED",
)

MONEY_IN_TYPES: frozenset[str] = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES: frozenset[str] = frozenset(
    {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
)
MONEY_TYPES: frozenset[str] = MONEY_IN_TYPES | MONEY_OUT_TYPES

EVENT_TYPES: frozenset[str] = frozenset(
    {
        "SESSION_START",
        "SESSION_END",
        "RULES_UPDATE",
        "LOGIN",
        "DEVICE_CHANGE",
        "SIM_SWAP",
        "PASSWORD_RESET",
        "BENEFICIARY_ADD",
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "SALARY_CREDIT",
        "REMITTANCE_IN",
        "ANALYST_VERDICT",
    }
)

ALLOWED_OPERATORS: frozenset[str] = frozenset(
    {
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
        "not_in",
        "contains_any",
        "is_missing",
    }
)


def is_strict_int(value: Any) -> bool:
    """Return True iff value is an integer and NOT a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def json_scalar_type(value: Any) -> Optional[str]:
    """Return strict JSON scalar type tag ('bool', 'int', 'str'), or None if missing/non-scalar."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, str):
        return "str"
    return None


def strict_equal(a: Any, b: Any) -> bool:
    """Strict JSON scalar equality: same JSON type (bool != int) and exact value match."""
    ta = json_scalar_type(a)
    if ta is None:
        return False
    tb = json_scalar_type(b)
    if ta != tb:
        return False
    return a == b


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled (maps to HTTP 422 COMPILATION_FAILED)."""


@dataclass(frozen=True)
class RuleOutcome:
    """Outcome of a matched rule or ruleset default."""

    decision: str
    reason: str
    freeze: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuleOutcome:
        return cls(
            decision=str(data["decision"]),
            reason=str(data["reason"]),
            freeze=bool(data.get("freeze", False)),
        )


@dataclass(frozen=True)
class CompiledRule:
    """A single compiled fraud rule in the Rule Language AST."""

    id: str
    when: dict[str, Any]
    then: RuleOutcome
    stop: bool
    priority: int = 0
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompiledRule:
        then_raw = data["then"]
        outcome = (
            then_raw
            if isinstance(then_raw, RuleOutcome)
            else RuleOutcome.from_dict(then_raw)
        )
        return cls(
            id=str(data["id"]),
            when=dict(data["when"]),
            then=outcome,
            stop=bool(data["stop"]),
            priority=int(data.get("priority", 0)),
            enabled=bool(data.get("enabled", True)),
        )


def extract_fact_names(condition: Mapping[str, Any]) -> list[str]:
    """Return all non-'event.' fact keywords referenced in a condition tree (order preserved, deduplicated)."""
    seen: set[str] = set()
    ordered: list[str] = []

    def _walk(node: Mapping[str, Any]) -> None:
        if "fact" in node:
            fact = node["fact"]
            if isinstance(fact, str) and not fact.startswith("event.") and fact not in seen:
                seen.add(fact)
                ordered.append(fact)
        elif "all" in node:
            for child in node["all"]:
                if isinstance(child, Mapping):
                    _walk(child)
        elif "any" in node:
            for child in node["any"]:
                if isinstance(child, Mapping):
                    _walk(child)
        elif "not" in node:
            child = node["not"]
            if isinstance(child, Mapping):
                _walk(child)

    _walk(condition)
    return ordered


def collect_ruleset_fact_names(rules: Sequence[CompiledRule]) -> list[str]:
    """Collect all unique non-'event.' fact keywords read by enabled rules."""
    seen: set[str] = set()
    ordered: list[str] = []
    for rule in rules:
        if not rule.enabled:
            continue
        for name in extract_fact_names(rule.when):
            if name not in seen:
                seen.add(name)
                ordered.append(name)
    return ordered


@dataclass
class CompiledRuleset:
    """A compiled ruleset ready for evaluation."""

    version: str
    default: RuleOutcome
    rules: list[CompiledRule] = field(default_factory=list)
    fact_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Ensure rules are filtered/sorted by (priority, id) and fact_names populated if omitted.
        self.rules = sorted(
            [r for r in self.rules if r.enabled],
            key=lambda r: (r.priority, r.id),
        )
        if not self.fact_names and self.rules:
            self.fact_names = collect_ruleset_fact_names(self.rules)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompiledRuleset:
        default_raw = data["default"]
        default_outcome = (
            default_raw
            if isinstance(default_raw, RuleOutcome)
            else RuleOutcome.from_dict(default_raw)
        )
        compiled_rules = [
            r if isinstance(r, CompiledRule) else CompiledRule.from_dict(r)
            for r in data.get("rules", [])
        ]
        fact_names = list(data.get("fact_names", []))
        return cls(
            version=str(data.get("version", "")),
            default=default_outcome,
            rules=compiled_rules,
            fact_names=fact_names,
        )


@dataclass
class EvalResult:
    """Result returned by the rule engine evaluator (step 4 of the decision pipeline)."""

    decision: str
    reason_codes: list[str]
    matched_rules: list[str]
    freeze_requested: bool
    facts: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""


@dataclass
class SessionStateSnapshot:
    """Minimal read-only state view passed by the server/ledger owner to FactResolver.

    FactResolver also accepts plain dicts or any object exposing `balances` /
    `get_balance(account_id)` and `confirmed_fraud_payees` / `is_confirmed_fraud(account_id)`.
    """

    balances: dict[str, int] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)

    def get_balance(self, account_id: str) -> Optional[int]:
        return self.balances.get(account_id)

    def is_confirmed_fraud(self, counterparty_account_id: str) -> bool:
        return counterparty_account_id in self.confirmed_fraud_payees


@runtime_checkable
class FactResolverProtocol(Protocol):
    """Protocol implemented by FactResolver and mock resolvers in tests."""

    def get(self, keyword: str) -> Any:
        ...
