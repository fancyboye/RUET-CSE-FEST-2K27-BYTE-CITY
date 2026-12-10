"""Fact and feature calculator (FactResolver) for Night Watch.

Implements every event.<path>, built-in fact, and f.* feature defined in
Night Watch Rule Language §1.5, §1.6, and §2 (Keyword Table).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from app.models.interfaces import (
    MONEY_OUT_TYPES,
    is_strict_int,
    json_scalar_type,
    strict_equal,
)

DHAKA_TZ = timezone(timedelta(hours=6))

# All 36 event.* keywords defined in Rule Language §2 (Event fields).
EVENT_FIELD_KEYWORDS: frozenset[str] = frozenset(
    {
        "event.type",
        "event.amount",
        "event.account_id",
        "event.customer.id",
        "event.customer.segment",
        "event.customer.age_band",
        "event.customer.account_age_days",
        "event.customer.last_active_days",
        "event.customer.avg_monthly_out",
        "event.customer.home_geo",
        "event.geo",
        "event.device_id",
        "event.rail",
        "event.memo",
        "event.counterparty.account_id",
        "event.counterparty.bank",
        "event.counterparty.name",
        "event.counterparty.first_seen",
        "event.agent_id",
        "event.card_id",
        "event.merchant.id",
        "event.merchant.category",
        "event.merchant.country",
        "event.entry_mode",
        "event.biller_category",
        "event.source",
        "event.source_country",
        "event.success",
        "event.old_device_id",
        "event.new_device_id",
        "event.method",
        "event.beneficiary.account_id",
        "event.beneficiary.bank",
        "event.beneficiary.name",
        "event.ref_seq",
        "event.verdict",
    }
)

BUILTIN_FACT_KEYWORDS: frozenset[str] = frozenset(
    {
        "account.balance",
        "txn.hour",
        "txn.geo_is_home",
        "txn.amount_pct_of_monthly_avg",
        "counterparty.is_new",
        "counterparty.first_seen_days",
        "counterparty.confirmed_fraud",
        "counterparty.mins_since_beneficiary_add",
    }
)


def get_nested(obj: Any, path: str) -> Any:
    """Resolve a dotted path on a nested Mapping. Never indexes arrays. Missing/null -> None."""
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(part)
        if cur is None:
            return None
    return cur


def parse_ts(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string or datetime into an aware datetime."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=DHAKA_TZ)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            return None
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=DHAKA_TZ)
    return None


@dataclass(frozen=True)
class FeatureSpec:
    """Declarative specification for a single f.* feature from the Keyword Table."""

    name: str
    event_types: frozenset[str]
    key_field: str
    agg: str  # "count" | "sum" | "max" | "distinct" | "latest" | "mins_since"
    window_minutes: Optional[int]
    include_current: bool
    empty_value: Any
    target_field: Optional[str] = None
    predicate: Optional[Callable[[Mapping[str, Any]], bool]] = None


def _pred_amount_gte_10000(ev: Mapping[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt >= 10000


def _pred_amount_lte_100(ev: Mapping[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt <= 100


def _pred_login_failed(ev: Mapping[str, Any]) -> bool:
    return ev.get("success") is False


def _pred_login_succeeded(ev: Mapping[str, Any]) -> bool:
    return ev.get("success") is True


def _pred_cp_first_seen_missing(ev: Mapping[str, Any]) -> bool:
    return get_nested(ev, "counterparty.first_seen") is None


_OUTGOING_TYPES: frozenset[str] = MONEY_OUT_TYPES


def _build_feature_specs() -> dict[str, FeatureSpec]:
    specs: list[FeatureSpec] = [
        FeatureSpec(
            name="f.agents_90m",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_field="account_id",
            agg="distinct",
            target_field="agent_id",
            window_minutes=90,
            include_current=True,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.bills_20m",
            event_types=frozenset({"BILL_PAY"}),
            key_field="account_id",
            agg="count",
            window_minutes=20,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_30m",
            event_types=frozenset({"CARD_TXN"}),
            key_field="card_id",
            agg="count",
            window_minutes=30,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_cnt_5m",
            event_types=frozenset({"CARD_TXN"}),
            key_field="card_id",
            agg="count",
            window_minutes=5,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_count_10m",
            event_types=frozenset({"CARD_TXN"}),
            key_field="card_id",
            agg="count",
            window_minutes=10,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_max_120m",
            event_types=frozenset({"CARD_TXN"}),
            key_field="card_id",
            agg="max",
            target_field="amount",
            window_minutes=120,
            include_current=True,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.card_max_30m",
            event_types=frozenset({"CARD_TXN"}),
            key_field="card_id",
            agg="max",
            target_field="amount",
            window_minutes=30,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.card_txn_15m",
            event_types=frozenset({"CARD_TXN"}),
            key_field="card_id",
            agg="count",
            window_minutes=15,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cash_count_60m",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_field="customer.id",
            agg="count",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cash_max_45m",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_field="account_id",
            agg="max",
            target_field="amount",
            window_minutes=45,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.cashouts_10m",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_field="account_id",
            agg="count",
            window_minutes=10,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cp_senders_30m",
            event_types=frozenset({"TRANSFER"}),
            key_field="counterparty.account_id",
            agg="distinct",
            target_field="account_id",
            window_minutes=30,
            include_current=True,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cust_amt_60m",
            event_types=frozenset({"TRANSFER", "LOGIN"}),
            key_field="customer.id",
            agg="sum",
            target_field="amount",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.dev_big_60m",
            event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_field="device_id",
            agg="count",
            window_minutes=60,
            include_current=False,
            empty_value=0,
            predicate=_pred_amount_gte_10000,
        ),
        FeatureSpec(
            name="f.dev_fail_30m",
            event_types=frozenset({"LOGIN"}),
            key_field="device_id",
            agg="count",
            window_minutes=30,
            include_current=False,
            empty_value=0,
            predicate=_pred_login_failed,
        ),
        FeatureSpec(
            name="f.dev_people_60m",
            event_types=frozenset({"LOGIN", "TRANSFER"}),
            key_field="device_id",
            agg="distinct",
            target_field="customer.id",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.devices_60m",
            event_types=frozenset({"LOGIN"}),
            key_field="customer.id",
            agg="distinct",
            target_field="device_id",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.failed_25m",
            event_types=frozenset({"LOGIN"}),
            key_field="customer.id",
            agg="count",
            window_minutes=25,
            include_current=False,
            empty_value=0,
            predicate=_pred_login_failed,
        ),
        *[
            FeatureSpec(
                name=f"f.failed_logins_{n}m",
                event_types=frozenset({"LOGIN"}),
                key_field="customer.id",
                agg="count",
                window_minutes=n,
                include_current=False,
                empty_value=0,
                predicate=_pred_login_failed,
            )
            for n in (20, 30, 45, 60)
        ],
        FeatureSpec(
            name="f.last_memo",
            event_types=frozenset({"TRANSFER"}),
            key_field="account_id",
            agg="latest",
            target_field="memo",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.last_out_memo",
            event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_field="account_id",
            agg="latest",
            target_field="memo",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.last_reset_method",
            event_types=frozenset({"PASSWORD_RESET"}),
            key_field="customer.id",
            agg="latest",
            target_field="method",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_device_change",
            event_types=frozenset({"DEVICE_CHANGE"}),
            key_field="customer.id",
            agg="mins_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_fail",
            event_types=frozenset({"LOGIN"}),
            key_field="customer.id",
            agg="mins_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
            predicate=_pred_login_failed,
        ),
        FeatureSpec(
            name="f.mins_since_login",
            event_types=frozenset({"LOGIN"}),
            key_field="customer.id",
            agg="mins_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
            predicate=_pred_login_succeeded,
        ),
        FeatureSpec(
            name="f.mins_since_out",
            event_types=_OUTGOING_TYPES,
            key_field="account_id",
            agg="mins_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_reset",
            event_types=frozenset({"PASSWORD_RESET"}),
            key_field="customer.id",
            agg="mins_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_sim_swap",
            event_types=frozenset({"SIM_SWAP"}),
            key_field="customer.id",
            agg="mins_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.new_device",
            event_types=frozenset({"DEVICE_CHANGE"}),
            key_field="customer.id",
            agg="latest",
            target_field="new_device_id",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.out_cnt_60m",
            event_types=_OUTGOING_TYPES,
            key_field="account_id",
            agg="count",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        *[
            FeatureSpec(
                name=f"f.out_count_{n}m",
                event_types=_OUTGOING_TYPES,
                key_field="account_id",
                agg="count",
                window_minutes=n,
                include_current=False,
                empty_value=0,
            )
            for n in (10, 15, 20, 25, 30)
        ],
        FeatureSpec(
            name="f.out_new_sum_90m",
            event_types=frozenset({"TRANSFER"}),
            key_field="account_id",
            agg="sum",
            target_field="amount",
            window_minutes=90,
            include_current=False,
            empty_value=0,
            predicate=_pred_cp_first_seen_missing,
        ),
        FeatureSpec(
            name="f.out_sum_30m_inc",
            event_types=_OUTGOING_TYPES,
            key_field="account_id",
            agg="sum",
            target_field="amount",
            window_minutes=30,
            include_current=True,
            empty_value=0,
        ),
        *[
            FeatureSpec(
                name=f"f.out_sum_{n}m",
                event_types=_OUTGOING_TYPES,
                key_field="account_id",
                agg="sum",
                target_field="amount",
                window_minutes=n,
                include_current=False,
                empty_value=0,
            )
            for n in (15, 30, 60, 90)
        ],
        FeatureSpec(
            name="f.payers_60m",
            event_types=frozenset({"TRANSFER"}),
            key_field="counterparty.account_id",
            agg="distinct",
            target_field="account_id",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.senders_15m",
            event_types=frozenset({"TRANSFER"}),
            key_field="counterparty.account_id",
            agg="distinct",
            target_field="account_id",
            window_minutes=15,
            include_current=True,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.senders_to_cp_60m",
            event_types=frozenset({"TRANSFER"}),
            key_field="counterparty.account_id",
            agg="distinct",
            target_field="account_id",
            window_minutes=60,
            include_current=True,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.small_card_10m",
            event_types=frozenset({"CARD_TXN"}),
            key_field="card_id",
            agg="count",
            window_minutes=10,
            include_current=False,
            empty_value=0,
            predicate=_pred_amount_lte_100,
        ),
        FeatureSpec(
            name="f.tr_max_60m",
            event_types=frozenset({"TRANSFER"}),
            key_field="account_id",
            agg="max",
            target_field="amount",
            window_minutes=60,
            include_current=False,
            empty_value=None,
        ),
    ]
    return {spec.name: spec for spec in specs}


FEATURE_SPECS: dict[str, FeatureSpec] = _build_feature_specs()

ALL_KNOWN_KEYWORDS: frozenset[str] = (
    EVENT_FIELD_KEYWORDS | BUILTIN_FACT_KEYWORDS | frozenset(FEATURE_SPECS.keys())
)


class FactResolver:
    """Computes event.<path>, built-in facts, and f.* features for a single event."""

    def __init__(
        self,
        event: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]],
        state: Any = None,
    ) -> None:
        self.event = event
        self.history = history
        self.state = state
        self._cache: dict[str, Any] = {}
        self._cur_ts: Optional[datetime] = parse_ts(event.get("ts"))
        self._cur_seq: Any = event.get("seq")
        self._parsed_history: Optional[list[tuple[int, Mapping[str, Any], Optional[datetime]]]] = None
        self._history_fraud_payees: Optional[set[str]] = None

    def _get_parsed_history(self) -> list[tuple[int, Mapping[str, Any], Optional[datetime]]]:
        if self._parsed_history is None:
            parsed: list[tuple[int, Mapping[str, Any], Optional[datetime]]] = []
            for idx, ev in enumerate(self.history):
                if ev is self.event:
                    continue
                if self._cur_seq is not None and ev.get("seq") == self._cur_seq:
                    continue
                parsed.append((idx, ev, parse_ts(ev.get("ts"))))
            self._parsed_history = parsed
        return self._parsed_history

    def get(self, keyword: str) -> Any:
        """Resolve any keyword from the table. Unknown keywords or undefined windows -> None."""
        if keyword in self._cache:
            return self._cache[keyword]

        value = self._compute(keyword)
        self._cache[keyword] = value
        return value

    def _compute(self, keyword: str) -> Any:
        if keyword.startswith("event."):
            if keyword not in EVENT_FIELD_KEYWORDS:
                return None
            return get_nested(self.event, keyword[6:])

        if keyword in BUILTIN_FACT_KEYWORDS:
            return self._compute_builtin(keyword)

        spec = FEATURE_SPECS.get(keyword)
        if spec is not None:
            return self._compute_feature(spec)

        return None

    # ---- Built-in facts ----

    def _compute_builtin(self, keyword: str) -> Any:
        ev_type = self.event.get("type")

        if keyword == "account.balance":
            if ev_type not in MONEY_OUT_TYPES:
                return None
            account_id = self.event.get("account_id")
            if not isinstance(account_id, str):
                return None
            return self._lookup_balance(account_id)

        if keyword == "txn.hour":
            if ev_type not in MONEY_OUT_TYPES or self._cur_ts is None:
                return None
            return self._cur_ts.astimezone(DHAKA_TZ).hour

        if keyword == "txn.geo_is_home":
            if ev_type not in MONEY_OUT_TYPES:
                return None
            geo = self.event.get("geo")
            home_geo = get_nested(self.event, "customer.home_geo")
            if not isinstance(geo, str) or not isinstance(home_geo, str):
                return None
            return geo == home_geo

        if keyword == "txn.amount_pct_of_monthly_avg":
            if ev_type not in MONEY_OUT_TYPES:
                return None
            amount = self.event.get("amount")
            avg = get_nested(self.event, "customer.avg_monthly_out")
            if not is_strict_int(amount) or not is_strict_int(avg):
                return None
            return (amount * 100) // max(1, avg)

        if keyword == "counterparty.is_new":
            if ev_type != "TRANSFER":
                return None
            cp = self.event.get("counterparty")
            if not isinstance(cp, Mapping):
                return None
            return cp.get("first_seen") is None

        if keyword == "counterparty.first_seen_days":
            if ev_type != "TRANSFER" or self._cur_ts is None:
                return None
            first_seen = get_nested(self.event, "counterparty.first_seen")
            if not isinstance(first_seen, str):
                return None
            try:
                first_date = date.fromisoformat(first_seen)
            except ValueError:
                return None
            event_date = self._cur_ts.astimezone(DHAKA_TZ).date()
            return (event_date - first_date).days

        if keyword == "counterparty.confirmed_fraud":
            if ev_type != "TRANSFER":
                return None
            cp_id = get_nested(self.event, "counterparty.account_id")
            if not isinstance(cp_id, str):
                return None
            return self._is_confirmed_fraud(cp_id)

        if keyword == "counterparty.mins_since_beneficiary_add":
            if ev_type != "TRANSFER" or self._cur_ts is None:
                return None
            cust_id = get_nested(self.event, "customer.id")
            cp_id = get_nested(self.event, "counterparty.account_id")
            if cust_id is None or cp_id is None:
                return None
            latest_ts: Optional[datetime] = None
            latest_idx = -1
            for idx, past, past_ts in self._get_parsed_history():
                if past.get("type") != "BENEFICIARY_ADD":
                    continue
                if past_ts is None or past_ts > self._cur_ts:
                    continue
                if not strict_equal(get_nested(past, "customer.id"), cust_id):
                    continue
                if not strict_equal(get_nested(past, "beneficiary.account_id"), cp_id):
                    continue
                if latest_ts is None or (past_ts, idx) > (latest_ts, latest_idx):
                    latest_ts = past_ts
                    latest_idx = idx
            if latest_ts is None:
                return None
            return (self._cur_ts - latest_ts) // timedelta(minutes=1)

        return None

    def _lookup_balance(self, account_id: str) -> Optional[int]:
        state = self.state
        if state is None:
            return None

        if hasattr(state, "get_balance") and callable(state.get_balance):
            val = state.get_balance(account_id)
            return val if is_strict_int(val) else None

        if hasattr(state, "balances") and isinstance(state.balances, Mapping):
            val = state.balances.get(account_id)
            return val if is_strict_int(val) else None

        if isinstance(state, Mapping):
            if "balances" in state and isinstance(state["balances"], Mapping):
                val = state["balances"].get(account_id)
                return val if is_strict_int(val) else None
            if "accounts" in state and isinstance(state["accounts"], Mapping):
                acct = state["accounts"].get(account_id)
                if isinstance(acct, Mapping):
                    val = acct.get("balance")
                    return val if is_strict_int(val) else None
                if is_strict_int(acct):
                    return acct
            val = state.get(account_id)
            return val if is_strict_int(val) else None

        return None

    def _is_confirmed_fraud(self, cp_id: str) -> bool:
        state = self.state
        if state is not None:
            if hasattr(state, "is_confirmed_fraud") and callable(state.is_confirmed_fraud):
                if state.is_confirmed_fraud(cp_id):
                    return True
            if hasattr(state, "confirmed_fraud_payees"):
                payees = state.confirmed_fraud_payees
                if payees and cp_id in payees:
                    return True
            if isinstance(state, Mapping):
                payees = state.get("confirmed_fraud_payees")
                if payees and cp_id in payees:
                    return True

        # Fallback / supplement: derive from ANALYST_VERDICT(FRAUD) events in history.
        if self._history_fraud_payees is None:
            transfers_by_seq: dict[Any, str] = {}
            fraud_payees: set[str] = set()
            for _, ev, _ in self._get_parsed_history():
                if ev.get("type") == "TRANSFER":
                    seq = ev.get("seq")
                    acct = get_nested(ev, "counterparty.account_id")
                    if seq is not None and isinstance(acct, str):
                        transfers_by_seq[seq] = acct
            for _, ev, _ in self._get_parsed_history():
                if ev.get("type") == "ANALYST_VERDICT" and ev.get("verdict") == "FRAUD":
                    ref = ev.get("ref_seq")
                    if ref in transfers_by_seq:
                        fraud_payees.add(transfers_by_seq[ref])
            self._history_fraud_payees = fraud_payees

        return cp_id in self._history_fraud_payees

    # ---- Declarative feature engine ----

    def _qualifies_static(self, ev: Mapping[str, Any], spec: FeatureSpec, key_val: Any) -> bool:
        if ev.get("type") not in spec.event_types:
            return False
        ev_key = get_nested(ev, spec.key_field)
        if not strict_equal(ev_key, key_val):
            return False
        if spec.predicate is not None and not spec.predicate(ev):
            return False
        return True

    def _compute_feature(self, spec: FeatureSpec) -> Any:
        key_val = get_nested(self.event, spec.key_field)
        if key_val is None or json_scalar_type(key_val) is None:
            return None
        if self._cur_ts is None:
            return None

        window_start: Optional[datetime] = (
            self._cur_ts - timedelta(minutes=spec.window_minutes)
            if spec.window_minutes is not None
            else None
        )

        # Collect qualifying events with their timestamps and history indices.
        qualifying: list[tuple[int, Mapping[str, Any], datetime]] = []
        for idx, past, past_ts in self._get_parsed_history():
            if past_ts is None:
                continue
            if past_ts > self._cur_ts:
                continue
            if window_start is not None and past_ts < window_start:
                continue
            if not self._qualifies_static(past, spec, key_val):
                continue
            qualifying.append((idx, past, past_ts))

        if spec.include_current and self._qualifies_static(self.event, spec, key_val):
            qualifying.append((len(self.history), self.event, self._cur_ts))

        if not qualifying:
            return spec.empty_value

        agg = spec.agg
        if agg == "count":
            return len(qualifying)

        if agg == "sum":
            assert spec.target_field is not None
            total = 0
            for _, ev, _ in qualifying:
                v = get_nested(ev, spec.target_field)
                if is_strict_int(v):
                    total += v
            return total

        if agg == "max":
            assert spec.target_field is not None
            vals = [
                v
                for _, ev, _ in qualifying
                if is_strict_int(v := get_nested(ev, spec.target_field))
            ]
            return max(vals) if vals else spec.empty_value

        if agg == "distinct":
            assert spec.target_field is not None
            seen: set[tuple[str, Any]] = set()
            for _, ev, _ in qualifying:
                v = get_nested(ev, spec.target_field)
                t = json_scalar_type(v)
                if t is not None:
                    seen.add((t, v))
            return len(seen)

        if agg == "latest":
            assert spec.target_field is not None
            _, latest_ev, _ = max(qualifying, key=lambda item: (item[2], item[0]))
            return get_nested(latest_ev, spec.target_field)

        if agg == "mins_since":
            _, _, latest_ts = max(qualifying, key=lambda item: (item[2], item[0]))
            return (self._cur_ts - latest_ts) // timedelta(minutes=1)

        return None


# ---------------------------------------------------------------------------
# Group-leader coordinated function API (Sections C, D, E)
# Thin wrappers around FactResolver & FEATURE_SPECS — zero duplicated logic.
# When `history` is omitted (None), automatically pulls the session's history
# from app.event_processor.processor.get_event_history(session_id).
# ---------------------------------------------------------------------------

def _resolve_history(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]],
) -> Sequence[Mapping[str, Any]]:
    if history is not None:
        return history
    session_id = event.get("session_id")
    if isinstance(session_id, str) and session_id:
        from app.event_processor.processor import get_event_history

        return get_event_history(session_id)
    return ()


def _calc_keyword(
    keyword: str,
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return FactResolver(event, _resolve_history(event, history), state).get(keyword)


# ---- Section C: Feature calculation (all 49 f.* keywords) ----

def calculate_agents_90m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.agents_90m", event, history, state)


def calculate_bills_20m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.bills_20m", event, history, state)


def calculate_card_30m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.card_30m", event, history, state)


def calculate_card_cnt_5m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.card_cnt_5m", event, history, state)


def calculate_card_count_10m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.card_count_10m", event, history, state)


def calculate_card_max_120m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.card_max_120m", event, history, state)


def calculate_card_max_30m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.card_max_30m", event, history, state)


def calculate_card_txn_15m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.card_txn_15m", event, history, state)


def calculate_cash_count_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.cash_count_60m", event, history, state)


def calculate_cash_max_45m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.cash_max_45m", event, history, state)


def calculate_cashouts_10m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.cashouts_10m", event, history, state)


def calculate_cp_senders_30m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.cp_senders_30m", event, history, state)


def calculate_cust_amt_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.cust_amt_60m", event, history, state)


def calculate_dev_big_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.dev_big_60m", event, history, state)


def calculate_dev_fail_30m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.dev_fail_30m", event, history, state)


def calculate_dev_people_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.dev_people_60m", event, history, state)


def calculate_devices_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.devices_60m", event, history, state)


def calculate_failed_25m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.failed_25m", event, history, state)


def calculate_failed_logins(
    event: Mapping[str, Any],
    window: int,
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    """f.failed_logins_{N}m — defined ONLY for N in (20, 30, 45, 60); other windows -> None."""
    if not is_strict_int(window) or window not in (20, 30, 45, 60):
        return None
    return _calc_keyword(f"f.failed_logins_{window}m", event, history, state)


def calculate_last_memo(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.last_memo", event, history, state)


def calculate_last_out_memo(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.last_out_memo", event, history, state)


def calculate_last_reset_method(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.last_reset_method", event, history, state)


def calculate_mins_since_device_change(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.mins_since_device_change", event, history, state)


def calculate_mins_since_fail(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.mins_since_fail", event, history, state)


def calculate_mins_since_login(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.mins_since_login", event, history, state)


def calculate_mins_since_out(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.mins_since_out", event, history, state)


def calculate_mins_since_reset(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.mins_since_reset", event, history, state)


def calculate_mins_since_sim_swap(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.mins_since_sim_swap", event, history, state)


def calculate_new_device(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.new_device", event, history, state)


def calculate_out_cnt_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.out_cnt_60m", event, history, state)


def calculate_out_count(
    event: Mapping[str, Any],
    window: int,
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    """f.out_count_{N}m — defined ONLY for N in (10, 15, 20, 25, 30); other windows -> None."""
    if not is_strict_int(window) or window not in (10, 15, 20, 25, 30):
        return None
    return _calc_keyword(f"f.out_count_{window}m", event, history, state)


def calculate_out_new_sum_90m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.out_new_sum_90m", event, history, state)


def calculate_out_sum_30m_inc(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.out_sum_30m_inc", event, history, state)


def calculate_out_sum(
    event: Mapping[str, Any],
    window: int,
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    """f.out_sum_{N}m — defined ONLY for N in (15, 30, 60, 90); other windows -> None."""
    if not is_strict_int(window) or window not in (15, 30, 60, 90):
        return None
    return _calc_keyword(f"f.out_sum_{window}m", event, history, state)


def calculate_payers_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.payers_60m", event, history, state)


def calculate_senders_15m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.senders_15m", event, history, state)


def calculate_senders_to_cp_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.senders_to_cp_60m", event, history, state)


def calculate_small_card_10m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.small_card_10m", event, history, state)


def calculate_tr_max_60m(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("f.tr_max_60m", event, history, state)


# ---- Section D: Built-in fact calculation ----

def calculate_account_balance(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("account.balance", event, history, state)


def calculate_txn_hour(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("txn.hour", event, history, state)


def calculate_geo_is_home(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("txn.geo_is_home", event, history, state)


def calculate_amount_pct_of_monthly_avg(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("txn.amount_pct_of_monthly_avg", event, history, state)


def calculate_counterparty_is_new(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("counterparty.is_new", event, history, state)


def calculate_first_seen_days(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("counterparty.first_seen_days", event, history, state)


def check_counterparty_confirmed_fraud(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("counterparty.confirmed_fraud", event, history, state)


def calculate_mins_since_beneficiary_add(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> Any:
    return _calc_keyword("counterparty.mins_since_beneficiary_add", event, history, state)


# ---- Section E: General fact & aggregation helpers ----

def get_event_field(event: Mapping[str, Any], field_path: str) -> Any:
    """Read a field from event using its dotted keyword path (with or without 'event.' prefix)."""
    if not isinstance(field_path, str) or not field_path:
        return None
    if field_path.startswith("event."):
        if field_path not in EVENT_FIELD_KEYWORDS:
            return None
        return get_nested(event, field_path[6:])
    full = f"event.{field_path}"
    if full not in EVENT_FIELD_KEYWORDS:
        return None
    return get_nested(event, field_path)


def calculate_builtin_facts(
    event: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> dict[str, Any]:
    """Calculate all 8 built-in facts for an event."""
    resolver = FactResolver(event, _resolve_history(event, history), state)
    return {kw: resolver.get(kw) for kw in sorted(BUILTIN_FACT_KEYWORDS)}


def calculate_all_features(
    event: Mapping[str, Any],
    required_features: Sequence[str],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> dict[str, Any]:
    """Calculate all requested fact/feature keywords for an event."""
    resolver = FactResolver(event, _resolve_history(event, history), state)
    return {kw: resolver.get(kw) for kw in required_features}


def get_required_facts(ruleset: Any) -> list[str]:
    """Extract all unique non-'event.' fact/feature keywords read by enabled rules."""
    from app.models.interfaces import CompiledRuleset, collect_ruleset_fact_names

    if isinstance(ruleset, CompiledRuleset):
        return list(ruleset.fact_names)
    if isinstance(ruleset, Mapping):
        if "fact_names" in ruleset and isinstance(ruleset["fact_names"], list):
            return list(ruleset["fact_names"])
        compiled = CompiledRuleset.from_dict(ruleset)
        return collect_ruleset_fact_names(compiled.rules)
    return []


def calculate_facts(
    event: Mapping[str, Any],
    active_ruleset: Any,
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    state: Any = None,
) -> dict[str, Any]:
    """Produce all non-'event.' facts required by enabled rules in active_ruleset."""
    required = get_required_facts(active_ruleset)
    return calculate_all_features(event, required, history=history, state=state)


def get_events_in_time_window(
    history: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    minutes: int,
) -> list[Mapping[str, Any]]:
    """Retrieve earlier events in history whose ts lies in [t - minutes, t] inclusive."""
    cur_ts = parse_ts(event.get("ts"))
    if cur_ts is None:
        return []
    cur_seq = event.get("seq")
    window_start = cur_ts - timedelta(minutes=minutes)
    out: list[Mapping[str, Any]] = []
    for past in history:
        if past is event:
            continue
        if cur_seq is not None and past.get("seq") == cur_seq:
            continue
        past_ts = parse_ts(past.get("ts"))
        if past_ts is not None and window_start <= past_ts <= cur_ts:
            out.append(past)
    return out


def _matches_filters(
    candidate: Mapping[str, Any],
    current_event: Mapping[str, Any],
    filters: Any,
) -> bool:
    if filters is None:
        return True
    if callable(filters):
        return bool(filters(candidate))
    if isinstance(filters, Mapping):
        for k, expected in filters.items():
            if k == "event_types":
                if candidate.get("type") not in expected:
                    return False
            elif k == "key_field":
                cur_val = get_nested(current_event, expected)
                if cur_val is None or not strict_equal(get_nested(candidate, expected), cur_val):
                    return False
            elif k == "predicate":
                if callable(expected) and not expected(candidate):
                    return False
            elif k in ("window_minutes", "include_current"):
                continue
            else:
                path = k[6:] if k.startswith("event.") else k
                actual = get_nested(candidate, path)
                if expected is None:
                    if actual is not None:
                        return False
                elif callable(expected):
                    if not expected(actual):
                        return False
                elif not strict_equal(actual, expected):
                    return False
        return True
    return True


def _filter_history_events(
    history: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    filters: Any = None,
) -> list[Mapping[str, Any]]:
    cur_ts = parse_ts(event.get("ts"))
    cur_seq = event.get("seq")
    window_minutes = (
        filters.get("window_minutes") if isinstance(filters, Mapping) else None
    )
    include_current = bool(
        filters.get("include_current", False) if isinstance(filters, Mapping) else False
    )

    if window_minutes is not None:
        base: list[Mapping[str, Any]] = get_events_in_time_window(history, event, window_minutes)
    else:
        base = []
        for past in history:
            if past is event:
                continue
            if cur_seq is not None and past.get("seq") == cur_seq:
                continue
            if cur_ts is not None:
                past_ts = parse_ts(past.get("ts"))
                if past_ts is not None and past_ts > cur_ts:
                    continue
            base.append(past)

    matched = [ev for ev in base if _matches_filters(ev, event, filters)]
    if include_current and _matches_filters(event, event, filters):
        matched.append(event)
    return matched


def get_latest_matching_event(
    history: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    event_type: Any,
    filters: Any = None,
) -> Optional[Mapping[str, Any]]:
    """Find the latest earlier event in history matching event_type (str or collection) and optional filters."""
    allowed_types = (
        {event_type} if isinstance(event_type, str) else set(event_type)
    )
    cur_ts = parse_ts(event.get("ts"))
    cur_seq = event.get("seq")
    best_ev: Optional[Mapping[str, Any]] = None
    best_key: Optional[tuple[datetime, int]] = None

    for idx, past in enumerate(history):
        if past is event:
            continue
        if cur_seq is not None and past.get("seq") == cur_seq:
            continue
        if past.get("type") not in allowed_types:
            continue
        past_ts = parse_ts(past.get("ts"))
        if past_ts is None:
            continue
        if cur_ts is not None and past_ts > cur_ts:
            continue
        if not _matches_filters(past, event, filters):
            continue
        sort_key = (past_ts, idx)
        if best_key is None or sort_key > best_key:
            best_key = sort_key
            best_ev = past
    return best_ev


def count_matching_events(
    history: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    filters: Any = None,
) -> int:
    """Count matching events in history."""
    return len(_filter_history_events(history, event, filters))


def sum_matching_amounts(
    history: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    filters: Any = None,
) -> int:
    """Sum integer event.amount across matching events (events without int amount skipped; 0 if none)."""
    total = 0
    for ev in _filter_history_events(history, event, filters):
        amt = ev.get("amount")
        if is_strict_int(amt):
            total += amt
    return total


def get_maximum_amount(
    history: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    filters: Any = None,
) -> Optional[int]:
    """Find the maximum integer event.amount across matching events (None if none)."""
    vals = [
        amt
        for ev in _filter_history_events(history, event, filters)
        if is_strict_int(amt := ev.get("amount"))
    ]
    return max(vals) if vals else None


def count_distinct_values(
    history: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    field: str,
    filters: Any = None,
) -> int:
    """Count distinct non-null typed JSON scalar values of field across matching events."""
    path = field[6:] if field.startswith("event.") else field
    seen: set[tuple[str, Any]] = set()
    for ev in _filter_history_events(history, event, filters):
        val = get_nested(ev, path)
        t = json_scalar_type(val)
        if t is not None:
            seen.add((t, val))
    return len(seen)
