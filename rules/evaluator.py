"""Rule evaluator and exact operator semantics for Night Watch (Rule Language §1.3–1.5)."""

from __future__ import annotations

import unicodedata
from typing import Any

from rules.keywords import is_known_fact

MISSING = object()

_DECISION_SEVERITY: dict[str, int] = {
    "APPROVE": 0,
    "HOLD": 1,
    "DECLINE": 2,
}


def is_num(x: Any) -> bool:
    """Return True if *x* is an int or float, strictly excluding booleans."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def same_json_type(a: Any, b: Any) -> bool:
    """Return True if *a* and *b* share the same JSON primitive type (bool, str, or num)."""
    if isinstance(a, bool) and isinstance(b, bool):
        return True
    if isinstance(a, str) and isinstance(b, str):
        return True
    if is_num(a) and is_num(b):
        return True
    return False


def is_fact_missing(fact: Any) -> bool:
    """Return True if *fact* is the MISSING sentinel or None."""
    return fact is MISSING or fact is None


def op_eq(fact: Any, value: Any) -> bool:
    return not is_fact_missing(fact) and same_json_type(fact, value) and fact == value


def op_neq(fact: Any, value: Any) -> bool:
    return not is_fact_missing(fact) and same_json_type(fact, value) and fact != value


def op_gt(fact: Any, value: Any) -> bool:
    return is_num(fact) and is_num(value) and fact > value


def op_gte(fact: Any, value: Any) -> bool:
    return is_num(fact) and is_num(value) and fact >= value


def op_lt(fact: Any, value: Any) -> bool:
    return is_num(fact) and is_num(value) and fact < value


def op_lte(fact: Any, value: Any) -> bool:
    return is_num(fact) and is_num(value) and fact <= value


def op_in(fact: Any, values: Any) -> bool:
    if is_fact_missing(fact) or not isinstance(values, list):
        return False
    return any(same_json_type(e, fact) and e == fact for e in values)


def op_not_in(fact: Any, values: Any) -> bool:
    if is_fact_missing(fact) or not isinstance(values, list):
        return False
    if not (isinstance(fact, (bool, str)) or is_num(fact)):
        return False
    return not any(same_json_type(e, fact) and e == fact for e in values)


def op_contains_any(fact: Any, values: Any) -> bool:
    if not isinstance(fact, str) or not isinstance(values, list):
        return False
    norm_fact = unicodedata.normalize("NFC", fact).lower()
    for item in values:
        if isinstance(item, str):
            norm_item = unicodedata.normalize("NFC", item).lower()
            if norm_item in norm_fact:
                return True
    return False


def op_is_missing(fact: Any, _value: Any = None) -> bool:
    return is_fact_missing(fact)


_OPERATORS = {
    "eq": op_eq,
    "neq": op_neq,
    "gt": op_gt,
    "gte": op_gte,
    "lt": op_lt,
    "lte": op_lte,
    "in": op_in,
    "not_in": op_not_in,
    "contains_any": op_contains_any,
    "is_missing": op_is_missing,
}


def compare_values(fact: Any, operator: str, value: Any) -> bool:
    """Compare *fact* against *value* using *operator* with strict Night Watch semantics."""
    fn = _OPERATORS.get(operator)
    if fn is None:
        return False
    return fn(fact, value)


def resolve_fact(name: str, facts: dict[str, Any], event: dict[str, Any] | None = None) -> Any:
    """Resolve a keyword from *event* (for event.*) or *facts* (built-ins / f.*)."""
    if not is_known_fact(name):
        return MISSING

    if name.startswith("event."):
        if event is not None:
            cur: Any = event
            for part in name[len("event."):].split("."):
                if not isinstance(cur, dict) or part not in cur:
                    return MISSING
                cur = cur[part]
            return MISSING if cur is None else cur
        # Fallback if evaluate_condition was called directly with event.* keys in facts
        val = facts.get(name, MISSING)
        return MISSING if val is None else val

    val = facts.get(name, MISSING)
    return MISSING if val is None else val


def evaluate_leaf_condition(
    condition: dict[str, Any],
    facts: dict[str, Any],
    event: dict[str, Any] | None = None,
) -> bool:
    """Resolve the leaf's fact and compare it with its operator and value."""
    fact_name = condition.get("fact", "")
    op = condition.get("op", "")
    value = condition.get("value")
    fact_val = resolve_fact(fact_name, facts, event=event)
    return compare_values(fact_val, op, value)


def evaluate_all(
    conditions: list[dict[str, Any]],
    facts: dict[str, Any],
    event: dict[str, Any] | None = None,
) -> bool:
    """Logical AND over *conditions*. Empty list returns True."""
    return all(evaluate_condition(c, facts, event=event) for c in conditions)


def evaluate_any(
    conditions: list[dict[str, Any]],
    facts: dict[str, Any],
    event: dict[str, Any] | None = None,
) -> bool:
    """Logical OR over *conditions*. Empty list returns False."""
    return any(evaluate_condition(c, facts, event=event) for c in conditions)


def evaluate_not(
    condition: dict[str, Any],
    facts: dict[str, Any],
    event: dict[str, Any] | None = None,
) -> bool:
    """Logical NOT over *condition* (missing leaf -> False -> NOT turns it into True)."""
    return not evaluate_condition(condition, facts, event=event)


def evaluate_condition(
    condition: dict[str, Any],
    facts: dict[str, Any],
    event: dict[str, Any] | None = None,
) -> bool:
    """Evaluate a condition node (all / any / not / leaf)."""
    if "all" in condition:
        return evaluate_all(condition["all"], facts, event=event)
    if "any" in condition:
        return evaluate_any(condition["any"], facts, event=event)
    if "not" in condition:
        return evaluate_not(condition["not"], facts, event=event)
    return evaluate_leaf_condition(condition, facts, event=event)


def get_default_decision(ruleset: dict[str, Any]) -> dict[str, str]:
    """Return the ruleset's default {decision, reason}."""
    default = ruleset.get("default") or {}
    return {
        "decision": default.get("decision", "APPROVE"),
        "reason": default.get("reason", "NONE"),
    }


def combine_decisions(matched_thens: list[dict[str, Any]]) -> tuple[str, list[str], bool]:
    """Combine multiple matched rule outcomes.

    # TEAM: confirm — spec does not explicitly state how to combine multiple
    # non-stop matched rules. Default: most severe decision (DECLINE > HOLD > APPROVE),
    # deduplicated reason_codes in evaluation order, freeze=True iff final decision is
    # DECLINE and at least one matched DECLINE rule has freeze=True.
    """
    best_decision = "APPROVE"
    best_rank = -1
    reason_codes: list[str] = []
    seen_reasons: set[str] = set()
    decline_freeze = False

    for then in matched_thens:
        dec = then["decision"]
        rank = _DECISION_SEVERITY.get(dec, 0)
        if rank > best_rank:
            best_rank = rank
            best_decision = dec

        reason = then["reason"]
        if reason not in seen_reasons:
            seen_reasons.add(reason)
            reason_codes.append(reason)

        if dec == "DECLINE" and then.get("freeze", False):
            decline_freeze = True

    freeze = best_decision == "DECLINE" and decline_freeze
    return best_decision, reason_codes, freeze


def build_rule_result(
    matched_rules: list[dict[str, Any]],
    default: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the final evaluation result from matched compiled rules."""
    if not matched_rules:
        d = default or {"decision": "APPROVE", "reason": "NONE"}
        return {
            "decision": d["decision"],
            "reason_codes": [d["reason"]],
            "matched_rules": [],
            "freeze": False,
            "matched": [],
        }

    matched_thens = [r["then"] for r in matched_rules]
    decision, reason_codes, freeze = combine_decisions(matched_thens)
    return {
        "decision": decision,
        "reason_codes": reason_codes,
        "matched_rules": [r["id"] for r in matched_rules],
        "freeze": freeze,
        "matched": list(matched_rules),
    }


def evaluate_rules(
    event: dict[str, Any],
    facts: dict[str, Any],
    ruleset: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all enabled rules in (priority, id) ascending order."""
    default = get_default_decision(ruleset)
    enabled_rules = [r for r in ruleset.get("rules", []) if r.get("enabled", True)]
    ordered = sorted(enabled_rules, key=lambda r: (r["priority"], r["id"]))

    matched: list[dict[str, Any]] = []
    for rule in ordered:
        if evaluate_condition(rule["when"], facts, event=event):
            matched.append(rule)
            if rule.get("stop", False):
                break

    return build_rule_result(matched, default=default)


def _format_fact_value(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def build_explanation(result: dict[str, Any], facts: dict[str, Any]) -> str:
    """Build a Night-0-style human-readable explanation string."""
    decision = result["decision"]
    matched_ids = result.get("matched_rules", [])
    reasons = ", ".join(result.get("reason_codes", []))
    rule_part = ", ".join(matched_ids) if matched_ids else "default"

    if facts:
        facts_part = ", ".join(f"{k}={_format_fact_value(v)}" for k, v in facts.items())
        return f"{decision} by {rule_part} ({reasons}); facts: {facts_part}."
    return f"{decision} by {rule_part} ({reasons})."
