"""Rule Language evaluator: executes a CompiledRuleset against a FactResolver."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from app.models.interfaces import (
    CompiledRule,
    CompiledRuleset,
    EvalResult,
    FactResolverProtocol,
    RuleOutcome,
)
from app.rule_engine.operators import apply_operator

_DECISION_SEVERITY: dict[str, int] = {
    "APPROVE": 0,
    "HOLD": 1,
    "DECLINE": 2,
}


def eval_condition(condition: Mapping[str, Any], resolver: FactResolverProtocol) -> bool:
    """Evaluate a condition AST node to an exact bool. Never raises."""
    if not isinstance(condition, Mapping):
        return False

    if "fact" in condition:
        fact_name = condition.get("fact")
        op = condition.get("op")
        if not isinstance(fact_name, str) or not isinstance(op, str):
            return False
        fact_val = resolver.get(fact_name)
        return apply_operator(op, fact_val, condition.get("value"))

    if "all" in condition:
        children = condition["all"]
        if not isinstance(children, (list, tuple)):
            return False
        return all(eval_condition(child, resolver) for child in children)

    if "any" in condition:
        children = condition["any"]
        if not isinstance(children, (list, tuple)):
            return False
        return any(eval_condition(child, resolver) for child in children)

    if "not" in condition:
        return not eval_condition(condition["not"], resolver)

    return False


def combine_matches(
    matched: Sequence[CompiledRule],
    default: RuleOutcome,
) -> tuple[str, list[str]]:
    """Combine multiple matched rules into the final (decision, reason_codes).

    SPEC NOTE (verified against original PDFs):
    Neither Night_Watch_Problem_Statement.pdf (§10.2, p. 13) nor
    Night_Watch_Rule_Language.pdf (§1.2, p. 4) explicitly states a conflict-
    resolution formula when multiple non-stop rules match with different decisions.
    Clues confirmed in the PDFs:
      - Problem Statement §8.2 (p. 11): reason_codes comes from matched rules,
        "Order matters", and ["NONE"] when nothing to report.
      - Problem Statement §10.2 step 6 (p. 13): "The final decision is DECLINE and
        any matched DECLINE rule has freeze: true".
    Isolated policy used here:
      - If no rule matched: return (default.decision, [default.reason]).
      - Decision: most severe decision among matched rules wins (DECLINE > HOLD > APPROVE).
      - reason_codes: reasons of matched rules in evaluation order without duplicates;
        if any non-'NONE' fraud reason is present, 'NONE' is omitted; otherwise ['NONE'].
    """
    if not matched:
        return default.decision, [default.reason]

    best_decision = max(
        (rule.then.decision for rule in matched),
        key=lambda d: _DECISION_SEVERITY.get(d, -1),
    )

    reasons: list[str] = []
    seen: set[str] = set()
    for rule in matched:
        r = rule.then.reason
        if r not in seen:
            seen.add(r)
            reasons.append(r)

    non_none = [r for r in reasons if r != "NONE"]
    reason_codes = non_none if non_none else ["NONE"]

    return best_decision, reason_codes


def _build_explanation(
    decision: str,
    reason_codes: list[str],
    matched_ids: list[str],
    freeze_requested: bool,
) -> str:
    if not matched_ids:
        return f"No rule matched; applied ruleset default {decision} ({', '.join(reason_codes)})."
    base = (
        f"Decision {decision} ({', '.join(reason_codes)}) "
        f"from matched rules: {', '.join(matched_ids)}."
    )
    if freeze_requested:
        base += " Account freeze requested."
    return base


def evaluate(compiled: CompiledRuleset, resolver: FactResolverProtocol) -> EvalResult:
    """Evaluate a compiled ruleset against a FactResolver and build EvalResult.

    - Enabled rules are evaluated in ascending (priority, id) order.
    - A matched rule with stop=True ends rule evaluation immediately.
    - If no rule matches, the ruleset default is used.
    - freeze_requested is True iff final decision is DECLINE and any matched
      DECLINE rule has freeze=True.
    - facts contains every non-'event.' fact keyword read by any enabled rule
      in the ruleset (even rules after a stop rule), with None for missing values.
    """
    enabled_rules = sorted(
        (r for r in compiled.rules if r.enabled),
        key=lambda r: (r.priority, r.id),
    )

    matched: list[CompiledRule] = []
    for rule in enabled_rules:
        if eval_condition(rule.when, resolver):
            matched.append(rule)
            if rule.stop:
                break

    decision, reason_codes = combine_matches(matched, compiled.default)
    matched_ids = [r.id for r in matched]
    freeze_requested = decision == "DECLINE" and any(
        r.then.decision == "DECLINE" and r.then.freeze for r in matched
    )

    facts: dict[str, Any] = {name: resolver.get(name) for name in compiled.fact_names}
    explanation = _build_explanation(decision, reason_codes, matched_ids, freeze_requested)

    return EvalResult(
        decision=decision,
        reason_codes=reason_codes,
        matched_rules=matched_ids,
        freeze_requested=freeze_requested,
        facts=facts,
        explanation=explanation,
    )
