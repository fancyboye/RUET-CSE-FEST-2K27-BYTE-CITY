"""Hybrid (regex + Gemini LLM) rule compiler for Night Watch."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from rules import llm_client
from rules.evaluator import is_num
from rules.keywords import (
    BUILTIN_FACTS,
    DECISIONS,
    EVENT_FIELDS,
    EVENT_TYPES,
    FEATURES,
    OPERATORS,
    REASON_CODES,
    is_readable_fact,
)

COMPILE_DEADLINE_S = 6.5
LLM_ATTEMPT_TIMEOUT_S = 5.0
MAX_CONDITION_DEPTH = 6  # Root (1) + up to 5 levels of nesting


class CompilationError(Exception):
    """Raised when a rule or ruleset cannot be compiled into a valid structure."""


# ---------------------------------------------------------------------------
# Thread-safe compilation caches
# ---------------------------------------------------------------------------
_cache_lock = threading.Lock()
_rule_cache: dict[str, dict[str, Any]] = {}
_ruleset_cache: dict[str, dict[str, Any]] = {}


def clear_compiler_cache() -> None:
    """Clear rule and ruleset compilation caches (useful in tests)."""
    with _cache_lock:
        _rule_cache.clear()
        _ruleset_cache.clear()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Deterministic regex extractors for outcomes & stop flag (§1.7)
# ---------------------------------------------------------------------------
_DECISION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("APPROVE", re.compile(r"\bapprove\s+it\b", re.IGNORECASE)),
    ("HOLD", re.compile(r"\bhold\s+it\b", re.IGNORECASE)),
    ("DECLINE", re.compile(r"\bdecline\s+it\b", re.IGNORECASE)),
]

_REASON_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ACCOUNT_TAKEOVER", re.compile(r"\bas\s+an\s+account\s+takeover\b", re.IGNORECASE)),
    ("MULE_ACTIVITY", re.compile(r"\bas\s+mule\s+activity\b", re.IGNORECASE)),
    ("SOCIAL_ENGINEERING_SCAM", re.compile(r"\bas\s+a\s+social\s+engineering\s+scam\b", re.IGNORECASE)),
    ("CARD_TESTING", re.compile(r"\bas\s+card\s+testing\b", re.IGNORECASE)),
    ("DORMANT_REACTIVATION", re.compile(r"\bas\s+a\s+dormant\s+reactivation\b", re.IGNORECASE)),
    ("NONE", re.compile(r"\bwith\s+no\s+fraud\s+reason\b", re.IGNORECASE)),
]

_FREEZE_PATTERN = re.compile(r"\bfreeze\s+the\s+account\b", re.IGNORECASE)
_STOP_TRUE_PATTERN = re.compile(r"\bdon['’]t\s+check\s+any\s+further\s+rules\b", re.IGNORECASE)
_STOP_FALSE_PATTERN = re.compile(r"\bkeep\s+checking\s+the\s+rest\b", re.IGNORECASE)


def extract_decision(text: str) -> str | None:
    """Extract APPROVE / HOLD / DECLINE from *text* via regex if unambiguous."""
    matches = [name for name, pat in _DECISION_PATTERNS if pat.search(text)]
    return matches[0] if len(matches) == 1 else None


def extract_reason(text: str) -> str | None:
    """Extract fraud reason code from *text* via regex if unambiguous."""
    matches = [name for name, pat in _REASON_PATTERNS if pat.search(text)]
    return matches[0] if len(matches) == 1 else None


def extract_freeze_flag(text: str) -> bool:
    """Return True if *text* says to freeze the account."""
    return bool(_FREEZE_PATTERN.search(text))


def extract_stop_flag(text: str) -> bool | None:
    """Extract stop flag from *text* via regex if unambiguous."""
    has_true = bool(_STOP_TRUE_PATTERN.search(text))
    has_false = bool(_STOP_FALSE_PATTERN.search(text))
    if has_true and not has_false:
        return True
    if has_false and not has_true:
        return False
    return None


# ---------------------------------------------------------------------------
# System prompt builder (single source of truth from rules.keywords)
# ---------------------------------------------------------------------------
def _build_system_prompt() -> str:
    event_types_str = "\n".join(f"- {k}: {v}" for k, v in EVENT_TYPES.items())
    event_fields_str = "\n".join(f"- {k}: {v}" for k, v in EVENT_FIELDS.items())
    builtins_str = "\n".join(f"- {k}: {v}" for k, v in BUILTIN_FACTS.items())
    features_str = "\n".join(f"- {k}: {v}" for k, v in FEATURES.items())

    return f"""You are a precise compiler for the Night Watch bank fraud rule language.
Convert one English rule into a single JSON object matching the output schema:
{{"when": <condition>, "then": {{"decision": ..., "reason": ..., "freeze": <bool>}}, "stop": <bool>}}

### 1. Condition Structure
A condition is one of:
- Leaf: {{"fact": "<keyword>", "op": "<operator>", "value": <value>}}
- All (AND): {{"all": [<condition>, ...]}}   (empty list [] is always true)
- Any (OR): {{"any": [<condition>, ...]}}    (empty list [] is always false)
- Not: {{"not": <condition>}}

### 2. Operators
- eq, neq: exact JSON type match; strings are case-sensitive with no trimming.
- gt, gte, lt, lte: numeric integer comparison.
- in, not_in: value is a JSON array.
- contains_any: value is a JSON array of strings (case-insensitive NFC substring match).
- is_missing: value is null (true when fact is missing or null).

### 3. Critical Mapping Rules (§1.7)
- Map each phrase to EXACTLY ONE keyword from the Keyword Table below.
- Watch near-duplicates carefully:
  * f.card_30m (count) vs f.card_max_30m (max amount)
  * f.out_count_{{10,15,20,25,30}}m vs f.out_cnt_60m
  * f.out_sum_{{15,30,60,90}}m (current event does NOT count) vs f.out_sum_30m_inc (current event ALSO counts)
  * f.payers_60m (current event does NOT count) vs f.senders_to_cp_60m (current event ALSO counts)
  * f.failed_25m vs f.failed_logins_{{20,30,45,60}}m
  * f.last_memo (TRANSFER only) vs f.last_out_memo (TRANSFER or MFS_CASHOUT)
- Windowed keywords ONLY exist for the listed N values:
  * f.out_count_{{10,15,20,25,30}}m
  * f.failed_logins_{{20,30,45,60}}m
  * f.out_sum_{{15,30,60,90}}m
  If the text asks for something NOT in the table (e.g., a risk score, or failed logins in 15 minutes), STILL emit a leaf with an invented fact name clearly not in the table (e.g., "undefined.failed_logins_15m"). NEVER drop that condition and NEVER substitute a nearby keyword.
- "the amount" -> event.amount; event fields are event.<dotted path>.
- Boundaries:
  * "X or more" / "at least X" -> gte
  * "X or less" / "no more than X" -> lte
  * "more than X" -> gt
  * "less than X" -> lt
  * "is not equal to" / "is something other than" -> neq
  * "it is not the case that ..." -> {{"not": ...}} over the whole group
  * "is missing or null" -> is_missing with value null
  * "is one of" -> in; "is none of" -> not_in
  * "contains any of these, ignoring case" -> contains_any
- Keep values EXACTLY: numbers as JSON integers (may be negative or >32-bit); quoted strings with exact case, spaces, and Bangla; booleans as true/false; null as null. When the text explicitly names a type ("the number 1", "the string \\"7000\\""), use that exact JSON type even if it differs from the fact's usual type.
- Published enums in plain words map to their exact enum string:
  * "sent by RTGS" -> event.rail eq "RTGS" (NPSB, BEFTN, RTGS, INTERNAL)
  * "elderly customers" -> event.customer.segment eq "ELDERLY" (STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL)
  * "aged 60 or more" -> event.customer.age_band eq "60+" (18-25, 26-35, 36-45, 46-59, 60+)
  * "a transfer" (when conditioning on event kind) -> event.type eq "TRANSFER"
  * online / POS -> event.entry_mode eq "ONLINE" / "POS"
  * FRAUD / LEGIT -> event.verdict
- "a payee they have never paid before" / "a payee this customer has never paid before" -> counterparty.is_new eq true.
- Empty groups:
  * "all of an empty list of conditions are met, which is always true" -> {{"all": []}}
  * "any one of an empty list..., which is never true" -> {{"any": []}}
  * "one of an empty list of values, which is never true" -> op "in" with value []
- Enforce the text literally. Never add fraud checks the text does not say.
- Outcome:
  * freeze is ONLY true on DECLINE when "freeze the account" is stated; otherwise false.

### 4. Keyword Table
#### Event Types (valid values for event.type)
{event_types_str}

#### Event Fields
{event_fields_str}

#### Built-in Facts
{builtins_str}

#### Features (f.*)
{features_str}

### 5. Worked Examples (Night 0 §1.7)
Example 1:
Text: "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
Output:
{{"when": {{"all": [{{"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}}, {{"fact": "counterparty.is_new", "op": "eq", "value": true}}, {{"any": [{{"fact": "event.amount", "op": "gte", "value": 50000}}, {{"fact": "f.out_count_10m", "op": "gte", "value": 1}}]}}]}}, "then": {{"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true}}, "stop": true}}

Example 2:
Text: "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
Output:
{{"when": {{"all": [{{"fact": "f.failed_logins_45m", "op": "gte", "value": 2}}, {{"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}}]}}, "then": {{"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": false}}, "stop": false}}"""


SYSTEM_PROMPT = _build_system_prompt()


# ---------------------------------------------------------------------------
# Parsing & extraction helpers
# ---------------------------------------------------------------------------
def parse_rule_text(
    text: str,
    *,
    error_feedback: str | None = None,
    timeout_s: float = LLM_ATTEMPT_TIMEOUT_S,
) -> dict[str, Any]:
    """Read and interpret English rule *text* via Gemini and return raw structured dict."""
    user_prompt = f"Compile this rule:\n{text}"
    if error_feedback:
        user_prompt += f"\n\nPrevious attempt failed validation: {error_feedback}\nFix it and return valid JSON."
    return llm_client.call_gemini_rule_parser(
        SYSTEM_PROMPT,
        user_prompt,
        timeout_s=timeout_s,
    )


def extract_conditions(text: str) -> dict[str, Any]:
    """Identify the condition tree for *text*."""
    parsed = parse_rule_text(text)
    when = parsed.get("when")
    if not isinstance(when, dict):
        raise CompilationError("LLM output missing 'when' condition object")
    return when


def _walk_leaves(condition: dict[str, Any]) -> list[dict[str, Any]]:
    if "all" in condition and isinstance(condition["all"], list):
        leaves: list[dict[str, Any]] = []
        for child in condition["all"]:
            leaves.extend(_walk_leaves(child))
        return leaves
    if "any" in condition and isinstance(condition["any"], list):
        leaves = []
        for child in condition["any"]:
            leaves.extend(_walk_leaves(child))
        return leaves
    if "not" in condition and isinstance(condition["not"], dict):
        return _walk_leaves(condition["not"])
    return [condition]


def extract_fact_keywords(text_or_condition: str | dict[str, Any]) -> list[str]:
    """Identify the fact/feature keywords referenced by *text_or_condition*."""
    cond = extract_conditions(text_or_condition) if isinstance(text_or_condition, str) else text_or_condition
    return [leaf["fact"] for leaf in _walk_leaves(cond) if isinstance(leaf.get("fact"), str)]


def extract_comparison_operator(text_or_condition: str | dict[str, Any]) -> list[str]:
    """Identify comparison operators referenced by *text_or_condition*."""
    cond = extract_conditions(text_or_condition) if isinstance(text_or_condition, str) else text_or_condition
    return [leaf["op"] for leaf in _walk_leaves(cond) if isinstance(leaf.get("op"), str)]


def extract_comparison_value(text_or_condition: str | dict[str, Any]) -> list[Any]:
    """Extract comparison values from *text_or_condition*."""
    cond = extract_conditions(text_or_condition) if isinstance(text_or_condition, str) else text_or_condition
    return [leaf.get("value") for leaf in _walk_leaves(cond)]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _validate_condition(cond: Any, depth: int = 1) -> None:
    if depth > MAX_CONDITION_DEPTH:
        raise CompilationError(f"Condition nesting exceeds maximum depth {MAX_CONDITION_DEPTH}")
    if not isinstance(cond, dict):
        raise CompilationError("Condition node must be a dict")

    keys = set(cond.keys())
    if keys == {"all"}:
        children = cond["all"]
        if not isinstance(children, list):
            raise CompilationError("'all' must be a list")
        for child in children:
            _validate_condition(child, depth + 1)
        return

    if keys == {"any"}:
        children = cond["any"]
        if not isinstance(children, list):
            raise CompilationError("'any' must be a list")
        for child in children:
            _validate_condition(child, depth + 1)
        return

    if keys == {"not"}:
        _validate_condition(cond["not"], depth + 1)
        return

    # Leaf node: note we do NOT reject unknown fact names (they evaluate as missing)
    if "fact" not in cond or "op" not in cond or "value" not in cond:
        raise CompilationError(f"Leaf condition missing required keys: {cond!r}")
    if not isinstance(cond["fact"], str) or not cond["fact"].strip():
        raise CompilationError(f"Invalid fact name: {cond.get('fact')!r}")
    op = cond["op"]
    if op not in OPERATORS:
        raise CompilationError(f"Invalid operator: {op!r}")

    val = cond["value"]
    if op in ("in", "not_in", "contains_any") and not isinstance(val, list):
        raise CompilationError(f"Operator {op!r} requires a list value, got {type(val).__name__}")
    if op in ("gt", "gte", "lt", "lte") and not is_num(val):
        raise CompilationError(f"Operator {op!r} requires a numeric value, got {type(val).__name__}")


def validate_compiled_rule(rule: Any) -> dict[str, Any]:
    """Validate structure and values of a compiled rule; raise CompilationError if invalid."""
    if not isinstance(rule, dict):
        raise CompilationError("Compiled rule must be a dict")
    if rule.get("enabled") is False:
        return rule

    _validate_condition(rule.get("when"), depth=1)

    then = rule.get("then")
    if not isinstance(then, dict):
        raise CompilationError("Compiled rule missing 'then' dict")

    decision = then.get("decision")
    if decision not in DECISIONS:
        raise CompilationError(f"Invalid decision: {decision!r}")

    reason = then.get("reason")
    if reason not in REASON_CODES:
        raise CompilationError(f"Invalid reason: {reason!r}")

    freeze = then.get("freeze")
    if not isinstance(freeze, bool):
        raise CompilationError(f"'freeze' must be a bool, got {type(freeze).__name__}")
    if decision != "DECLINE" and freeze:
        then["freeze"] = False

    stop = rule.get("stop")
    if not isinstance(stop, bool):
        raise CompilationError(f"'stop' must be a bool, got {type(stop).__name__}")

    return rule


def validate_compiled_ruleset(ruleset: Any) -> dict[str, Any]:
    """Validate a complete compiled ruleset; raise CompilationError if invalid."""
    if not isinstance(ruleset, dict):
        raise CompilationError("Compiled ruleset must be a dict")
    default = ruleset.get("default")
    if not isinstance(default, dict):
        raise CompilationError("Compiled ruleset missing 'default'")
    if default.get("decision") not in DECISIONS:
        raise CompilationError(f"Invalid default decision: {default.get('decision')!r}")
    if default.get("reason") not in REASON_CODES:
        raise CompilationError(f"Invalid default reason: {default.get('reason')!r}")

    rules = ruleset.get("rules")
    if not isinstance(rules, list):
        raise CompilationError("Compiled ruleset 'rules' must be a list")
    for r in rules:
        validate_compiled_rule(r)
    return ruleset


# ---------------------------------------------------------------------------
# Core compilation API
# ---------------------------------------------------------------------------
def _apply_regex_outcome_overrides(text: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Cross-check LLM outcome/stop against deterministic regexes and prefer regex."""
    then = dict(raw.get("then") or {})

    regex_decision = extract_decision(text)
    if regex_decision is not None:
        then["decision"] = regex_decision

    regex_reason = extract_reason(text)
    if regex_reason is not None:
        then["reason"] = regex_reason

    decision = then.get("decision")
    if decision == "DECLINE":
        then["freeze"] = extract_freeze_flag(text)
    else:
        then["freeze"] = False

    regex_stop = extract_stop_flag(text)
    stop = regex_stop if regex_stop is not None else raw.get("stop")

    return {
        "when": raw.get("when"),
        "then": then,
        "stop": stop,
    }


def compile_rule(
    rule: dict[str, Any],
    *,
    timeout_s: float = LLM_ATTEMPT_TIMEOUT_S,
) -> dict[str, Any]:
    """Compile a single English rule into its structured representation."""
    rule_id = rule["id"]
    priority = rule["priority"]
    enabled = rule.get("enabled", True)

    if not enabled:
        return {
            "id": rule_id,
            "priority": priority,
            "enabled": False,
        }

    text = rule["text"]
    cache_key = _hash_text(text)
    with _cache_lock:
        cached = _rule_cache.get(cache_key)
    if cached is not None:
        return {
            "id": rule_id,
            "priority": priority,
            "enabled": True,
            "when": cached["when"],
            "then": dict(cached["then"]),
            "stop": cached["stop"],
        }

    last_err: str | None = None
    for attempt in range(2):
        try:
            raw = parse_rule_text(
                text,
                error_feedback=last_err if attempt > 0 else None,
                timeout_s=timeout_s,
            )
            merged = _apply_regex_outcome_overrides(text, raw)
            compiled_body = validate_compiled_rule(merged)
            with _cache_lock:
                _rule_cache[cache_key] = compiled_body
            return {
                "id": rule_id,
                "priority": priority,
                "enabled": True,
                "when": compiled_body["when"],
                "then": dict(compiled_body["then"]),
                "stop": compiled_body["stop"],
            }
        except CompilationError as exc:
            last_err = str(exc)
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)

    raise CompilationError(f"Failed to compile rule {rule_id}: {last_err}")


def get_read_facts(compiled_ruleset: dict[str, Any]) -> list[str]:
    """Return sorted list of known built-in/f.* facts read by enabled rules."""
    facts: set[str] = set()
    for rule in compiled_ruleset.get("rules", []):
        if not rule.get("enabled", True):
            continue
        when = rule.get("when")
        if not isinstance(when, dict):
            continue
        for kw in extract_fact_keywords(when):
            if is_readable_fact(kw):
                facts.add(kw)
    return sorted(facts)


def compile_ruleset(
    ruleset: dict[str, Any],
    *,
    deadline_s: float = COMPILE_DEADLINE_S,
) -> dict[str, Any]:
    """Compile a complete ruleset in parallel, returning compiled ruleset or raising CompilationError."""
    rs_key = _hash_json(ruleset)
    with _cache_lock:
        cached_rs = _ruleset_cache.get(rs_key)
    if cached_rs is not None:
        return cached_rs

    input_rules = ruleset.get("rules", [])
    compiled_rules: list[dict[str, Any]] = []
    enabled_rules = [r for r in input_rules if r.get("enabled", True)]
    disabled_rules = [
        {"id": r["id"], "priority": r["priority"], "enabled": False}
        for r in input_rules
        if not r.get("enabled", True)
    ]

    if enabled_rules:
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=min(len(enabled_rules), 8)) as pool:
            futures = [pool.submit(compile_rule, r) for r in enabled_rules]
            for fut in futures:
                remaining = deadline_s - (time.monotonic() - start)
                if remaining <= 0:
                    raise CompilationError("Ruleset compilation exceeded deadline")
                try:
                    compiled_rules.append(fut.result(timeout=remaining))
                except FuturesTimeoutError as exc:
                    raise CompilationError("Ruleset compilation timed out") from exc
                except CompilationError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise CompilationError(f"Unexpected compilation error: {exc}") from exc

    all_rules = sorted(
        compiled_rules + disabled_rules,
        key=lambda r: (r["priority"], r["id"]),
    )

    compiled_ruleset: dict[str, Any] = {
        "version": ruleset.get("version", ""),
        "default": {
            "decision": (ruleset.get("default") or {}).get("decision", "APPROVE"),
            "reason": (ruleset.get("default") or {}).get("reason", "NONE"),
        },
        "rules": all_rules,
    }
    compiled_ruleset["read_facts"] = get_read_facts(compiled_ruleset)
    validate_compiled_ruleset(compiled_ruleset)

    with _cache_lock:
        _ruleset_cache[rs_key] = compiled_ruleset
    return compiled_ruleset
