"""Natural-English rule compiler for Night Watch.

Compiles spoken-English rulesets into CompiledRuleset ASTs:
- Provider-agnostic call_llm(prompt) reading LLM_PROVIDER, LLM_MODEL, LLM_API_KEY
- One LLM call per uncached enabled rule, executed in parallel within a ~5s budget
- Temperature 0, strict JSON output, full Keyword Table + Rule Language §1.7 prompt
- Thread-safe SHA-256 text cache
- Strict AST validator (operators, keywords, value types, nesting <= 5)
- Deterministic fallback parser for common §1.7 phrasings if LLM fails/unavailable
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Mapping, Optional

import requests

try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv()
except ImportError:
    pass

from app.models.schemas import (
    ALLOWED_OPERATORS,
    DECISIONS,
    RULE_REASONS,
    CompilationError,
    CompiledRule,
    CompiledRuleset,
    RuleOutcome,
    collect_ruleset_fact_names,
)
from app.rule_engine.operators import is_strict_int, json_scalar_type


def _get_known_keywords() -> frozenset[str]:
    """Lazily import ALL_KNOWN_KEYWORDS to avoid circular import with app.event_processor."""
    from app.event_processor.features import ALL_KNOWN_KEYWORDS

    return ALL_KNOWN_KEYWORDS

DEFAULT_BUDGET_SECONDS = 5.0
MIN_RETRY_REMAINING_SECONDS = 1.5
MAX_NESTING_DEPTH = 5

_CACHE_LOCK = threading.Lock()
_RULE_CACHE: dict[str, dict[str, Any]] = {}


def clear_cache() -> None:
    """Clear the compiled-rule text hash cache (useful in tests)."""
    with _CACHE_LOCK:
        _RULE_CACHE.clear()


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# JSON Schema & System Prompt (full Keyword Table + Rule Language §1.7)
# ---------------------------------------------------------------------------

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_VALUE_SCALAR_SCHEMA: dict[str, Any] = {
    "anyOf": [
        {"type": "string"},
        {"type": "integer"},
        {"type": "boolean"},
    ]
}

RULE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "when": {"$ref": "#/$defs/condition"},
        "then": {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": list(DECISIONS)},
                "reason": {"type": "string", "enum": list(RULE_REASONS)},
                "freeze": {"type": "boolean"},
            },
            "required": ["decision", "reason", "freeze"],
        },
        "stop": {"type": "boolean"},
    },
    "required": ["when", "then", "stop"],
    "$defs": {
        "condition": {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "fact": {"type": "string"},
                        "op": {"type": "string", "enum": list(ALLOWED_OPERATORS)},
                        "value": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "integer"},
                                {"type": "boolean"},
                                {"type": "null"},
                                {"type": "array", "items": _VALUE_SCALAR_SCHEMA},
                            ]
                        },
                    },
                    "required": ["fact", "op", "value"],
                },
                {
                    "type": "object",
                    "properties": {
                        "all": {"type": "array", "items": {"$ref": "#/$defs/condition"}},
                    },
                    "required": ["all"],
                },
                {
                    "type": "object",
                    "properties": {
                        "any": {"type": "array", "items": {"$ref": "#/$defs/condition"}},
                    },
                    "required": ["any"],
                },
                {
                    "type": "object",
                    "properties": {
                        "not": {"$ref": "#/$defs/condition"},
                    },
                },
            ]
        }
    },
}


SYSTEM_PROMPT: str = """You are an exact compiler for the Night Watch fraud rule language.
Translate ONE spoken-English fraud rule into ONE JSON object with keys: "when", "then", "stop".
Output ONLY valid JSON. Never add fraud logic of your own; enforce the English text literally.

## Output Format
{
  "when": <condition>,
  "then": {
    "decision": "APPROVE" | "HOLD" | "DECLINE",
    "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
    "freeze": true | false
  },
  "stop": true | false
}

Condition forms (nesting depth <= 5):
- Leaf: {"fact": "<keyword>", "op": "<operator>", "value": <value>}  (for is_missing, set "value": null)
- All:  {"all": [<condition>, ...]}   (empty [] is always true)
- Any:  {"any": [<condition>, ...]}   (empty [] is always false)
- Not:  {"not": <condition>}

Allowed operators:
- eq, neq: exact scalar match (strings case-sensitive, no trimming)
- gt, gte, lt, lte: integer comparisons ONLY
- in, not_in: array of scalars (always use a list even for 1 element)
- contains_any: array of strings (case-insensitive NFC substring match)
- is_missing: fact is missing or null

## Rule Language §1.7 Conventions
- Boundaries:
  * "X or more", "at least X" -> gte
  * "X or less", "no more than X" -> lte
  * "more than X" -> gt
  * "less than X" -> lt
- Not / missing:
  * "is not equal to", "is something other than" -> neq (NEVER not_in)
  * "is one of" -> in; "is none of" -> not_in (even for 1 element)
  * "it is not the case that ..." -> {"not": ...} wrapping the whole group it covers
  * "is missing or null" -> is_missing
  * "contains any of these, ignoring case: ..." -> contains_any (keep exact strings inside double quotes)
- Empty list / group:
  * "one of an empty list of values" -> op "in", value []
  * "none of an empty list of values" -> op "not_in", value []
  * "all of an empty list of conditions" -> {"all": []}
  * "any of an empty list of conditions" -> {"any": []}
- Explicit types:
  * "the number 1" -> 1 (integer, NOT boolean)
  * "the string \"7000\"" -> "7000" (string, NOT integer)
  * booleans -> true / false; null -> null
- Published enums:
  * event.type: LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT
  * event.customer.segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL
  * event.customer.age_band: 18-25, 26-35, 36-45, 46-59, 60+
  * event.rail: NPSB, BEFTN, RTGS, INTERNAL
  * event.entry_mode: ONLINE, POS
  * event.verdict: FRAUD, LEGIT
- Outcomes:
  * Decision: "approve" -> APPROVE, "hold" -> HOLD, "decline" -> DECLINE
  * Reason: "account takeover" -> ACCOUNT_TAKEOVER, "mule activity" -> MULE_ACTIVITY, "social engineering scam" -> SOCIAL_ENGINEERING_SCAM, "card testing" -> CARD_TESTING, "dormant reactivation" -> DORMANT_REACTIVATION, "no fraud reason" -> NONE
  * Freeze: "freeze the account" -> freeze: true (ONLY on DECLINE; otherwise false)
  * Stop: "don't check any further rules" -> stop: true; "keep checking the rest" -> stop: false

## UNDEFINED FACTS / WINDOWS
If the rule text mentions ANY metric, fact, or time window NOT in the Keyword Table below
(for example a risk score, or failed logins over 10 minutes), emit a leaf with fact
"unknown.<slug>" (e.g. "unknown.risk_score", "unknown.failed_logins_10m").
NEVER substitute a different window or invent a keyword.

## KEYWORD TABLE
### Event fields (event.*)
- event.type: event type
- event.amount: amount in whole Taka
- event.account_id: customer's account id
- event.customer.id: customer id
- event.customer.segment: STUDENT|SALARIED|BUSINESS|ELDERLY|EXPAT_FAMILY|GENERAL
- event.customer.age_band: 18-25|26-35|36-45|46-59|60+
- event.customer.account_age_days: days since account opened
- event.customer.last_active_days: days since customer last active before tonight
- event.customer.avg_monthly_out: customer average monthly outgoing amount in Taka
- event.customer.home_geo: customer usual city or district
- event.geo: where this event was made (transfer, MFS cash-out, login)
- event.device_id: device used (transfer, login, password reset)
- event.rail: transfer rail (NPSB|BEFTN|RTGS|INTERNAL)
- event.memo: free text memo on transfer or MFS cash-out
- event.counterparty.account_id: payee account (transfer)
- event.counterparty.bank: payee bank (transfer)
- event.counterparty.name: payee name (transfer)
- event.counterparty.first_seen: date customer first paid payee or null (transfer)
- event.agent_id: MFS agent id (MFS cash-out)
- event.card_id: card id (card payment)
- event.merchant.id: merchant id (card payment)
- event.merchant.category: merchant category e.g. GROCERY (card payment)
- event.merchant.country: merchant country e.g. BD (card payment)
- event.entry_mode: ONLINE|POS (card payment)
- event.biller_category: biller category e.g. ELECTRICITY (bill payment)
- event.source: salary payer (salary credit)
- event.source_country: remittance origin country (incoming remittance)
- event.success: whether login succeeded (login)
- event.old_device_id: device before change (device change)
- event.new_device_id: device after change (device change)
- event.method: password reset method e.g. SMS_OTP|CALL_CENTER (password reset)
- event.beneficiary.account_id: saved payee account (beneficiary add)
- event.beneficiary.bank: saved payee bank (beneficiary add)
- event.beneficiary.name: saved payee name (beneficiary add)
- event.ref_seq: earlier event seq (analyst verdict)
- event.verdict: FRAUD|LEGIT (analyst verdict)

### Built-in facts
- account.balance: spendable balance of account_id just before this event (money-out only)
- txn.hour: Dhaka clock hour 0-23 (money-out only)
- txn.geo_is_home: whether geo equals customer.home_geo (money-out with geo only)
- txn.amount_pct_of_monthly_avg: floor(amount*100/max(1,avg_monthly_out)) (money-out only)
- counterparty.is_new: transfer to a payee this customer has never paid before (TRANSFER only)
- counterparty.first_seen_days: calendar days in Dhaka since customer first paid payee (TRANSFER only)
- counterparty.confirmed_fraud: payee confirmed as fraudster by analysts (TRANSFER only)
- counterparty.mins_since_beneficiary_add: full minutes since customer last added this payee as beneficiary (TRANSFER only)

### Features (f.*) — ONLY these exact names & windows exist!
- f.agents_90m: distinct event.agent_id among MFS_CASHOUT of same account_id in 90m (includes current)
- f.bills_20m: count earlier BILL_PAY of same account_id in 20m (excl current)
- f.card_cnt_5m: count earlier CARD_TXN of same card_id in 5m (excl current)
- f.card_count_10m: count earlier CARD_TXN of same card_id in 10m (excl current)
- f.card_txn_15m: count earlier CARD_TXN of same card_id in 15m (excl current)
- f.card_30m: count earlier CARD_TXN of same card_id in 30m (excl current)
- f.card_max_30m: max event.amount among earlier CARD_TXN of same card_id in 30m (excl current)
- f.card_max_120m: max event.amount among CARD_TXN of same card_id in 120m (includes current)
- f.small_card_10m: count earlier CARD_TXN of same card_id with amount <= 100 in 10m (excl current)
- f.cashouts_10m: count earlier MFS_CASHOUT of same account_id in 10m (excl current)
- f.cash_count_60m: count earlier MFS_CASHOUT of same customer.id in 60m (excl current)
- f.cash_max_45m: max event.amount among earlier MFS_CASHOUT of same account_id in 45m (excl current)
- f.cp_senders_30m: distinct event.account_id among TRANSFER of same counterparty.account_id in 30m (includes current)
- f.senders_15m: distinct event.account_id among TRANSFER of same counterparty.account_id in 15m (includes current)
- f.payers_60m: distinct event.account_id among earlier TRANSFER of same counterparty.account_id in 60m (excl current)
- f.senders_to_cp_60m: distinct event.account_id among TRANSFER of same counterparty.account_id in 60m (includes current)
- f.cust_amt_60m: sum event.amount over earlier TRANSFER or LOGIN of same customer.id in 60m (excl current)
- f.dev_big_60m: count earlier TRANSFER or MFS_CASHOUT of same device_id with amount >= 10000 in 60m (excl current)
- f.dev_fail_30m: count earlier failed LOGIN of same device_id in 30m (excl current)
- f.dev_people_60m: distinct event.customer.id among earlier LOGIN or TRANSFER of same device_id in 60m (excl current)
- f.devices_60m: distinct event.device_id among earlier LOGIN of same customer.id in 60m (excl current)
- f.failed_25m: count earlier failed LOGIN of same customer.id in 25m (excl current)
- f.failed_logins_20m, f.failed_logins_30m, f.failed_logins_45m, f.failed_logins_60m: count earlier failed LOGIN of same customer.id in 20/30/45/60m (excl current; NO other windows!)
- f.last_memo: event.memo of latest earlier TRANSFER of same account_id
- f.last_out_memo: event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id
- f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id
- f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id
- f.mins_since_device_change: whole minutes since latest earlier DEVICE_CHANGE of same customer.id
- f.mins_since_fail: whole minutes since latest earlier failed LOGIN of same customer.id
- f.mins_since_login: whole minutes since latest earlier successful LOGIN of same customer.id
- f.mins_since_out: whole minutes since latest earlier outgoing payment (TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY) of same account_id
- f.mins_since_reset: whole minutes since latest earlier PASSWORD_RESET of same customer.id
- f.mins_since_sim_swap: whole minutes since latest earlier SIM_SWAP of same customer.id
- f.out_count_10m, f.out_count_15m, f.out_count_20m, f.out_count_25m, f.out_count_30m: count earlier outgoing payments (TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY) of same account_id in 10/15/20/25/30m (excl current)
- f.out_cnt_60m: count earlier outgoing payments of same account_id in 60m (excl current)
- f.out_new_sum_90m: sum event.amount over earlier TRANSFER of same account_id with counterparty.first_seen missing/null in 90m (excl current)
- f.out_sum_15m, f.out_sum_30m, f.out_sum_60m, f.out_sum_90m: sum event.amount over earlier outgoing payments of same account_id in 15/30/60/90m (excl current)
- f.out_sum_30m_inc: sum event.amount over outgoing payments of same account_id in 30m (includes current)
- f.tr_max_60m: max event.amount among earlier TRANSFER of same account_id in 60m (excl current; missing if none)

## Examples
Rule text:
"If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
Output:
{"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true}

Rule text:
"If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
Output:
{"when":{"all":[{"fact":"f.failed_logins_45m","op":"gte","value":2},{"fact":"f.mins_since_sim_swap","op":"lte","value":60}]},"then":{"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":false},"stop":false}
"""


# ---------------------------------------------------------------------------
# Provider-agnostic LLM wrapper
# ---------------------------------------------------------------------------

def call_llm(
    prompt: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    json_schema: Optional[dict[str, Any]] = None,
    timeout: float = 4.5,
) -> str:
    """Call the configured LLM provider with temperature=0 and return the raw text response.

    Reads LLM_PROVIDER, LLM_MODEL, LLM_API_KEY (and optional LLM_BASE_URL) from environment.
    Raises RuntimeError if credentials are missing or the HTTP call fails.
    """
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    model = (os.environ.get("LLM_MODEL") or os.environ.get("GEMINI_MODEL") or "").strip()
    api_key = (os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    base_url = os.environ.get("LLM_BASE_URL", "").strip()

    if not api_key:
        raise RuntimeError("LLM_API_KEY / GEMINI_API_KEY is not set")
    if not provider:
        provider = "gemini" if os.environ.get("GEMINI_API_KEY") else "openai"

    if provider in ("gemini", "google"):
        from google import genai

        model_name = model or DEFAULT_GEMINI_MODEL
        client = genai.Client(api_key=api_key)
        base_format: dict[str, Any] = {
            "type": "text",
            "mime_type": "application/json",
        }
        t_start = time.monotonic()
        if json_schema is not None:
            schema_format = {**base_format, "schema": json_schema}
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=prompt,
                    system_instruction=system_prompt,
                    generation_config={"temperature": 0},
                    response_format=schema_format,
                    store=False,
                    timeout=timeout,
                )
            except Exception:
                # Fallback to plain JSON mode if the API rejects recursive $defs/$ref schema
                rem = timeout - (time.monotonic() - t_start)
                if rem < 0.5:
                    raise
                interaction = client.interactions.create(
                    model=model_name,
                    input=prompt,
                    system_instruction=system_prompt,
                    generation_config={"temperature": 0},
                    response_format=base_format,
                    store=False,
                    timeout=rem,
                )
        else:
            interaction = client.interactions.create(
                model=model_name,
                input=prompt,
                system_instruction=system_prompt,
                generation_config={"temperature": 0},
                response_format=base_format,
                store=False,
                timeout=timeout,
            )
        if not interaction.output_text:
            raise RuntimeError("Gemini returned empty output_text")
        return str(interaction.output_text)

    if provider == "anthropic":
        model_name = model or "claude-3-5-haiku-latest"
        url = base_url or "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": model_name,
            "max_tokens": 1024,
            "temperature": 0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return str(data["content"][0]["text"])

    # Default: OpenAI / Groq / OpenRouter / OpenAI-compatible
    default_urls = {
        "openai": "https://api.openai.com/v1/chat/completions",
        "groq": "https://api.groq.com/openai/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    }
    if base_url:
        url = (
            base_url
            if base_url.endswith("/chat/completions")
            else f"{base_url.rstrip('/')}/chat/completions"
        )
    else:
        url = default_urls.get(provider, default_urls["openai"])

    default_models = {
        "openai": "gpt-4o-mini",
        "groq": "llama-3.3-70b-versatile",
        "openrouter": "openai/gpt-4o-mini",
    }
    model_name = model or default_models.get(provider, "gpt-4o-mini")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model_name,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    if json_schema is not None and provider == "openai":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "night_watch_rule",
                "strict": False,
                "schema": json_schema,
            },
        }
    else:
        body["response_format"] = {"type": "json_object"}

    resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    if resp.status_code == 400 and body.get("response_format", {}).get("type") == "json_schema":
        # Graceful retry with json_object if provider rejects json_schema
        body["response_format"] = {"type": "json_object"}
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return str(data["choices"][0]["message"]["content"])


# ---------------------------------------------------------------------------
# Strict AST Validator
# ---------------------------------------------------------------------------

_FACT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
_ALLOWED_UNKNOWN_PREFIXES = ("unknown.", "f.", "event.", "account.", "txn.", "counterparty.")


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in LLM output")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Compiled rule payload must be a JSON object")
    return parsed


def validate_condition(node: Any, depth: int = 0) -> dict[str, Any]:
    """Validate and normalize a condition AST node. Raises ValueError on invalid structure."""
    if depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Condition nesting exceeds maximum depth {MAX_NESTING_DEPTH}")
    if not isinstance(node, Mapping):
        raise ValueError("Condition node must be a dict")

    keys = set(node.keys())

    if "fact" in keys:
        if keys & {"all", "any", "not"}:
            raise ValueError("Leaf node cannot mix with combinators")
        fact = node.get("fact")
        op = node.get("op")
        if not isinstance(fact, str) or not fact:
            raise ValueError("Leaf 'fact' must be a non-empty string")
        if fact not in _get_known_keywords():
            # Allow undefined facts/windows ONLY when properly namespaced
            # (they resolve to None in FactResolver per Rule Language §1.6 item 5).
            if not (
                _FACT_NAME_RE.match(fact)
                and any(fact.startswith(p) for p in _ALLOWED_UNKNOWN_PREFIXES)
            ):
                raise ValueError(f"Invalid or malformed fact keyword: {fact!r}")
        if not isinstance(op, str) or op not in ALLOWED_OPERATORS:
            raise ValueError(f"Operator not allowed: {op!r}")

        val = node.get("value")
        if op == "is_missing":
            return {"fact": fact, "op": "is_missing", "value": None}

        if op in ("gt", "gte", "lt", "lte"):
            if not is_strict_int(val):
                raise ValueError(f"Operator {op!r} requires integer value, got {val!r}")
            return {"fact": fact, "op": op, "value": val}

        if op in ("in", "not_in"):
            if not isinstance(val, list):
                raise ValueError(f"Operator {op!r} requires list value, got {type(val).__name__}")
            for elem in val:
                if json_scalar_type(elem) is None:
                    raise ValueError(f"Invalid element in {op!r} list: {elem!r}")
            return {"fact": fact, "op": op, "value": list(val)}

        if op == "contains_any":
            if not isinstance(val, list) or not all(isinstance(e, str) for e in val):
                raise ValueError(f"Operator 'contains_any' requires list of strings, got {val!r}")
            return {"fact": fact, "op": op, "value": list(val)}

        if op in ("eq", "neq"):
            if val is not None and json_scalar_type(val) is None:
                raise ValueError(f"Operator {op!r} requires scalar/null value, got {val!r}")
            return {"fact": fact, "op": op, "value": val}

        raise ValueError(f"Unhandled operator {op!r}")

    if keys == {"all"}:
        children = node["all"]
        if not isinstance(children, list):
            raise ValueError("'all' must be a list")
        return {"all": [validate_condition(c, depth + 1) for c in children]}

    if keys == {"any"}:
        children = node["any"]
        if not isinstance(children, list):
            raise ValueError("'any' must be a list")
        return {"any": [validate_condition(c, depth + 1) for c in children]}

    if keys == {"not"}:
        return {"not": validate_condition(node["not"], depth + 1)}

    raise ValueError(f"Unknown condition node keys: {sorted(keys)}")


def validate_compiled_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate LLM/fallback output dict with 'when', 'then', 'stop'."""
    if not isinstance(payload, Mapping):
        raise ValueError("Payload must be a mapping")
    if "when" not in payload or "then" not in payload or "stop" not in payload:
        raise ValueError("Payload must contain 'when', 'then', and 'stop'")

    when = validate_condition(payload["when"], depth=0)

    then = payload["then"]
    if not isinstance(then, Mapping):
        raise ValueError("'then' must be an object")
    decision = then.get("decision")
    reason = then.get("reason")
    freeze = then.get("freeze", False)
    if decision not in DECISIONS:
        raise ValueError(f"Invalid decision: {decision!r}")
    if reason not in RULE_REASONS:
        raise ValueError(f"Invalid reason: {reason!r}")
    if not isinstance(freeze, bool):
        raise ValueError(f"'freeze' must be boolean, got {freeze!r}")
    if decision != "DECLINE":
        freeze = False

    stop = payload["stop"]
    if not isinstance(stop, bool):
        raise ValueError(f"'stop' must be boolean, got {stop!r}")

    return {
        "when": when,
        "then": {"decision": decision, "reason": reason, "freeze": freeze},
        "stop": stop,
    }


# ---------------------------------------------------------------------------
# Deterministic Fallback Parser (Rule Language §1.7 conventions)
# ---------------------------------------------------------------------------

_REASON_PATTERNS: list[tuple[str, str]] = [
    (r"\baccount takeover\b", "ACCOUNT_TAKEOVER"),
    (r"\bmule activity\b", "MULE_ACTIVITY"),
    (r"\bsocial engineering scam\b", "SOCIAL_ENGINEERING_SCAM"),
    (r"\bcard testing\b", "CARD_TESTING"),
    (r"\bdormant reactivation\b", "DORMANT_REACTIVATION"),
    (r"\bno fraud reason\b", "NONE"),
]

_SEGMENT_MAP: dict[str, str] = {
    "student": "STUDENT",
    "salaried": "SALARIED",
    "business": "BUSINESS",
    "elderly": "ELDERLY",
    "expat family": "EXPAT_FAMILY",
    "expat_family": "EXPAT_FAMILY",
    "general": "GENERAL",
}

_RAIL_MAP: dict[str, str] = {
    "npsb": "NPSB",
    "beftn": "BEFTN",
    "rtgs": "RTGS",
    "internal": "INTERNAL",
}


def _strip_quoted_literals(text: str) -> str:
    """Replace double-quoted string literals with empty quotes so regexes ignore literal values."""
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', text)


def _parse_outcome_and_stop(text: str) -> tuple[dict[str, Any], bool]:
    low = _strip_quoted_literals(text).lower()
    # Stop flag (always said per §1.7, supports straight and curly apostrophes)
    has_stop_true = bool(re.search(r"\b(?:don['’]t|do not)\s+check\s+any\s+further\s+rules\b", low))
    has_stop_false = bool(re.search(r"\bkeep\s+checking\s+the\s+rest\b", low))
    if has_stop_true and not has_stop_false:
        stop = True
    elif has_stop_false and not has_stop_true:
        stop = False
    else:
        raise ValueError("Could not unambiguously determine stop flag in rule text")

    # Decision (prefer exact §1.7 "<decision> it" phrases; require unambiguous single match)
    exact_decisions = [
        dec
        for pat, dec in (
            (r"\bdecline\s+it\b", "DECLINE"),
            (r"\bhold\s+it\b", "HOLD"),
            (r"\bapprove\s+it\b", "APPROVE"),
        )
        if re.search(pat, low)
    ]
    if len(exact_decisions) == 1:
        decision = exact_decisions[0]
    elif len(exact_decisions) > 1:
        raise ValueError("Ambiguous decision in rule text")
    else:
        bare_decisions = [
            dec
            for pat, dec in (
                (r"\bdecline\b", "DECLINE"),
                (r"\bhold\b", "HOLD"),
                (r"\bapprove\b", "APPROVE"),
            )
            if re.search(pat, low)
        ]
        if len(bare_decisions) == 1:
            decision = bare_decisions[0]
        else:
            raise ValueError("Could not unambiguously determine decision in rule text")

    # Reason (require unambiguous single match)
    matched_reasons = [code for pat, code in _REASON_PATTERNS if re.search(pat, low)]
    if len(matched_reasons) != 1:
        raise ValueError("Could not unambiguously determine fraud reason in rule text")
    reason = matched_reasons[0]

    freeze = decision == "DECLINE" and bool(re.search(r"\bfreeze\s+the\s+account\b", low))
    return {"decision": decision, "reason": reason, "freeze": freeze}, stop


def _extract_condition_text(text: str) -> str:
    """Strip the outcome and stop clauses, leaving the spoken condition text."""
    # Remove trailing stop sentences like "Once that matches, don't check any further rules."
    cleaned = re.sub(
        r"\.\s*(?:once\s+that\s+matches,\s*)?(?:don't|do\s+not)\s+check\s+any\s+further\s+rules\.?\s*$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\.\s*(?:once\s+that\s+matches,\s*)?keep\s+checking\s+the\s+rest\.?\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Pattern A: "If <cond>, then <outcome>..." or "If <cond>, <decline/hold/approve> it ..."
    m = re.match(
        r"^\s*if\s+(?P<cond>.+?)(?:,\s*then\b|,\s*(?:decline|hold|approve)\s+it\b)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return m.group("cond").strip()

    # Pattern B: "<Outcome> when <cond>" (e.g. R-ATO-02 in R-2: "Decline it ... when three things come together: ...")
    m = re.search(
        r"\bwhen\s+(?:(?:two|three|four|five|\d+)\s+things\s+come\s+together\s*:\s*)?(?P<cond>.+?)\.?\s*$",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return m.group("cond").strip()

    raise ValueError("Could not isolate condition clause in rule text")


def _parse_int_comparison(clause: str) -> Optional[tuple[str, int]]:
    """Extract (op, int_value) from a clause following §1.7 boundary conventions."""
    low = clause.lower()
    patterns: list[tuple[str, str]] = [
        (r"(-?\d+)\s*(?:taka|minutes|mins|times|days|%)?\s*(?:ago\s+)?or\s+more", "gte"),
        (r"at\s+least\s+(-?\d+)", "gte"),
        (r"(-?\d+)\s*(?:taka|minutes|mins|times|days|%)?\s*(?:ago\s+)?or\s+less", "lte"),
        (r"no\s+more\s+than\s+(-?\d+)", "lte"),
        (r"at\s+most\s+(-?\d+)", "lte"),
        (r"more\s+than\s+(-?\d+)", "gt"),
        (r"less\s+than\s+(-?\d+)", "lt"),
        (r"(?:is\s+not\s+equal\s+to|is\s+something\s+other\s+than)\s+(?:the\s+number\s+)?(-?\d+)", "neq"),
        (r"(?:is\s+equal\s+to|equals|is)\s+(?:the\s+number\s+)?(-?\d+)", "eq"),
    ]
    for pat, op in patterns:
        m = re.search(pat, low)
        if m:
            return op, int(m.group(1))
    return None


def _parse_quoted_strings(clause: str) -> list[str]:
    return re.findall(r'"([^"]*)"', clause)


def _parse_atomic_clause(clause: str) -> dict[str, Any]:
    """Parse a single spoken condition leaf into a Rule Language AST leaf."""
    c = clause.strip().rstrip(".,;")
    low = c.lower()

    # Empty condition groups (§1.7)
    if "empty list of conditions" in low:
        if "all of" in low or "always true" in low:
            return {"all": []}
        return {"any": []}

    # Leading negation
    m_not = re.match(r"^it\s+is\s+not\s+the\s+case\s+that\s+(.+)$", c, flags=re.IGNORECASE)
    if m_not:
        return {"not": _parse_condition_expr(m_not.group(1))}

    # Counterparty is new ("payee they have never paid before" / "payee this customer has never paid before")
    if re.search(r"payee\s+(?:they|this\s+customer|the\s+customer)\s+(?:have|has)\s+never\s+paid\s+before", low):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}
    if re.search(r"confirmed\s+(?:as\s+a\s+)?fraud", low):
        val = False if "not confirmed" in low else True
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": val}

    # SIM swap mins_since
    if "sim" in low and "swap" in low:
        if "is missing or null" in low:
            return {"fact": "f.mins_since_sim_swap", "op": "is_missing", "value": None}
        cmp = _parse_int_comparison(c)
        if cmp:
            return {"fact": "f.mins_since_sim_swap", "op": cmp[0], "value": cmp[1]}

    # Device change mins_since
    if "device" in low and ("changed" in low or "device change" in low) and "minute" in low:
        cmp = _parse_int_comparison(c)
        if cmp:
            return {"fact": "f.mins_since_device_change", "op": cmp[0], "value": cmp[1]}

    # Password reset mins_since
    if "password" in low and "reset" in low and "minute" in low:
        cmp = _parse_int_comparison(c)
        if cmp:
            return {"fact": "f.mins_since_reset", "op": cmp[0], "value": cmp[1]}

    # Failed logins in N minutes
    if "failed" in low and ("log in" in low or "login" in low):
        m_win = re.search(r"in\s+the\s+(\d+)\s+minutes?\s+before", low)
        cmp = _parse_int_comparison(c)
        if m_win and cmp:
            win = int(m_win.group(1))
            if "same device" in low:
                fact = "f.dev_fail_30m" if win == 30 else f"unknown.dev_fail_{win}m"
            elif win == 25:
                fact = "f.failed_25m"
            elif win in (20, 30, 45, 60):
                fact = f"f.failed_logins_{win}m"
            else:
                fact = f"unknown.failed_logins_{win}m"
            return {"fact": fact, "op": cmp[0], "value": cmp[1]}

    # Outgoing payment count/sum in N minutes
    if "outgoing payment" in low:
        m_win = re.search(r"in\s+the\s+(\d+)\s+minutes?\s+before", low)
        cmp = _parse_int_comparison(c)
        if m_win and cmp:
            win = int(m_win.group(1))
            is_sum = "sum" in low or "total" in low
            if is_sum:
                inc = "including this" in low or "current event also counts" in low
                if inc and win == 30:
                    fact = "f.out_sum_30m_inc"
                elif not inc and win in (15, 30, 60, 90):
                    fact = f"f.out_sum_{win}m"
                else:
                    fact = f"unknown.out_sum_{win}m"
            else:
                if win in (10, 15, 20, 25, 30):
                    fact = f"f.out_count_{win}m"
                elif win == 60:
                    fact = "f.out_cnt_60m"
                else:
                    fact = f"unknown.out_count_{win}m"
            return {"fact": fact, "op": cmp[0], "value": cmp[1]}

    # Memo contains_any / is_missing
    if "memo" in low:
        fact = (
            "f.last_out_memo"
            if "latest" in low and "cash-out" in low
            else "f.last_memo"
            if "latest" in low
            else "event.memo"
        )
        if "is missing or null" in low:
            return {"fact": fact, "op": "is_missing", "value": None}
        if "contains any" in low:
            return {"fact": fact, "op": "contains_any", "value": _parse_quoted_strings(c)}

    # Largest earlier transfer amount in 60 minutes (f.tr_max_60m)
    if "largest" in low and "transfer" in low and "60 minutes" in low and "same account" in low:
        cmp = _parse_int_comparison(c)
        if cmp:
            return {"fact": "f.tr_max_60m", "op": cmp[0], "value": cmp[1]}

    # Amount comparison
    if re.search(r"\bamount\b", low):
        if "monthly" in low or "percent" in low or "%" in low:
            cmp = _parse_int_comparison(c)
            if cmp:
                return {"fact": "txn.amount_pct_of_monthly_avg", "op": cmp[0], "value": cmp[1]}
        cmp = _parse_int_comparison(c)
        if cmp:
            return {"fact": "event.amount", "op": cmp[0], "value": cmp[1]}

    # Account balance
    if "balance" in low:
        cmp = _parse_int_comparison(c)
        if cmp:
            return {"fact": "account.balance", "op": cmp[0], "value": cmp[1]}

    # Dhaka hour
    if "hour" in low and "dhaka" in low:
        cmp = _parse_int_comparison(c)
        if cmp:
            return {"fact": "txn.hour", "op": cmp[0], "value": cmp[1]}

    # Rail
    if "rail" in low or any(f"by {r}" in low for r in _RAIL_MAP):
        for word, enum_val in _RAIL_MAP.items():
            if re.search(rf"\b{word}\b", low):
                op = "neq" if ("not equal" in low or "something other" in low) else "eq"
                return {"fact": "event.rail", "op": op, "value": enum_val}

    # Customer segment
    if "segment" in low or "elderly" in low or "student" in low:
        for word, enum_val in _SEGMENT_MAP.items():
            if re.search(rf"\b{word}\b", low):
                return {"fact": "event.customer.segment", "op": "eq", "value": enum_val}

    # Merchant country in / not_in / eq / neq
    if "merchant" in low and "country" in low:
        vals = _parse_quoted_strings(c)
        if "is none of" in low:
            return {"fact": "event.merchant.country", "op": "not_in", "value": vals}
        if "is one of" in low:
            return {"fact": "event.merchant.country", "op": "in", "value": vals}
        if vals:
            op = "neq" if ("not equal" in low or "something other" in low) else "eq"
            return {"fact": "event.merchant.country", "op": op, "value": vals[0]}

    # Unknown concept fallback if a clear comparison is present (e.g. "risk score is 80 or more")
    m_unknown = re.match(
        r"^(?:the\s+)?(?:customer'?s?\s+)?([a-z][a-z0-9 _-]{1,40}?)\s+(?:is|equals|has)\b",
        low,
    )
    if m_unknown:
        slug = re.sub(r"[^a-z0-9]+", "_", m_unknown.group(1)).strip("_")
        if "is missing or null" in low and slug:
            return {"fact": f"unknown.{slug}", "op": "is_missing", "value": None}
        cmp = _parse_int_comparison(c)
        if cmp and slug:
            return {"fact": f"unknown.{slug}", "op": cmp[0], "value": cmp[1]}

    raise ValueError(f"Fallback parser could not parse clause: {clause!r}")


def _split_top_level(expr: str, sep_pattern: str) -> list[str]:
    """Split expr on sep_pattern while avoiding splits inside double quotes or parentheses."""
    parts: list[str] = []
    in_quotes = False
    paren_depth = 0
    last = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch == '"':
            in_quotes = not in_quotes
            i += 1
            continue
        if not in_quotes:
            if ch == "(":
                paren_depth += 1
                i += 1
                continue
            if ch == ")":
                paren_depth = max(0, paren_depth - 1)
                i += 1
                continue
            if paren_depth == 0:
                m = re.match(sep_pattern, expr[i:], flags=re.IGNORECASE)
                if m:
                    parts.append(expr[last:i].strip())
                    i += m.end()
                    last = i
                    continue
        i += 1
    tail = expr[last:].strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def _parse_condition_expr(expr: str) -> dict[str, Any]:
    s = expr.strip().rstrip(".")
    # Leading "it is not the case that ..."
    m_not = re.match(r"^it\s+is\s+not\s+the\s+case\s+that\s+(.+)$", s, flags=re.IGNORECASE)
    if m_not:
        return {"not": _parse_condition_expr(m_not.group(1))}

    # Leading "either A or B" (only when it spans the whole expression without an outer comma-and)
    if re.match(r"^either\b", s, flags=re.IGNORECASE):
        inner = re.sub(r"^either\s+", "", s, flags=re.IGNORECASE)
        or_parts = _split_top_level(inner, r"(?:,\s*|\s+)or\s+(?!more\b|less\b|null\b)")
        if len(or_parts) >= 2:
            return {"any": [_parse_condition_expr(p) for p in or_parts]}

    # Split top-level conjunctions:
    # ", and on top of both of those ..." / ", and ..." / ", <clause>, and ..."
    and_parts = _split_top_level(
        s,
        r",\s*and\s+(?:on\s+top\s+of\s+(?:both\s+of\s+)?those\s+)?",
    )
    if len(and_parts) >= 2:
        expanded: list[str] = []
        for idx, part in enumerate(and_parts):
            # In "A, B, and C", split the first part on ", " if it looks like two clauses
            # (e.g. R-ATO-02 in R-2: "SIM swap <= 60, it's a transfer..., and either ...")
            if idx == 0 and "," in part and not re.search(r"contains\s+any|one\s+of|none\s+of", part, re.I):
                sub = _split_top_level(part, r",\s+(?=(?:it'?s|the\s+|this\s+|their\s+|either\s+|both\s+|it\s+is\s+not))")
                expanded.extend(sub)
            else:
                expanded.append(part)
        return {"all": [_parse_condition_expr(p) for p in expanded]}

    # Also handle "both A and B"
    if re.match(r"^both\b", s, flags=re.IGNORECASE):
        inner = re.sub(r"^both\s+", "", s, flags=re.IGNORECASE)
        both_parts = _split_top_level(inner, r"\s+and\s+")
        if len(both_parts) >= 2:
            return {"all": [_parse_condition_expr(p) for p in both_parts]}

    return _parse_atomic_clause(s)


def fallback_parse_rule(text: str) -> dict[str, Any]:
    """Deterministic fallback parser for common Rule Language §1.7 phrasings."""
    then_dict, stop = _parse_outcome_and_stop(text)
    cond_text = _extract_condition_text(text)
    when = _parse_condition_expr(cond_text)
    return validate_compiled_payload({"when": when, "then": then_dict, "stop": stop})


# ---------------------------------------------------------------------------
# Rule & Ruleset Compiler
# ---------------------------------------------------------------------------

def _apply_regex_outcome_overrides(text: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Cross-check LLM outcome/stop against deterministic §1.7 regexes and prefer regex."""
    try:
        then_regex, stop_regex = _parse_outcome_and_stop(text)
    except ValueError:
        return payload
    merged = dict(payload)
    merged["then"] = then_regex
    merged["stop"] = stop_regex
    return merged


def _invoke_llm(prompt: str, *, timeout: float) -> str:
    """Invoke call_llm with timeout when supported (preserving 1-arg test stubs)."""
    try:
        return call_llm(prompt, timeout=timeout)
    except TypeError as exc:
        if "timeout" in str(exc):
            return call_llm(prompt)
        raise


def _compile_single_rule_text(
    text: str,
    *,
    deadline: Optional[float] = None,
) -> dict[str, Any]:
    """Compile a single rule text via cache -> LLM (with budget-aware retry) -> deterministic fallback."""
    key = _text_hash(text)
    with _CACHE_LOCK:
        cached = _RULE_CACHE.get(key)
        if cached is not None:
            return cached

    if deadline is None:
        deadline = time.monotonic() + DEFAULT_BUDGET_SECONDS

    llm_error: Optional[Exception] = None
    prompt = f"Compile this Night Watch rule into JSON:\n\n{text}"
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if attempt > 0 and remaining < MIN_RETRY_REMAINING_SECONDS:
            break
        if remaining <= 0.1:
            llm_error = TimeoutError("Compile deadline exhausted before LLM call")
            break
        attempt_timeout = min(4.5, max(0.2, remaining))
        try:
            call_prompt = (
                prompt
                if attempt == 0
                else f"{prompt}\n\nPrevious attempt failed validation: {llm_error}\nFix and return valid JSON."
            )
            raw = _invoke_llm(call_prompt, timeout=attempt_timeout)
            payload = _extract_json_object(raw)
            payload = _apply_regex_outcome_overrides(text, payload)
            validated = validate_compiled_payload(payload)
            with _CACHE_LOCK:
                _RULE_CACHE[key] = validated
            return validated
        except Exception as exc:  # noqa: BLE001 - retry once if budget permits, then fall back
            llm_error = exc
            if isinstance(exc, RuntimeError) and "is not set" in str(exc):
                break

    try:
        validated = fallback_parse_rule(text)
        with _CACHE_LOCK:
            _RULE_CACHE[key] = validated
        return validated
    except Exception as fb_exc:
        raise CompilationError(
            f"Failed to compile rule text (llm_error={llm_error!r}, fallback_error={fb_exc!r})"
        ) from fb_exc


def compile_ruleset(
    ruleset: Mapping[str, Any],
    *,
    budget_seconds: float = DEFAULT_BUDGET_SECONDS,
) -> CompiledRuleset:
    """Compile a raw JSON ruleset (with English rule texts) into a CompiledRuleset.

    - Skips disabled rules completely.
    - Compiles uncached enabled rules in parallel (1 LLM call per rule, temperature 0),
      respecting a total time budget (~5s).
    - Falls back to deterministic parsing per rule if the LLM fails or times out.
    - Raises CompilationError only if the ruleset cannot be compiled.
    - Sorts enabled rules by (priority, id) and fills fact_names (non-'event.' keywords).
    """
    if not isinstance(ruleset, Mapping):
        raise CompilationError("Ruleset must be a mapping")

    try:
        version = str(ruleset.get("version", ""))
        default_raw = ruleset["default"]
        default_outcome = RuleOutcome.from_dict(default_raw)
        if default_outcome.decision not in DECISIONS or default_outcome.reason not in RULE_REASONS:
            raise ValueError("Invalid ruleset default decision/reason")
        raw_rules = ruleset.get("rules", [])
        if not isinstance(raw_rules, list):
            raise ValueError("'rules' must be a list")
    except Exception as exc:
        raise CompilationError(f"Malformed ruleset envelope: {exc}") from exc

    enabled_raw = [r for r in raw_rules if isinstance(r, Mapping) and r.get("enabled", True) is True]
    if not enabled_raw:
        return CompiledRuleset(version=version, default=default_outcome, rules=[], fact_names=[])

    deadline = time.monotonic() + budget_seconds
    compiled_by_idx: dict[int, CompiledRule] = {}
    uncached: list[tuple[int, Mapping[str, Any]]] = []

    # Serve cache hits immediately without spawning threads.
    for idx, r in enumerate(enabled_raw):
        text = r.get("text")
        if not isinstance(text, str) or not text.strip():
            raise CompilationError(f"Rule {r.get('id')!r} has missing or empty text")
        key = _text_hash(text)
        with _CACHE_LOCK:
            cached = _RULE_CACHE.get(key)
        if cached is not None:
            compiled_by_idx[idx] = CompiledRule(
                id=str(r["id"]),
                priority=int(r["priority"]),
                enabled=True,
                when=cached["when"],
                then=RuleOutcome.from_dict(cached["then"]),
                stop=bool(cached["stop"]),
            )
        else:
            uncached.append((idx, r))

    if uncached:
        max_workers = min(16, len(uncached))
        pool = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = {
                pool.submit(_compile_single_rule_text, str(r["text"]), deadline=deadline): (idx, r)
                for idx, r in uncached
            }

            for fut, (idx, r) in futures.items():
                remaining = max(0.05, deadline - time.monotonic())
                try:
                    payload = fut.result(timeout=remaining)
                except FuturesTimeoutError as exc:
                    # Last-chance deterministic fallback if thread timed out
                    try:
                        payload = fallback_parse_rule(str(r["text"]))
                        with _CACHE_LOCK:
                            _RULE_CACHE[_text_hash(str(r["text"]))] = payload
                    except Exception as fb_exc:
                        raise CompilationError(
                            f"Rule {r.get('id')!r} timed out and fallback failed: {fb_exc}"
                        ) from exc
                except CompilationError:
                    raise
                except Exception as exc:
                    raise CompilationError(
                        f"Rule {r.get('id')!r} compilation failed: {exc}"
                    ) from exc

                compiled_by_idx[idx] = CompiledRule(
                    id=str(r["id"]),
                    priority=int(r["priority"]),
                    enabled=True,
                    when=payload["when"],
                    then=RuleOutcome.from_dict(payload["then"]),
                    stop=bool(payload["stop"]),
                )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    compiled_rules = sorted(
        compiled_by_idx.values(),
        key=lambda rule: (rule.priority, rule.id),
    )
    fact_names = collect_ruleset_fact_names(compiled_rules)

    return CompiledRuleset(
        version=version,
        default=default_outcome,
        rules=compiled_rules,
        fact_names=fact_names,
    )
