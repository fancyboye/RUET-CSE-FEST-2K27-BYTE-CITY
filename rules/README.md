# Night Watch — `rules` Package (Member 1)

Integration contract for Members 2 and 3.

## Public API

```python
from rules import (
    compile_ruleset,
    CompilationError,
    evaluate_rules,
    get_read_facts,
    load_initial_rules,
    update_ruleset,
    get_active_ruleset,
    handle_compilation_failure,
    build_explanation,
)
```

## Lifecycle & Evaluation Flow

1. **On `SESSION_START`** (after validation):
   ```python
   ok, ruleset = load_initial_rules(session_id, event["config"]["rules"])
   if not ok:
       status, body = handle_compilation_failure(
           session_id, "SESSION_START", event["config"]["rules"], CompilationError("failed")
       )
       # Return HTTP 422 {"error": "COMPILATION_FAILED"} (still consumes seq and is cached for idempotency)
   ```

2. **On `RULES_UPDATE`** (after validation):
   ```python
   ok, ruleset = update_ruleset(session_id, event["rules"])
   if not ok:
       status, body = handle_compilation_failure(
           session_id, "RULES_UPDATE", event["rules"], CompilationError("failed")
       )
       # Previous active ruleset remains in force; return HTTP 422 {"error": "COMPILATION_FAILED"}
   ```

3. **On money-out events reaching Step 4 (Rule Engine)**:
   ```python
   ruleset = get_active_ruleset(session_id)

   # Member 2 computes ONLY the built-in/f.* facts listed in get_read_facts(ruleset):
   facts = calculate_facts(event, history, ledger, get_read_facts(ruleset))

   # Member 1 evaluates the ruleset:
   result = evaluate_rules(event, facts, ruleset)
   # -> {"decision": str, "reason_codes": [str, ...], "matched_rules": [str, ...], "freeze": bool, "matched": [...]}

   # Member 3 applies hold capacity (HOLD -> APPROVE + ["HOLD_CAPACITY_EXCEEDED"]),
   # freeze (actions=[{"type": "FREEZE", "account_id": ...}] if final DECLINE and result["freeze"]),
   # and balance updates.

   # Response fields:
   response_facts = {name: facts.get(name) for name in get_read_facts(ruleset)}  # None -> null
   explanation = build_explanation(result, response_facts)
   ```

## Environment Variables

- `GEMINI_API_KEY`: Required for LLM rule compilation (`SESSION_START` / `RULES_UPDATE`).
- `GEMINI_MODEL`: Optional override for the Gemini model (defaults to `gemini-3.5-flash-lite`).
