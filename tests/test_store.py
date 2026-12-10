"""Thread-safe per-session ruleset store tests."""

import threading
from unittest.mock import patch

from rules import clear_compiler_cache
from rules.compiler import CompilationError
from rules.evaluator import evaluate_rules
from rules.store import (
    clear_session,
    get_active_ruleset,
    handle_compilation_failure,
    load_initial_rules,
    update_ruleset,
)


def _sample_ruleset(version: str, default_decision: str = "APPROVE") -> dict:
    return {
        "version": version,
        "default": {"decision": default_decision, "reason": "NONE"},
        "rules": [
            {
                "id": "R-1",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 100 Taka or more, hold it for the analysts as card testing, and keep checking the rest.",
            }
        ],
    }


def _mock_compile_ruleset(rs: dict) -> dict:
    if rs.get("version") == "BROKEN":
        raise CompilationError("bad ruleset")
    return {
        "version": rs["version"],
        "default": rs["default"],
        "rules": [
            {
                "id": "R-1",
                "priority": 10,
                "enabled": True,
                "when": {"fact": "event.amount", "op": "gte", "value": 100},
                "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
                "stop": False,
            }
        ],
        "read_facts": [],
    }


def test_per_session_isolation():
    clear_compiler_cache()
    clear_session("S-1")
    clear_session("S-2")

    with patch("rules.store.compile_ruleset", side_effect=_mock_compile_ruleset):
        ok1, _ = load_initial_rules("S-1", _sample_ruleset("V1"))
        ok2, _ = load_initial_rules("S-2", _sample_ruleset("V2"))
        assert ok1 is True and ok2 is True
        assert get_active_ruleset("S-1")["version"] == "V1"
        assert get_active_ruleset("S-2")["version"] == "V2"


def test_failed_session_start_uses_default():
    clear_session("S-FAIL")
    rs = _sample_ruleset("BROKEN", default_decision="HOLD")
    with patch("rules.store.compile_ruleset", side_effect=_mock_compile_ruleset):
        ok, compiled = load_initial_rules("S-FAIL", rs)
        assert ok is False
        assert compiled is None

    status, body = handle_compilation_failure("S-FAIL", "SESSION_START", rs, CompilationError("bad"))
    assert status == 422
    assert body == {"error": "COMPILATION_FAILED"}

    active = get_active_ruleset("S-FAIL")
    assert active is not None
    assert active["rules"] == []
    res = evaluate_rules({"amount": 500}, {}, active)
    assert res["decision"] == "HOLD"
    assert res["reason_codes"] == ["NONE"]


def test_failed_rules_update_keeps_old_rules():
    clear_session("S-UPD")
    with patch("rules.store.compile_ruleset", side_effect=_mock_compile_ruleset):
        ok1, _ = load_initial_rules("S-UPD", _sample_ruleset("GOOD-1"))
        assert ok1 is True
        ok2, compiled2 = update_ruleset("S-UPD", _sample_ruleset("BROKEN"))
        assert ok2 is False
        assert compiled2 is None

    status, body = handle_compilation_failure(
        "S-UPD", "RULES_UPDATE", _sample_ruleset("BROKEN"), CompilationError("bad")
    )
    assert status == 422
    assert body == {"error": "COMPILATION_FAILED"}
    assert get_active_ruleset("S-UPD")["version"] == "GOOD-1"


def test_concurrent_updates_across_sessions():
    errors = []

    def worker(idx: int) -> None:
        sid = f"S-CONC-{idx}"
        clear_session(sid)
        try:
            with patch("rules.store.compile_ruleset", side_effect=_mock_compile_ruleset):
                ok, _ = load_initial_rules(sid, _sample_ruleset(f"V-{idx}-1"))
                assert ok is True
                ok, _ = update_ruleset(sid, _sample_ruleset(f"V-{idx}-2"))
                assert ok is True
                assert get_active_ruleset(sid)["version"] == f"V-{idx}-2"
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
