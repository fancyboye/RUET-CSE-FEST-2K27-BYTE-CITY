"""Thin wrapper around the Google Gen AI SDK for structured rule compilation."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from google import genai

from rules.keywords import DECISIONS, OPERATORS, REASON_CODES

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
                "reason": {"type": "string", "enum": list(REASON_CODES)},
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
                        "op": {"type": "string", "enum": list(OPERATORS)},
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
                        "all": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/condition"},
                        }
                    },
                    "required": ["all"],
                },
                {
                    "type": "object",
                    "properties": {
                        "any": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/condition"},
                        }
                    },
                    "required": ["any"],
                },
                {
                    "type": "object",
                    "properties": {
                        "not": {"$ref": "#/$defs/condition"},
                    },
                    "required": ["not"],
                },
            ]
        }
    },
}

_client_lock = threading.Lock()
_cached_client: genai.Client | None = None
_cached_api_key: str | None = None


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")
    global _cached_client, _cached_api_key
    with _client_lock:
        if _cached_client is None or _cached_api_key != api_key:
            _cached_client = genai.Client(api_key=api_key)
            _cached_api_key = api_key
        return _cached_client


def call_gemini_rule_parser(
    system_prompt: str,
    user_prompt: str,
    *,
    timeout_s: float = 5.0,
    model: str | None = None,
) -> dict[str, Any]:
    """Call Gemini Interactions API with structured JSON output and return parsed dict."""
    client = _get_client()
    chosen_model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

    interaction = client.interactions.create(
        model=chosen_model,
        input=user_prompt,
        system_instruction=system_prompt,
        generation_config={"temperature": 0},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": RULE_JSON_SCHEMA,
        },
        store=False,
        timeout=timeout_s,
    )

    text = interaction.output_text
    if not text:
        raise ValueError("Gemini returned empty output_text")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Gemini output is not a JSON object")
    return data
