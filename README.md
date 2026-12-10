# Night Watch — Byte City AI Hackathon (RUET CSE Fest 2K27)

Real-time fraud rule engine and banking ledger API for **Mission 01 — Night Watch** (Online Preliminary Round).

Link: https://ruet-cse-fest-2k27-byte-city.onrender.com/

## Overview

Night Watch exposes `GET /health` and `POST /decide` to process concurrent, out-of-order, and duplicate banking event streams per isolated `session_id`:
- **Natural-English Rule Compiler (`app/rule_engine/compiler.py`):** Compiles spoken-English rulesets (`SESSION_START` and `RULES_UPDATE`) into validated ASTs in parallel with SHA-256 text caching, validation retry, and deterministic fallback parsing.
- **Strict Rule Evaluator & Operators (`app/rule_engine/evaluator.py`, `operators.py`):** Evaluates Rule Language §1.3–§1.4 conditions with strict JSON typing, Unicode NFC + case-insensitive `contains_any`, priority/code-point ordering, and `stop` semantics.
- **Fact & Feature Engine (`app/event_processor/features.py`):** Computes all 36 `event.*` fields, 8 built-in facts (Dhaka `UTC+06:00` calendar/hour math), and all 49 `f.*` windowed/unbounded features via a declarative specification table.
- **Event Ordering, Deduplication & History (`app/event_processor/ordering.py`, `history.py`):** Handles out-of-order buffering, `config.gap_timeout_ms` gap expiration, idempotent duplicate replay, `409 PAYLOAD_MISMATCH`, and `409 STALE_SEQ`.
- **Banking Ledger, Holds, Analyst Verdicts & Freeze (`app/banking/`):** Thread-safe per-session balances, `INTERNAL` transfers, Dhaka-hour `hold_capacity_per_hour` enforcement (`HOLD_CAPACITY_EXCEEDED`), `ANALYST_VERDICT` release/capture/fraud confirmation, and permanent account freezes (`ACCOUNT_FROZEN`).

## Project Structure

```text
├── app/
│   ├── main.py                # FastAPI entrypoint (uvicorn app.main:app)
│   ├── api.py                 # GET /health, POST /decide, validation & pipeline orchestration
│   ├── rule_engine/
│   │   ├── compiler.py        # Spoken-English -> Rule AST compiler (LLM + cache + fallback)
│   │   ├── evaluator.py       # Condition & ruleset evaluator
│   │   └── operators.py       # Strict-typed Rule Language §1.4 operators
│   ├── event_processor/
│   │   ├── history.py         # Event classification, processing & per-session history
│   │   ├── features.py        # FactResolver + all 49 f.* features & 8 built-in facts
│   │   └── ordering.py        # Out-of-order buffering, gap timeout, deduplication & STALE_SEQ
│   ├── banking/
│   │   ├── ledger.py          # Account balances, debits, credits & INTERNAL transfers
│   │   ├── holds.py           # HOLD reservations & Dhaka hourly analyst capacity
│   │   ├── analyst.py         # ANALYST_VERDICT handling & confirmed fraud payees
│   │   └── freeze.py          # Permanent account freeze tracking
│   └── models/
│       └── schemas.py         # Shared dataclasses, Pydantic schemas, enums & protocols
├── tests/
│   ├── fixtures/
│   │   └── Night_Watch_Night_0.json
│   ├── test_rules.py
│   ├── test_features.py
│   ├── test_ordering.py
│   └── test_ledger.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Setup & Run Instructions

### Local Setup

```bash
python -m pip install -r requirements.txt
```

Set environment variables (locally via `.env` or shell, and on your deployment host — never commit keys):

- **Gemini (default when `GEMINI_API_KEY` is set):**
  - `GEMINI_API_KEY` — Google AI Studio / Gemini API key
  - `GEMINI_MODEL` — optional model override (defaults to `gemini-3.5-flash-lite`)
- **Other providers (OpenAI / Groq / OpenRouter / Anthropic / OpenAI-compatible):**
  - `LLM_PROVIDER` — `openai`, `groq`, `openrouter`, `anthropic`, or `gemini`
  - `LLM_MODEL` — model name for the selected provider
  - `LLM_API_KEY` — provider API key
  - `LLM_BASE_URL` — optional custom OpenAI-compatible base URL

### Run Locally

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> **Note:** Run with a **single worker** (`--workers 1`, the default) so in-memory per-session state, balances, and ordering buffers stay consistent across concurrent requests.

### Run with Docker

```bash
docker build -t night-watch .
docker run -p 8000:8000 -e GEMINI_API_KEY="YOUR_KEY" night-watch
```

### Run Tests

```bash
python -m pytest -v
```

## Tech Stack & Open-Source Credits

Per Official Rulebook §3.1 and §4.1, all open-source libraries, frameworks, SDKs, APIs, and models used are credited below:

- **Language & Runtime:** Python 3.11
- **Web Framework & ASGI Server:** [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Starlette](https://www.starlette.io/), [AnyIO](https://anyio.readthedocs.io/)
- **Validation & Data Modeling:** [Pydantic](https://docs.pydantic.dev/)
- **HTTP & LLM SDKs:** [Requests](https://requests.readthedocs.io/), [Google GenAI Python SDK (`google-genai`)](https://github.com/googleapis/python-genai)
- **Testing:** [pytest](https://docs.pytest.org/), [pytest-asyncio](https://pytest-asyncio.readthedocs.io/), [HTTPX](https://www.python-httpx.org/)
- **Containerization / Hosting:** Docker (`python:3.11-slim`), Render
- **Runtime LLM Model & API:** Google Gemini API using model `gemini-3.5-flash-lite` via `google-genai` (with provider support in `compiler.py` for OpenAI `gpt-4o-mini`, Groq `llama-3.3-70b-versatile`, OpenRouter `openai/gpt-4o-mini`, and Anthropic `claude-3-5-haiku-latest`)

## AI Tools & Models Disclosure

Per Official Rulebook §4.1, the exact AI models and coding assistants used during development are:

- **Code writing & debugging:**
  - **Gemini 4 Neon** (Google DeepMind, via Antigravity)
  - **Opus 5.5**
- **Prompt generation & engineering:**
  - **Claude 5.5 Sonnet**
  - **GPT 5.6**
- **Runtime rule-compilation model:**
  - **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite` via Google Gemini API)
