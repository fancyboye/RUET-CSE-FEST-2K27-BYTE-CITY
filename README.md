# Night Watch — Byte City AI Hackathon (RUET CSE Fest 2K27)

Real-time fraud rule engine API for Mission 01 (**Night Watch**).

Link: https://ruet-cse-fest-2k27-byte-city.onrender.com/

## Project Structure

```text
├── app/
│   ├── main.py                # FastAPI entrypoint (uvicorn app.main:app)
│   ├── api.py                 # GET /health, POST /decide
│   ├── rule_engine/
│   │   ├── compiler.py        # Spoken-English -> Rule AST compiler (LLM + cache + fallback)
│   │   ├── evaluator.py       # Condition & ruleset evaluator
│   │   └── operators.py       # Strict-typed Rule Language §1.4 operators
│   ├── event_processor/
│   │   ├── history.py         # Event classification, processing & per-session history
│   │   ├── features.py        # FactResolver + all 49 f.* features & 8 built-in facts
│   │   └── ordering.py        # Out-of-order buffering, gap timeout, deduplication & STALE_SEQ
│   ├── banking/
│   │   ├── ledger.py          # Account balances & transfers
│   │   ├── holds.py           # HOLD reservations & hourly analyst capacity
│   │   ├── analyst.py         # ANALYST_VERDICT handling & confirmed fraud payees
│   │   └── freeze.py          # Account freeze tracking
│   └── models/
│       └── schemas.py         # Shared dataclasses, constants & protocols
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

## Setup & Local Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Environment Variables (Rule Compiler)

Set these locally in `.env` (gitignored) and on your deployment host:

- `LLM_PROVIDER` — e.g. `openai`, `gemini`, `groq`, `openrouter`, `anthropic`
- `LLM_MODEL` — e.g. `gpt-4o-mini`, `gemini-2.5-flash`, `llama-3.3-70b-versatile`
- `LLM_API_KEY` — provider API key (never commit)
- `LLM_BASE_URL` — optional custom OpenAI-compatible endpoint

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Tech Stack & AI Tools Used

- **Runtime & Frameworks:** Python 3.11, FastAPI, Uvicorn, Pydantic, Requests
- **AI Models / Assistants:** Used Gemini 4 Neon, Opus 5.5 for writing code
Claude 5.5 Sonnet, GPT 5.6 for prompt generation
