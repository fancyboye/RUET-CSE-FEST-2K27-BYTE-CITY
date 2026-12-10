"""FastAPI routes for Night Watch: GET /health and POST /decide (Member 1 — Backend & API)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI(title="Night Watch Fraud Rule Engine")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/decide")
def decide() -> JSONResponse:
    """Placeholder for Member 1: request validation -> ordering.receive_event -> pipeline."""
    return JSONResponse(status_code=501, content={"error": "NOT_IMPLEMENTED"})
