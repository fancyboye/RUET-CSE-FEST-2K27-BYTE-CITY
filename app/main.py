"""FastAPI application entry point for Night Watch.

Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from app.api import app

__all__ = ["app"]
