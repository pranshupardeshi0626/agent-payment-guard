"""Thin Gemini API helper using the official google-genai SDK.

Used ONLY by agents for language understanding and drafting.
Never imported or used by the deterministic PaymentGuard.
"""

from __future__ import annotations

import os
from typing import Callable

from src.config import GEMINI_MODEL

LLMCallable = Callable[[str], str]


def is_gemini_configured() -> bool:
    """Return True if a non-placeholder GEMINI_API_KEY is available."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key) and key != "your_gemini_api_key_here"


def call_gemini(prompt: str, *, model: str | None = None, timeout_ms: int = 20_000) -> str:
    """Call Gemini with a hard HTTP timeout and return plain text response."""
    if not is_gemini_configured():
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and add your key."
        )
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
    resp = client.models.generate_content(
        model=model or GEMINI_MODEL,
        contents=prompt,
    )
    return (resp.text or "").strip()
