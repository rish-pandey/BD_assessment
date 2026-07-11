"""A single, swappable LLM interface for both local and hosted open models.

Ollama and Groq both speak the OpenAI Chat Completions protocol, so one thin
wrapper around the ``openai`` client drives both. Switching backends is a
``.env`` change (``LLM_PROVIDER=ollama|groq``) — no code changes anywhere else.

Design goals:
  * uniform ``chat()`` / ``chat_json()`` regardless of backend
  * robust JSON extraction (small local models don't always honour
    ``response_format``), so we try native JSON mode then fall back to parsing
  * light retry on transient errors
"""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from typing import Any

from openai import OpenAI

from src.config import LLMSettings, get_settings

Message = dict[str, str]  # {"role": "system|user|assistant", "content": "..."}


class LLMProvider:
    """Thin OpenAI-compatible chat client with JSON helpers and retries."""

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        # Groq requires a real key; Ollama accepts any placeholder.
        api_key = settings.api_key or "not-needed"
        self.client = OpenAI(
            base_url=settings.base_url,
            api_key=api_key,
            timeout=settings.request_timeout_s,
        )

    # ------------------------------------------------------------------ #
    # Core call
    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        retries: int = 2,
    ) -> str:
        """Return the assistant's text for a chat turn.

        ``json_mode=True`` asks the backend for a JSON object (best-effort;
        prefer :meth:`chat_json` which also parses and repairs the result).
        """
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature if temperature is None else temperature,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return (resp.choices[0].message.content or "").strip()
            except Exception as err:  # noqa: BLE001 — backend-agnostic retry
                last_err = err
                # Some Ollama builds reject response_format; drop it and retry.
                if json_mode and "response_format" in kwargs:
                    kwargs.pop("response_format", None)
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last_err}")

    # ------------------------------------------------------------------ #
    # JSON convenience
    # ------------------------------------------------------------------ #
    def chat_json(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Call the model and return a parsed JSON object.

        Tries native JSON mode first, then extracts the first ``{...}`` block
        from the text as a fallback. Returns ``{}`` if nothing parses.
        """
        raw = self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return _extract_json(raw)

    def health_check(self) -> bool:
        """Quick round-trip to confirm the backend is reachable."""
        try:
            self.chat([{"role": "user", "content": "ping"}], max_tokens=5, retries=0)
            return True
        except Exception:  # noqa: BLE001
            return False


def _extract_json(text: str) -> dict[str, Any]:
    """Best-effort parse of a JSON object from raw model text."""
    text = text.strip()
    # Strip ```json ... ``` fences if present.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fall back to the first balanced-looking object in the string.
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        try:
            return json.loads(brace.group(0))
        except json.JSONDecodeError:
            return {}
    return {}


@lru_cache(maxsize=1)
def get_llm() -> LLMProvider:
    """Return the process-wide LLM provider selected by config/env."""
    return LLMProvider(get_settings().llm)
