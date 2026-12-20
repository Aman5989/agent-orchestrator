"""LLM client: OpenAI-compatible chat API with a deterministic mock mode.

Design goals
------------
* Zero paid dependencies. Any OpenAI-compatible endpoint works
  (OpenAI, Groq, Together, OpenRouter, a local Ollama/LM Studio server...)
  via three environment variables:

      OPENAI_API_KEY   - if unset/empty, mock mode is used
      OPENAI_BASE_URL  - default https://api.openai.com/v1
      MODEL            - default gpt-4o-mini

* Mock mode is *deterministic* (heuristic analysers in ``agents.py``),
  so the hosted demo works for free, tests are stable, and the project
  never breaks because a key expired.

* Retries with exponential backoff live here, so every agent gets them
  for free. Token counts are estimated (chars / 4) when the provider
  does not return usage.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any, Optional

import httpx


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token for English + code)."""
    return max(1, len(text) // 4)


@dataclass
class LLMResult:
    data: dict[str, Any]
    tokens_estimate: int
    attempts: int


class LLMClient:
    """Minimal async client for OpenAI-compatible /chat/completions."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 2,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.getenv("MODEL", "gpt-4o-mini")
        self.max_retries = max_retries
        self.timeout_s = timeout_s

    @property
    def mock_mode(self) -> bool:
        return not self.api_key.strip()

    async def chat_json(self, system: str, user: str) -> LLMResult:
        """Ask the model for a JSON object; retry transient failures.

        Raises RuntimeError after exhausting retries so the orchestrator
        can record a failed node and fall back to heuristics.
        """
        if self.mock_mode:
            raise RuntimeError("chat_json called in mock mode")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                    )
                    resp.raise_for_status()
                    body = resp.json()
                content = body["choices"][0]["message"]["content"]
                data = json.loads(content)
                usage = body.get("usage") or {}
                tokens = usage.get("total_tokens") or estimate_tokens(system + user + content)
                return LLMResult(data=data, tokens_estimate=int(tokens), attempts=attempt)
            except Exception as exc:  # network, HTTP, or bad JSON -> retry
                last_error = exc
                if attempt <= self.max_retries:
                    await asyncio.sleep(0.5 * (2 ** (attempt - 1)))

        raise RuntimeError(f"LLM call failed after retries: {last_error}")
