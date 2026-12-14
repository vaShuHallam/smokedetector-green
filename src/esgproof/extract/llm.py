"""LLM clients that return parsed JSON.

The API key is read from the environment (ANTHROPIC_API_KEY), never from
config files. Use a local `.env` file or a CI secret.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional, Protocol

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> Any: ...


def parse_json_reply(text: str) -> Any:
    """Parse a model reply that should be JSON, tolerating code fences and prose around it."""
    cleaned = _FENCE.sub("", text.strip()).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for open_, close in (("{", "}"), ("[", "]")):
        start, end = cleaned.find(open_), cleaned.rfind(close)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Model reply is not valid JSON: {text[:200]!r}")


class AnthropicClient:
    def __init__(self, model: str, max_tokens: int = 2000, temperature: float = 0.0, api_key: Optional[str] = None):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Install the LLM extra: pip install -e ".[llm]"') from exc
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("Set ANTHROPIC_API_KEY in your environment or .env file.")
        self._client = anthropic.Anthropic(api_key=key)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.calls = 0

    def complete_json(self, system: str, user: str) -> Any:
        last_error: Optional[Exception] = None
        for attempt in range(2):
            prompt = user if attempt == 0 else user + "\n\nYour previous reply was not valid JSON. Reply with JSON only."
            msg = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            self.calls += 1
            text = "".join(getattr(b, "text", "") for b in msg.content)
            try:
                return parse_json_reply(text)
            except ValueError as exc:
                last_error = exc
        raise last_error  # type: ignore[misc]


class MockClient:
    """Returns canned replies; for tests. `responder(system, user)` -> dict or JSON string."""

    def __init__(self, responder: Callable[[str, str], Any]):
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str) -> Any:
        self.calls.append((system, user))
        reply = self.responder(system, user)
        return parse_json_reply(reply) if isinstance(reply, str) else reply


def client_from_config(cfg: dict) -> LLMClient:
    llm = cfg.get("llm", {})
    provider = llm.get("provider", "anthropic")
    if provider == "anthropic":
        return AnthropicClient(model=llm["model"], max_tokens=llm.get("max_tokens", 2000), temperature=llm.get("temperature", 0.0))
    raise ValueError(f"Unknown LLM provider: {provider}")
