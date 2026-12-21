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


class OpenAICompatibleClient:
    """Any server speaking the OpenAI chat-completions API: Ollama (local),
    vLLM or LM Studio (local or a GPU machine), or a hosted endpoint.

    Ollama: base_url http://localhost:11434/v1, no key needed.
    A key, if the server needs one, is read from LLM_API_KEY.
    """

    def __init__(self, base_url: str, model: str, max_tokens: int = 2000, temperature: float = 0.0,
                 json_mode: bool = True, timeout: float = 300.0, api_key: Optional[str] = None,
                 api_key_env: str = "LLM_API_KEY", min_interval: float = 0.0, extra: Optional[dict] = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.json_mode, self.timeout = json_mode, timeout
        self.api_key = api_key or os.environ.get(api_key_env)
        self.min_interval = min_interval  # seconds between calls, to respect free-tier rate limits
        self.extra = extra or {}  # provider-specific request fields, e.g. reasoning_effort
        self._last = 0.0
        self.calls = 0

    def _post(self, payload: dict) -> dict:
        import time
        import urllib.error
        import urllib.request

        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              # some gateways (e.g. Cloudflare in front of Groq) reject urllib's default agent
                                              "User-Agent": "esgproof/0.1 (+https://github.com/vaShuHallam/smokedetector-green)",
                                              **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
        for attempt in range(7):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                # 429 rate limited, 5xx overloaded: back off (10, 20, 40, 60 ... s) and retry
                if exc.code in (429, 500, 502, 503, 504) and attempt < 6:
                    retry_after = exc.headers.get("Retry-After")
                    time.sleep(float(retry_after) if retry_after else min(60, 10 * 2 ** attempt))
                    continue
                body = exc.read().decode(errors="replace")[:500]
                raise RuntimeError(f"HTTP {exc.code} from {self.url} (model {self.model!r}): {body}") from None

    def complete_json(self, system: str, user: str) -> Any:
        last_error: Optional[Exception] = None
        for attempt in range(2):
            prompt = user if attempt == 0 else user + "\n\nYour previous reply was not valid JSON. Reply with JSON only."
            payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
            if self.json_mode:
                payload["response_format"] = {"type": "json_object"}
            payload.update(self.extra)
            data = self._post(payload)
            self.calls += 1
            text = data["choices"][0]["message"]["content"] or ""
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


def client_from_config(cfg: dict, provider: Optional[str] = None) -> LLMClient:
    """`provider` picks a block under `llm.providers`; default is `llm.default`."""
    llm = cfg.get("llm", {})
    name = provider or llm.get("default", "local")
    p = llm.get("providers", {}).get(name)
    if p is None:
        raise ValueError(f"Unknown LLM provider {name!r}; configured: {list(llm.get('providers', {}))}")
    kind = p.get("type", name)
    common = dict(max_tokens=p.get("max_tokens", 2000), temperature=p.get("temperature", 0.0))
    if kind == "anthropic":
        return AnthropicClient(model=p["model"], **common)
    if kind == "openai_compatible":
        return OpenAICompatibleClient(base_url=p["base_url"], model=p["model"], json_mode=p.get("json_mode", True),
                                      timeout=p.get("timeout", 300), api_key_env=p.get("api_key_env", "LLM_API_KEY"),
                                      min_interval=p.get("min_interval", 2.5 if "api_key_env" in p else 0.0),
                                      extra=p.get("extra"), **common)
    raise ValueError(f"Unknown provider type {kind!r}")
