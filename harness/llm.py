"""Model access. `OpenRouterModel` talks to OpenRouter over plain HTTP,
`ScriptedModel` replays fixed replies so the loop can be tested without a network."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class ModelError(Exception):
    def __init__(self, message: str, *, transient: bool = False):
        super().__init__(message)
        self.transient = transient


@dataclass
class ModelReply:
    message: dict[str, Any]          # assistant message, ready to append to the conversation
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    model: str = ""


class Model(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **options: Any) -> ModelReply: ...


def load_env(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from a local .env file into the environment (existing values win)."""
    file = Path(path)
    if not file.exists():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class OpenRouterModel:
    def __init__(self, name: str, *, api_key: str | None = None, timeout: float = 90.0, temperature: float = 0.0, max_tokens: int = 1200):
        # "local/<id>" talks to a model on this machine (LM Studio or any OpenAI-compatible server): no key, no cost.
        self.local = name.startswith("local/")
        self.name = name.removeprefix("local/")
        self.url = os.environ.get("LOCAL_MODEL_URL", "http://127.0.0.1:1234/v1/chat/completions") if self.local else OPENROUTER_URL
        self._api_key = "local" if self.local else (api_key or os.environ.get("OPENROUTER_API_KEY", ""))
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **options: Any) -> ModelReply:
        if not self._api_key:
            raise ModelError("OPENROUTER_API_KEY is not set")
        payload: dict[str, Any] = {"model": self.name, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}
        if tools:
            payload["tools"] = tools
        payload.update(options)
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json", "X-Title": "agent-harness-capstone"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            try:                                        # keep the provider's message, drop account details from the body
                detail = str(json.loads(detail)["error"]["message"])
            except (ValueError, KeyError, TypeError):
                pass
            detail = detail[:300]
            raise ModelError(f"OpenRouter HTTP {exc.code}: {detail}", transient=exc.code in (408, 429, 500, 502, 503, 504)) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ModelError(f"OpenRouter not reachable: {exc}", transient=True) from exc
        latency = time.monotonic() - started
        if body.get("error"):
            code = body["error"].get("code")
            raise ModelError(f"OpenRouter error: {body['error'].get('message')}", transient=code in (408, 429, 500, 502, 503, 504))
        choices = body.get("choices") or []
        if not choices:
            raise ModelError("OpenRouter returned no choices", transient=True)
        raw = choices[0]["message"]
        message: dict[str, Any] = {"role": "assistant", "content": raw.get("content") or ""}
        if raw.get("tool_calls"):
            message["tool_calls"] = raw["tool_calls"]
        usage = body.get("usage") or {}
        return ModelReply(
            message=message,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cost_usd=float(usage.get("cost") or 0.0),
            latency_s=round(latency, 3),
            model=body.get("model", self.name),
        )


def tool_call(name: str, arguments: dict[str, Any] | str, call_id: str | None = None) -> dict[str, Any]:
    """Build one tool call in the Chat Completions format (helper for scripted models)."""
    text = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return {"id": call_id or f"call_{name}_{abs(hash(text)) % 10**8}", "type": "function", "function": {"name": name, "arguments": text}}


Step = Callable[[list[dict[str, Any]]], dict[str, Any]] | dict[str, Any]


@dataclass
class ScriptedModel:
    """Deterministic stand-in for a model. Each step is an assistant message or a
    function that builds one from the conversation so far. The position in the script
    is derived from the conversation, so a resumed run continues at the right step."""

    steps: list[Step]
    name: str = "scripted"
    cost_per_call_usd: float = 0.0
    fail_on_calls: dict[int, ModelError] = field(default_factory=dict)
    calls: int = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **options: Any) -> ModelReply:
        self.calls += 1
        if self.calls in self.fail_on_calls:
            raise self.fail_on_calls[self.calls]
        position = sum(1 for message in messages if message.get("role") == "assistant")
        if position >= len(self.steps):
            return ModelReply(message={"role": "assistant", "content": "Nothing left to do."}, cost_usd=self.cost_per_call_usd, model=self.name)
        step = self.steps[position]
        message = step(messages) if callable(step) else step
        if "function" in message:           # a bare tool call stands for a message with that one call
            message = {"tool_calls": [message]}
        return ModelReply(message={"role": "assistant", "content": "", **message}, prompt_tokens=10, completion_tokens=5, cost_usd=self.cost_per_call_usd, model=self.name)
