"""The comparison: a simple agent loop without checkpoints.

It is the loop most tutorials start with: keep the conversation in memory, call the model,
run whatever tool it asks for, repeat. Same model, same tools, same step limit as the harness,
but no saved state, no argument validation, no fixed rules, no approvals, no cost or time
limit and no retries. After an interruption it can only start again from the beginning."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness import ToolRegistry
from harness.llm import Model, ModelError


@dataclass
class SimpleContext:
    workdir: Path
    task: dict[str, Any]
    run_id: str = "simple"
    key: str = ""
    trace: Any = None
    extra_cost_usd: float = 0.0

    def book_cost(self, usd: float, **_: Any) -> None:
        self.extra_cost_usd += usd


@dataclass
class SimpleResult:
    status: str                      # completed | stopped | failed
    stop_reason: str
    outcome: dict[str, Any] | None
    steps: int
    cost_usd: float
    messages: list[dict[str, Any]] = field(default_factory=list)


def run_simple_loop(model: Model, tools: ToolRegistry, workdir: Path, task: dict[str, Any], *, system: str, user: str, max_steps: int = 14) -> SimpleResult:
    workdir.mkdir(parents=True, exist_ok=True)
    context = SimpleContext(workdir=workdir, task=task)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    cost = 0.0
    for step in range(1, max_steps + 1):
        try:
            reply = model.complete(messages, tools.specs())
        except ModelError as exc:
            return SimpleResult("failed", f"model_error: {exc}", None, step - 1, cost + context.extra_cost_usd, messages)
        cost += reply.cost_usd
        messages.append(reply.message)
        calls = reply.message.get("tool_calls") or []
        if not calls:
            return SimpleResult("stopped", "model_stopped_without_result", None, step, cost + context.extra_cost_usd, messages)
        for call in calls:
            name = call["function"]["name"]
            tool = tools.get(name)
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                if tool is None:
                    raise KeyError(f"unknown tool {name}")
                result = tool.fn(context, **args)
                cost += tool.cost_usd                  # paid once the tool has delivered
            except Exception as exc:                   # noqa: BLE001 - the simple loop reports every error to the model
                result = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)})
            if tool is not None and tool.terminal and "error" not in result:
                return SimpleResult("completed", f"terminal:{name}", result, step, cost + context.extra_cost_usd, messages)
    return SimpleResult("stopped", "limit:max_steps", None, max_steps, cost + context.extra_cost_usd, messages)
