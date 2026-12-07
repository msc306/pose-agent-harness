"""A rule-following stand-in for the controlling model.

It walks the procedure of the system prompt without calling a model, so the harness,
the approvals and the trace can be tried without an API key. It is also the reference
in the evaluation: what a model that follows the procedure exactly would do."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from harness.llm import ModelReply, tool_call

from .tools import MAX_ATTEMPTS

SWAPPED = {("left", "right"), ("right", "left")}


@dataclass
class PolicyModel:
    name: str = "policy (no model)"
    calls: int = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **options: Any) -> ModelReply:
        self.calls += 1
        return ModelReply(message={"role": "assistant", "content": "", "tool_calls": [self._next(messages)]}, model=self.name)

    @staticmethod
    def _next(messages: list[dict[str, Any]]) -> dict[str, Any]:
        calls = {c["id"]: c["function"] for m in messages if m.get("role") == "assistant" for c in m.get("tool_calls") or []}
        results = [(calls[m["tool_call_id"]]["name"], json.loads(m["content"])) for m in messages if m.get("role") == "tool" and m.get("tool_call_id") in calls]
        if not results:
            return tool_call("read_scene", {})
        name, result = results[-1]
        attempts = sum(1 for n, r in results if n == "generate_figure" and "file" in r)
        errors = sum(1 for n, r in results if "error" in r)
        files = [r["file"] for n, r in results if n in ("generate_figure", "mirror_image") and "file" in r]
        checked = {r["file"] for n, r in results if n == "check_image" and "passed" in r}
        if "error" in result and name != "generate_figure" and files and files[-1] not in checked and errors < 3:
            return tool_call("check_image", {"file": files[-1]})        # a rejected shortcut: go back to the procedure
        if "error" in result or result.get("denied"):
            if errors >= 2 or result.get("denied"):
                return tool_call("hand_over", {"reason": f"{name} did not work: {str(result.get('error') or result.get('note') or 'denied')[:200]}"})
            return tool_call("generate_figure", {"attempt": attempts + 1})
        if name == "read_scene":
            return tool_call("generate_figure", {"attempt": 1})
        if name in ("generate_figure", "mirror_image"):
            return tool_call("check_image", {"file": result["file"]})
        if name == "check_image":
            file, problems = result["file"], result["problems"]
            if result["passed"]:
                return tool_call("submit_result", {"file": file, "summary": f"{file} passed the check, figure faces {result['observed_facing']}."})
            only_direction = len(problems) == 1 and (result["expected_facing"], result["observed_facing"]) in SWAPPED
            if only_direction and not file.endswith("_m.png"):
                return tool_call("mirror_image", {"file": file})
            if attempts < MAX_ATTEMPTS:
                return tool_call("generate_figure", {"attempt": attempts + 1, "correction": "; ".join(problems)[:300]})
            return tool_call("hand_over", {"reason": f"No image passed after {attempts} attempts: {'; '.join(problems)}"[:400]})
        return tool_call("hand_over", {"reason": f"Unexpected state after {name}."})
