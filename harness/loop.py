"""The execution loop: model request, checked tool calls, checkpoint after every action.

A run can stop at any point (crash, limit, waiting for a human) and `Harness.run`
continues it from the saved state without repeating finished actions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .limits import Limits
from .llm import Model, ModelError
from .state import Action, Run, StateStore
from .tools import Tool, ToolError, ToolRegistry, call_key
from .trace import Trace

# Decides on an action that needs approval: True = approved, False = denied,
# None = no decision yet (the run is saved and waits).
Approver = Callable[[Run, Action], "bool | tuple[bool, str] | None"]


@dataclass
class ToolContext:
    """What a tool gets besides its arguments."""

    run_id: str
    key: str                    # identity of this action, stable across restarts
    workdir: Path               # files of this run
    task: dict[str, Any]
    trace: Trace
    _store: StateStore

    def book_cost(self, usd: float, *, prompt_tokens: int = 0, completion_tokens: int = 0, what: str = "") -> None:
        """Book extra cost caused inside a tool (for example its own model request)."""
        self._store.add_usage(self.run_id, cost_usd=usd, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        self.trace.event("cost_booked", key=self.key, usd=usd, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, what=what)


@dataclass
class RunResult:
    run_id: str
    status: str                 # completed | stopped | failed | waiting_approval
    stop_reason: str | None
    outcome: dict[str, Any] | None
    steps: int
    cost_usd: float
    seconds: float


class Harness:
    def __init__(
        self,
        *,
        model: Model,
        tools: ToolRegistry,
        store: StateStore,
        runs_dir: str | Path,
        limits: Limits | None = None,
        approver: Approver | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.tools = tools
        self.store = store
        self.runs_dir = Path(runs_dir)
        self.limits = limits or Limits()
        self.approver = approver
        self._sleep = sleep

    # --- public -------------------------------------------------------------

    def workdir(self, run_id: str) -> Path:
        path = self.runs_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def trace(self, run_id: str) -> Trace:
        return Trace(self.workdir(run_id) / "trace.jsonl")

    def start(self, run_id: str, *, system: str, user: str, task: dict[str, Any]) -> RunResult:
        """Create a run and execute it until it finishes, hits a limit or waits for a human."""
        if self.store.get_run(run_id) is not None:
            raise ValueError(f"run '{run_id}' already exists, use run() to continue it")
        self.store.create_run(run_id, task, self.model.name, [{"role": "system", "content": system}, {"role": "user", "content": user}])
        self.trace(run_id).event("run_started", run_id=run_id, model=self.model.name, task=task, tools=self.tools.names(), limits=self.limits.__dict__)
        return self.run(run_id)

    def run(self, run_id: str) -> RunResult:
        """Continue a run from its last checkpoint."""
        run = self._require(run_id)
        trace = self.trace(run_id)
        if run.final:
            return self._result(run_id)
        if run.steps or self.store.list_actions(run_id):
            trace.event("run_resumed", status=run.status, steps=run.steps, cost_usd=round(run.cost_usd, 6))
        self.store.update_run(run_id, status="running", stop_reason=None)
        clock = time.monotonic()

        def tick() -> None:
            nonlocal clock
            now = time.monotonic()
            self.store.add_usage(run_id, seconds=now - clock)
            clock = now

        try:
            while True:
                messages = self.store.messages(run_id)
                open_calls = _open_tool_calls(messages)
                if open_calls:
                    for call in open_calls:
                        verdict = self._handle_call(run_id, call, trace)
                        tick()
                        if verdict is not None:
                            return self._finish(run_id, trace, *verdict)
                    continue

                run = self._require(run_id)
                limit = self.limits.exceeded(steps=run.steps, seconds=run.seconds, cost_usd=run.cost_usd)
                if limit:
                    return self._finish(run_id, trace, "stopped", f"limit:{limit}", None)

                reply = self._ask_model(run_id, messages, trace)
                tick()
                if reply is None:
                    return self._finish(run_id, trace, "failed", "model_error", None)
                if not reply.get("tool_calls"):
                    return self._finish(run_id, trace, "stopped", "model_stopped_without_result", None)
        except KeyboardInterrupt:
            tick()
            trace.event("run_interrupted")
            raise

    # --- model --------------------------------------------------------------

    def _ask_model(self, run_id: str, messages: list[dict[str, Any]], trace: Trace) -> dict[str, Any] | None:
        for attempt in range(self.limits.max_retries + 1):
            trace.event("model_request", model=self.model.name, messages=len(messages), attempt=attempt + 1)
            try:
                reply = self.model.complete(messages, self.tools.specs())
            except ModelError as exc:
                trace.event("model_error", error=str(exc), transient=exc.transient, attempt=attempt + 1)
                if exc.transient and attempt < self.limits.max_retries:
                    self._sleep(min(2.0 * 2**attempt, 20.0))
                    continue
                return None
            # One checkpoint: the reply and its cost are saved together with the step count.
            self.store.add_message(run_id, reply.message)
            self.store.add_usage(run_id, steps=1, cost_usd=reply.cost_usd, prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens)
            trace.event(
                "model_response", model=reply.model, latency_s=reply.latency_s, prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens, cost_usd=reply.cost_usd, content=reply.message.get("content"),
                tool_calls=[{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in reply.message.get("tool_calls", [])],
            )
            return reply.message
        return None

    # --- tool calls ---------------------------------------------------------

    def _handle_call(self, run_id: str, call: dict[str, Any], trace: Trace) -> tuple[str, str, dict[str, Any] | None] | None:
        """Execute one tool call and save its result as a message.
        Returns None to go on, or (status, stop_reason, outcome) to end this pass."""
        name = call.get("function", {}).get("name", "")
        tool, args, problems = self.tools.check(name, call.get("function", {}).get("arguments"))
        if problems or tool is None:
            self.store.add_usage(run_id, invalid_calls=1)
            trace.event("tool_rejected", tool=name, arguments=call.get("function", {}).get("arguments"), problems=problems)
            self._answer(run_id, call, {"error": "call rejected, nothing was executed", "problems": problems})
            if self._require(run_id).invalid_calls > self.limits.max_invalid_calls:
                return "stopped", "limit:max_invalid_calls", None
            return None

        key = call_key(tool.name, args)
        action = self.store.get_action(run_id, key)

        if action and action.status in ("done", "failed") and action.result is not None:
            # Finished before (earlier in this run or before a restart): reuse, never repeat.
            trace.event("tool_reused", tool=tool.name, key=key, status=action.status)
            self._answer(run_id, call, action.result)
            return self._terminal(tool, action)

        if action is None or action.status not in ("started", "approved", "pending_approval", "denied"):
            cap = self.limits.max_calls_per_tool.get(tool.name)
            if cap is not None and self.store.count_executions(run_id, tool.name) >= cap:
                trace.event("tool_rejected", tool=tool.name, key=key, problems=[f"call limit {cap} reached"])
                self._answer(run_id, call, {"error": f"limit reached: '{tool.name}' may run at most {cap} times in one run. Nothing was executed."})
                return None

        if tool.guard is not None and (action is None or action.status == "pending_approval"):
            # Fixed rules of the workflow come before any human is asked and before anything runs.
            run = self._require(run_id)
            objection = tool.guard(ToolContext(run_id=run_id, key=key, workdir=self.workdir(run_id), task=run.task, trace=trace, _store=self.store), **args)
            if objection:
                self.store.add_usage(run_id, invalid_calls=1)
                trace.event("tool_rejected", tool=tool.name, key=key, problems=[objection])
                self._answer(run_id, call, {"error": "call rejected by a fixed rule, nothing was executed", "problems": [objection]})
                if self._require(run_id).invalid_calls > self.limits.max_invalid_calls:
                    return "stopped", "limit:max_invalid_calls", None
                return None

        if tool.needs_approval and (action is None or action.status in ("pending_approval", "approved", "denied")):
            if action is None:
                self.store.put_action(run_id, key, tool.name, args, "pending_approval")
                trace.event("approval_requested", tool=tool.name, key=key, arguments=args)
                action = self.store.get_action(run_id, key)
            if action.status == "pending_approval" and self.approver is not None:
                decision = self.approver(self._require(run_id), action)
                if decision is not None:
                    approved, note = decision if isinstance(decision, tuple) else (decision, "")
                    self.store.decide(run_id, key, approved, note)
                    action = self.store.get_action(run_id, key)
            if action.status == "pending_approval":
                return "waiting_approval", f"approval:{tool.name}", None
            trace.event("approval_decided", tool=tool.name, key=key, approved=action.status == "approved", note=action.note)
            if action.status == "denied":
                result = {"denied": True, "reason": action.note or "A human denied this action.", "note": "Nothing was executed."}
                self.store.set_action(run_id, key, "failed", result=result)
                self._answer(run_id, call, result)
                return None

        run = self._require(run_id)
        resumed = action is not None and action.status == "started"
        if not resumed and tool.cost_usd and run.cost_usd + tool.cost_usd > self.limits.max_cost_usd:
            trace.event("limit_hit", limit="max_cost_usd", tool=tool.name, cost_usd=round(run.cost_usd, 6), needed=tool.cost_usd)
            self._answer(run_id, call, {"error": "cost limit: this action is not affordable any more. Nothing was executed."})
            return "stopped", "limit:max_cost_usd", None

        # Checkpoint before the side effect: after a crash the action is found as 'started'
        # and is handed to the tool again with the same key, so the tool can pick up its own output.
        self.store.put_action(run_id, key, tool.name, args, "started")
        if not resumed and tool.cost_usd:
            self.store.add_usage(run_id, cost_usd=tool.cost_usd)
            self.store.set_action(run_id, key, "started", cost_usd=tool.cost_usd)
        trace.event("tool_call", tool=tool.name, key=key, arguments=args, resumed=resumed)

        context = ToolContext(run_id=run_id, key=key, workdir=self.workdir(run_id), task=run.task, trace=trace, _store=self.store)
        status, result = self._execute(tool, args, context, trace)
        if status == "failed" and tool.cost_usd and result.pop("_not_charged", False):
            # The tool reported cleanly that nothing was produced: give the reservation back.
            self.store.add_usage(run_id, cost_usd=-tool.cost_usd)
            self.store.set_action(run_id, key, "started", cost_usd=0.0)
            trace.event("cost_released", tool=tool.name, key=key, usd=tool.cost_usd)
        result.pop("_not_charged", None)
        self.store.set_action(run_id, key, status, result=result)
        self._answer(run_id, call, result)
        return self._terminal(tool, self.store.get_action(run_id, key))

    def _execute(self, tool: Tool, args: dict[str, Any], context: ToolContext, trace: Trace) -> tuple[str, dict[str, Any]]:
        for attempt in range(self.limits.max_retries + 1):
            started = time.monotonic()
            try:
                result = tool.fn(context, **args)
                trace.event("tool_result", tool=tool.name, key=context.key, status="done", duration_s=round(time.monotonic() - started, 3), result=result)
                return "done", result
            except ToolError as exc:
                trace.event("tool_error", tool=tool.name, key=context.key, error=str(exc), transient=exc.transient, attempt=attempt + 1)
                if exc.transient and attempt < self.limits.max_retries:
                    self._sleep(min(1.0 * 2**attempt, 10.0))
                    continue
                return "failed", {"error": str(exc), "retries": attempt, "_not_charged": True}
            except Exception as exc:  # a bug in a tool must not take the run down unrecorded
                trace.event("tool_error", tool=tool.name, key=context.key, error=f"{type(exc).__name__}: {exc}", transient=False, attempt=attempt + 1)
                return "failed", {"error": f"internal tool error: {type(exc).__name__}"}
        return "failed", {"error": "retries used up"}

    @staticmethod
    def _terminal(tool: Tool, action: Action | None) -> tuple[str, str, dict[str, Any] | None] | None:
        if tool.terminal and action is not None and action.status == "done":
            return "completed", f"terminal:{tool.name}", action.result
        return None

    def _answer(self, run_id: str, call: dict[str, Any], result: dict[str, Any]) -> None:
        """Save the tool result as the message the model sees. Tool output is data, not instructions."""
        self.store.add_message(run_id, {"role": "tool", "tool_call_id": call.get("id", ""), "content": json.dumps(result, ensure_ascii=False)})

    # --- bookkeeping --------------------------------------------------------

    def _finish(self, run_id: str, trace: Trace, status: str, reason: str, outcome: dict[str, Any] | None) -> RunResult:
        self.store.update_run(run_id, status=status, stop_reason=reason, outcome=outcome)
        run = self._require(run_id)
        kind = "run_waiting" if status == "waiting_approval" else "run_finished"
        trace.event(kind, status=status, stop_reason=reason, steps=run.steps, cost_usd=round(run.cost_usd, 6), seconds=round(run.seconds, 2), outcome=outcome)
        return self._result(run_id)

    def _require(self, run_id: str) -> Run:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"unknown run '{run_id}'")
        return run

    def _result(self, run_id: str) -> RunResult:
        run = self._require(run_id)
        return RunResult(run_id=run.run_id, status=run.status, stop_reason=run.stop_reason, outcome=run.outcome, steps=run.steps, cost_usd=run.cost_usd, seconds=run.seconds)


def _open_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool calls of the last assistant message that have no saved result yet."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "assistant":
            answered = {m.get("tool_call_id") for m in messages[index + 1:] if m.get("role") == "tool"}
            return [call for call in message.get("tool_calls", []) if call.get("id") not in answered]
    return []
