"""The harness on its own, with toy tools and a scripted model (no network, no workflow)."""

from __future__ import annotations

import pytest

from harness import Harness, Limits, StateStore, Tool, ToolError, ToolRegistry
from harness.llm import ModelError, ScriptedModel, tool_call
from harness.tools import call_key, validate_args

NUMBER = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 9}}, "required": ["n"], "additionalProperties": False}
EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}


class Counter:
    """Toy side effect: counts how often the paid action really ran."""

    def __init__(self, fail_first: int = 0, crash_on: int | None = None):
        self.runs, self.fail_first, self.crash_on = 0, fail_first, crash_on

    def __call__(self, context, n):
        self.runs += 1
        if self.runs == self.crash_on:
            raise KeyboardInterrupt
        if self.runs <= self.fail_first:
            raise ToolError("service busy", transient=True)
        return {"paid_for": n}


def make(tmp_path, steps, *, pay=None, limits=None, approver=None, model=None, needs_approval=False):
    pay = pay or Counter()
    tools = ToolRegistry([
        Tool("pay", "Paid action.", NUMBER, pay, cost_usd=0.10, needs_approval=needs_approval),
        Tool("finish", "End the run.", EMPTY, lambda context: {"done": True}, terminal=True),
    ])
    store = StateStore(tmp_path / "state.sqlite")
    harness = Harness(model=model or ScriptedModel(steps), tools=tools, store=store, runs_dir=tmp_path / "runs", limits=limits or Limits(), approver=approver, sleep=lambda s: None)
    return harness, store, pay


def start(harness, run_id="r1"):
    return harness.start(run_id, system="Use the tools.", user="Do the task.", task={})


PAY, FINISH = tool_call("pay", {"n": 1}), tool_call("finish", {})


def test_run_ends_only_through_a_terminal_tool(tmp_path):
    harness, _, pay = make(tmp_path, [PAY, FINISH])
    result = start(harness)
    assert (result.status, result.stop_reason, result.outcome) == ("completed", "terminal:finish", {"done": True})
    assert pay.runs == 1 and result.cost_usd == pytest.approx(0.10)

    harness, _, _ = make(tmp_path / "b", [PAY])
    assert start(harness).stop_reason == "model_stopped_without_result"


def test_step_limit_stops_a_model_that_never_finishes(tmp_path):
    steps = [tool_call("pay", {"n": n}) for n in range(9)]
    harness, _, pay = make(tmp_path, steps, limits=Limits(max_steps=3, max_cost_usd=5.0))
    result = start(harness)
    assert (result.status, result.stop_reason, result.steps) == ("stopped", "limit:max_steps", 3)
    assert pay.runs == 3


def test_cost_limit_is_checked_before_the_paid_action_runs(tmp_path):
    steps = [tool_call("pay", {"n": n}) for n in range(9)]
    harness, _, pay = make(tmp_path, steps, limits=Limits(max_cost_usd=0.25))
    result = start(harness)
    assert result.stop_reason == "limit:max_cost_usd"
    assert pay.runs == 2 and result.cost_usd == pytest.approx(0.20)


def test_per_tool_limit(tmp_path):
    steps = [tool_call("pay", {"n": 1}), tool_call("pay", {"n": 2}), tool_call("pay", {"n": 3}), FINISH]
    harness, store, pay = make(tmp_path, steps, limits=Limits(max_cost_usd=5.0, max_calls_per_tool={"pay": 2}))
    assert start(harness).status == "completed"
    assert pay.runs == 2
    assert "limit" in str(store.messages("r1")[-3]["content"]).lower()


def test_repeated_identical_call_is_answered_from_the_checkpoint(tmp_path):
    harness, _, pay = make(tmp_path, [PAY, PAY, PAY, FINISH])
    result = start(harness)
    assert pay.runs == 1 and result.cost_usd == pytest.approx(0.10)
    assert [e["event"] for e in harness.trace("r1").read()].count("tool_reused") == 2


def test_invalid_calls_are_rejected_and_bounded(tmp_path):
    bad = [tool_call("pay", {"n": 99}), tool_call("pay", "{not json"), tool_call("rm_rf", {}), tool_call("pay", {"n": 1, "extra": True}), tool_call("pay", {})]
    harness, store, pay = make(tmp_path, bad + [FINISH], limits=Limits(max_invalid_calls=4))
    result = start(harness)
    assert (result.status, result.stop_reason) == ("stopped", "limit:max_invalid_calls")
    assert pay.runs == 0 and store.list_actions("r1") == []


def test_transient_tool_error_is_retried_then_reported(tmp_path):
    harness, _, pay = make(tmp_path, [PAY, FINISH], pay=Counter(fail_first=2), limits=Limits(max_retries=2))
    assert start(harness).status == "completed" and pay.runs == 3

    harness, store, pay = make(tmp_path / "b", [PAY, FINISH], pay=Counter(fail_first=9), limits=Limits(max_retries=2))
    assert start(harness).status == "completed"
    assert pay.runs == 3 and store.list_actions("r1")[0].status == "failed"


def test_approval_waits_in_the_store_and_denial_reaches_the_model(tmp_path):
    harness, store, pay = make(tmp_path, [PAY, FINISH], needs_approval=True)
    result = start(harness)
    assert (result.status, result.stop_reason) == ("waiting_approval", "approval:pay")
    assert pay.runs == 0
    assert harness.run("r1").status == "waiting_approval"          # asking again changes nothing
    key = store.list_actions("r1", status="pending_approval")[0].key
    assert store.decide("r1", key, False, "too expensive")
    assert not store.decide("r1", key, True)                       # a decision is final
    result = harness.run("r1")
    assert result.status == "completed" and pay.runs == 0 and result.cost_usd == 0


def test_crash_during_a_tool_resumes_without_repeating_finished_work(tmp_path):
    steps = [tool_call("pay", {"n": 1}), tool_call("pay", {"n": 2}), FINISH]
    harness, store, pay = make(tmp_path, steps, pay=Counter(crash_on=2), limits=Limits(max_cost_usd=5.0))
    with pytest.raises(KeyboardInterrupt):
        start(harness)
    run = store.get_run("r1")
    assert run.status == "running" and [a.status for a in store.list_actions("r1")] == ["done", "started"]

    harness2 = Harness(model=ScriptedModel(steps), tools=harness.tools, store=store, runs_dir=tmp_path / "runs", limits=Limits(max_cost_usd=5.0))
    result = harness2.run("r1")
    assert result.status == "completed"
    assert pay.runs == 3                                            # n=1 once, n=2 crashed once and ran once more
    assert result.cost_usd == pytest.approx(0.20)                   # the interrupted action was reserved once
    assert harness2.model.calls == 1                                # only the missing model step was requested


def test_model_errors(tmp_path):
    model = ScriptedModel([PAY, FINISH], fail_on_calls={1: ModelError("overloaded", transient=True)})
    harness, _, _ = make(tmp_path, [], model=model)
    assert start(harness).status == "completed"

    model = ScriptedModel([PAY], fail_on_calls={1: ModelError("bad key")})
    harness, _, _ = make(tmp_path / "b", [], model=model)
    result = start(harness)
    assert (result.status, result.stop_reason) == ("failed", "model_error")


def test_finished_run_is_not_run_again(tmp_path):
    harness, _, pay = make(tmp_path, [PAY, FINISH])
    start(harness)
    assert harness.run("r1").status == "completed" and pay.runs == 1


def test_trace_records_requests_tools_and_costs_but_no_image_data(tmp_path):
    harness, _, _ = make(tmp_path, [PAY, FINISH])
    start(harness)
    events = harness.trace("r1").read()
    kinds = [e["event"] for e in events]
    for kind in ("run_started", "model_request", "model_response", "tool_call", "tool_result", "run_finished"):
        assert kind in kinds
    response = next(e for e in events if e["event"] == "model_response")
    assert {"cost_usd", "prompt_tokens", "completion_tokens", "latency_s"} <= response.keys()
    assert "duration_s" in next(e for e in events if e["event"] == "tool_result")
    trace = harness.trace("r1")
    trace.event("note", picture="data:image/png;base64," + "A" * 5000, text="x" * 5000)
    last = trace.read()[-1]
    assert "AAAA" not in str(last) and len(last["text"]) < 2100


def test_argument_validation_and_call_key():
    schema = {"type": "object", "properties": {"file": {"type": "string", "pattern": r"[a-z]+\.png"}, "kind": {"enum": ["a", "b"]}}, "required": ["file"], "additionalProperties": False}
    assert validate_args(schema, {"file": "abc.png", "kind": "a"}) == []
    assert validate_args(schema, {"file": "../abc.png"}) and validate_args(schema, {"file": "abc.png", "kind": "c"})
    assert validate_args(schema, {"file": "abc.png", "x": 1}) and validate_args(schema, {}) and validate_args(schema, {"file": 3})
    assert validate_args(NUMBER, {"n": True})                       # a boolean is not an integer
    assert call_key("t", {"a": 1, "b": 2}) == call_key("t", {"b": 2, "a": 1}) != call_key("t", {"a": 1, "b": 3})


def test_local_model_stays_on_this_machine_and_never_gets_the_key(monkeypatch):
    from harness.llm import OPENROUTER_URL, OpenRouterModel

    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    monkeypatch.delenv("LOCAL_MODEL_URL", raising=False)
    local = OpenRouterModel("local/qwen/some-model")
    remote = OpenRouterModel("google/some-model")
    assert local.name == "qwen/some-model" and local.url.startswith("http://127.0.0.1:")
    assert local._api_key == "local"                    # the OpenRouter key is not sent to a local server
    assert remote.url == OPENROUTER_URL and remote._api_key == "secret-key"
