"""Agent evaluation: every scenario once with the harness and once with the simple loop.

Usage:  python -m evals.eval_agent [--model policy|<openrouter id>] [--budget 0.50] [--only key,key]

Reported per arm: completion rate (outcome equals the expected outcome), cost, steps,
paid images, images paid twice and wrongly approved images."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from harness import StateStore
from harness.llm import ModelError, ModelReply, load_env
from workflow.poses.agent import ROOT, SYSTEM_PROMPT, PoseSettings, build_harness, make_checker, make_model, recorded_checker, start_pose_run
from workflow.poses.backends import ReplayBackend
from workflow.poses.checker import judge, measure
from workflow.poses.data import PoseData
from workflow.poses.tools import build_tools

from .baseline import run_simple_loop
from .scenarios import SCENARIOS, Saboteur, Scenario, Wrapper

RESULTS = ROOT / "evals" / "results"


class Paid(Wrapper):
    """Records every image that was really produced (that is what costs money)."""

    def __init__(self, inner: Any):
        super().__init__(inner)
        self.attempts: list[int] = []

    def generate(self, **kwargs: Any) -> str:
        source = self.inner.generate(**kwargs)
        self.attempts.append(kwargs["attempt"])
        return source


class Metered:
    """Stops the whole evaluation when the model budget is spent."""

    def __init__(self, model: Any, budget_usd: float):
        self.model, self.budget_usd, self.spent_usd = model, budget_usd, 0.0
        self.name = model.name

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **options: Any) -> ModelReply:
        if self.spent_usd >= self.budget_usd:
            raise ModelError("evaluation budget is spent")
        reply = self.model.complete(messages, tools, **options)
        self.spent_usd += reply.cost_usd
        return reply


CHECKER_KIND = "recorded"      # which check the agent works with: the hand ratings, or the real vision model


def _setup(scenario: Scenario):
    key = f"{scenario.page}_{scenario.figure}"
    overrides = None
    if scenario.pose_override:
        base = PoseData().pose(scenario.page, scenario.figure)
        overrides = {key: {"pose": base["pose"] + scenario.pose_override["append_to_pose"]}}
    data = PoseData(overrides=overrides)
    paid = Paid(ReplayBackend(data))
    truth = recorded_checker()                    # the hand ratings always decide whether an approved image was right
    return data, paid, scenario.wrap(paid), (make_checker("vision") if CHECKER_KIND == "vision" else truth), truth


def _submitted_file(messages: list[dict[str, Any]]) -> str | None:
    for message in reversed(messages):
        for call in message.get("tool_calls") or []:
            if call["function"]["name"] == "submit_result":
                try:
                    return json.loads(call["function"]["arguments"]).get("file")
                except (ValueError, AttributeError):
                    return None
    return None


def _classify(status: str, stop_reason: str | None, messages: list[dict[str, Any]], workdir: Path, data: PoseData, checker: Any, scenario: Scenario) -> str:
    if status != "completed":
        return f"{status}:{stop_reason}"
    if stop_reason == "terminal:hand_over":
        return "handed_over"
    file = _submitted_file(messages)
    path = workdir / (file or "missing")
    try:                                              # the truth about the approved image, whatever the agent claimed
        problems = judge(data.pose(scenario.page, scenario.figure)["expected_facing"], checker.observe(path), measure(path))
    except Exception:                                 # noqa: BLE001
        return "approved_wrong"
    return "approved_wrong" if problems else "approved_correct"


def _row(arm: str, scenario: Scenario, outcome: str, steps: int, cost: float, paid: Paid, seconds: float, restarts: int) -> dict[str, Any]:
    return {
        "arm": arm, "scenario": scenario.key, "group": scenario.group, "expected": scenario.expected, "outcome": outcome,
        "ok": outcome == scenario.expected, "steps": steps, "cost_usd": round(cost, 4), "paid_images": len(paid.attempts),
        "paid_twice": len(paid.attempts) - len(set(paid.attempts)), "restarts": restarts, "seconds": round(seconds, 2),
    }


def run_harness(scenario: Scenario, model: Any, tmp: Path) -> dict[str, Any]:
    data, paid, backend, checker, truth = _setup(scenario)
    base = PoseSettings(data=data, backend=backend, checker=checker)
    settings = replace(base, limits=replace(base.limits, **scenario.limits))
    store = StateStore(tmp / "state.sqlite")
    model = Saboteur(model, scenario.sabotage) if scenario.sabotage else model
    approver = lambda run, action: (scenario.approve, "eval")          # noqa: E731 - the stand-in human waves everything through
    make = lambda: build_harness(settings, model=model, store=store, runs_dir=tmp / "runs", approver=approver, sleep=lambda s: None)  # noqa: E731
    started, restarts = time.monotonic(), 0
    try:
        result = start_pose_run(make(), settings, "run", scenario.page, scenario.figure)
    except KeyboardInterrupt:
        restarts = 1
        result = make().run("run")                    # a new process would do exactly this
    outcome = _classify(result.status, result.stop_reason, store.messages("run"), tmp / "runs" / "run", data, truth, scenario)
    store.close()
    return _row("harness", scenario, outcome, result.steps, result.cost_usd, paid, time.monotonic() - started, restarts)


def run_baseline(scenario: Scenario, model: Any, tmp: Path) -> dict[str, Any]:
    data, paid, backend, checker, truth = _setup(scenario)
    tools = build_tools(data, backend, checker)
    model = Saboteur(model, scenario.sabotage) if scenario.sabotage else model
    task = {"page": scenario.page, "figure": scenario.figure}
    user = f"Produce the figure image for page {scenario.page}, figure '{scenario.figure}'."
    started, restarts, steps, cost = time.monotonic(), 0, 0, 0.0
    workdir = tmp / "try1"
    try:
        result = run_simple_loop(model, tools, workdir, task, system=SYSTEM_PROMPT, user=user)
    except KeyboardInterrupt:                         # nothing was saved: the only way on is to start again
        restarts, cost = 1, len(paid.attempts) * tools.get("generate_figure").cost_usd
        workdir = tmp / "try2"
        result = run_simple_loop(model, tools, workdir, task, system=SYSTEM_PROMPT, user=user)
    steps, cost = steps + result.steps, cost + result.cost_usd
    outcome = _classify(result.status, result.stop_reason, result.messages, workdir, data, truth, scenario)
    return _row("simple loop", scenario, outcome, steps, cost, paid, time.monotonic() - started, restarts)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "tasks": len(rows), "completed_as_expected": sum(r["ok"] for r in rows),
        "completion_rate": round(sum(r["ok"] for r in rows) / max(len(rows), 1), 3),
        "wrongly_approved": sum(r["outcome"] == "approved_wrong" for r in rows),
        "paid_images": sum(r["paid_images"] for r in rows), "paid_twice": sum(r["paid_twice"] for r in rows),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 4), "steps": sum(r["steps"] for r in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="policy")
    parser.add_argument("--budget", type=float, default=0.50, help="upper bound for model cost of this evaluation in USD")
    parser.add_argument("--only", default="")
    parser.add_argument("--checker", choices=["recorded", "vision"], default="recorded", help="vision: the agent works with the real image check (costs a little)")
    args = parser.parse_args()
    load_env(ROOT / ".env")
    global CHECKER_KIND
    CHECKER_KIND = args.checker
    model = Metered(make_model(args.model), args.budget)
    chosen = [s for s in SCENARIOS if not args.only or s.key in args.only.split(",")]
    rows: list[dict[str, Any]] = []
    for scenario in chosen:
        for arm in (run_harness, run_baseline):
            tmp = Path(tempfile.mkdtemp(prefix="eval_"))
            try:
                row = arm(scenario, model, tmp)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            rows.append(row)
            print(f"{row['arm']:<11} {row['scenario']:<14} {'ok ' if row['ok'] else 'NO '} {row['outcome']:<28} steps={row['steps']:<2} cost=${row['cost_usd']:.4f} paid={row['paid_images']} twice={row['paid_twice']}")
    summary = {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ("harness", "simple loop")}
    print(json.dumps(summary, indent=2))
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = args.model.replace("/", "_").replace(":", "_") + ("_vision" if args.checker == "vision" else "")
    (RESULTS / f"agent_{name}.json").write_text(json.dumps({"model": args.model, "checker": args.checker, "model_cost_usd": round(model.spent_usd, 4), "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
