"""Command line for the pose agent.

    python run.py start --page 4 --figure lotti            # needs OPENROUTER_API_KEY
    python run.py start --page 4 --figure lotti --model policy --checker recorded   # no key needed
    python run.py list
    python run.py show <run>
    python run.py approve <run> [--deny] [--note "..."]
    python run.py resume <run>
"""

from __future__ import annotations

import argparse
import sys
import time

from harness import StateStore
from harness.llm import load_env
from workflow.poses.agent import ROOT, RUNS_DIR, build_harness, make_model, settings_from_env, start_pose_run


def ask_on_terminal(run, action):
    if not sys.stdin.isatty():
        return None                                    # no human here: the run waits in the store
    print(f"\nApproval needed: {action.tool} {action.args}")
    try:
        answer = input("Approve? [y/n, Enter = decide later] ").strip().lower()
    except EOFError:
        return None
    return None if answer not in ("y", "n") else (answer == "y", "decided on the terminal")


def report(result) -> None:
    print(f"run {result.run_id}: {result.status} ({result.stop_reason}) steps={result.steps} cost=${result.cost_usd:.4f} time={result.seconds:.1f}s")
    if result.outcome:
        print(f"  outcome: {result.outcome}")
    if result.status == "waiting_approval":
        print(f"  decide with: python run.py approve {result.run_id}   (or --deny)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pose agent on the harness")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="start a run for one figure of one page")
    start.add_argument("--page", type=int, required=True)
    start.add_argument("--figure", choices=["milo", "lotti"], required=True)
    start.add_argument("--run-id")
    for p in (start, sub.add_parser("resume", help="continue a run from its last checkpoint")):
        p.add_argument("--model", help="OpenRouter model id, or 'policy' for the rule-following stand-in")
        p.add_argument("--checker", choices=["vision", "recorded"])
        p.add_argument("--backend", choices=["replay", "replay_wrong_way", "comfy"])
    sub.choices["resume"].add_argument("run")
    approve = sub.add_parser("approve", help="decide the pending approval of a run, then continue it")
    approve.add_argument("run")
    approve.add_argument("--deny", action="store_true")
    approve.add_argument("--note", default="")
    approve.add_argument("--model")
    approve.add_argument("--checker", choices=["vision", "recorded"])
    approve.add_argument("--backend", choices=["replay", "replay_wrong_way", "comfy"])
    sub.add_parser("list", help="list all runs")
    show = sub.add_parser("show", help="print the trace of a run")
    show.add_argument("run")
    args = parser.parse_args(argv)

    load_env(ROOT / ".env")
    RUNS_DIR.mkdir(exist_ok=True)
    store = StateStore(RUNS_DIR / "state.sqlite")

    if args.command == "list":
        for run in store.list_runs():
            print(f"{run.run_id:28} {run.status:17} {str(run.stop_reason or ''):28} steps={run.steps:<3} ${run.cost_usd:.4f}  {run.task}")
        return 0
    if args.command == "show":
        from harness import Trace

        for event in Trace(RUNS_DIR / args.run / "trace.jsonl").read():
            rest = {k: v for k, v in event.items() if k not in ("ts", "event")}
            print(f"{time.strftime('%H:%M:%S', time.localtime(event['ts']))} {event['event']:19} {rest}")
        return 0

    run_id = getattr(args, "run", None)
    model_name = args.model or (store.get_run(run_id).model if run_id and store.get_run(run_id) else None)
    if model_name and model_name.startswith("policy"):
        model_name = "policy"
    settings = settings_from_env(checker=args.checker, backend=args.backend)
    harness = build_harness(settings, model=make_model(model_name), store=store, runs_dir=RUNS_DIR, approver=ask_on_terminal)
    check = settings.checker
    print(f"image check: {getattr(getattr(check, 'model', None), 'name', None) or type(check).__name__} · images: {settings.backend.name}")

    if args.command == "start":
        run_id = args.run_id or f"p{args.page:02d}-{args.figure}-{time.strftime('%m%d-%H%M%S')}"
        report(start_pose_run(harness, settings, run_id, args.page, args.figure))
        return 0
    if store.get_run(run_id) is None:
        print(f"unknown run '{run_id}'")
        return 1
    if args.command == "approve":
        pending = store.list_actions(run_id, status="pending_approval")
        if not pending:
            print("nothing to decide for this run")
            return 1
        store.decide(run_id, pending[0].key, not args.deny, args.note)
    report(harness.run(run_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
