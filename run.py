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
import os
import sys
import time

from harness import StateStore
from harness.llm import load_env
from workflow.poses.agent import DEFAULT_CHECK_MODEL, DEFAULT_MODEL, ROOT, RUNS_DIR, build_harness, make_model, settings_from_env, start_pose_run


def needs_key(model_name: str) -> bool:
    return model_name != "policy" and not model_name.startswith("local/")


def stored(run_id: str | None, name: str) -> str | None:
    """Settings a run was started with, kept in its folder (the page in app.py uses the same files)."""
    note = RUNS_DIR / run_id / name if run_id else None
    return note.read_text(encoding="utf-8").strip() if note and note.exists() else None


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
    if result.stop_reason == "model_error":
        from harness import Trace

        errors = [e for e in Trace(RUNS_DIR / result.run_id / "trace.jsonl").read() if e["event"] == "model_error"]
        if errors:
            print(f"  model error: {errors[-1]['error']}")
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

        if store.get_run(args.run) is None:
            print(f"unknown run '{args.run}' (see: python run.py list)")
            return 1
        for event in Trace(RUNS_DIR / args.run / "trace.jsonl").read():
            rest = {k: v for k, v in event.items() if k not in ("ts", "event")}
            print(f"{time.strftime('%H:%M:%S', time.localtime(event['ts']))} {event['event']:19} {rest}")
        return 0

    run_id = getattr(args, "run", None)
    model_name = args.model or (store.get_run(run_id).model if run_id and store.get_run(run_id) else None)
    if model_name and model_name.startswith("policy"):
        model_name = "policy"
    if run_id and args.command != "start" and store.get_run(run_id) is None:
        print(f"unknown run '{run_id}' (see: python run.py list)")
        return 1
    # A continued run keeps the image check and image source it was started with.
    checker_kind = args.checker or stored(run_id, "checker.txt") or os.environ.get("POSES_CHECKER", "vision")
    backend_kind = args.backend or ("replay_wrong_way" if stored(run_id, "wrong_way.txt") is not None else None)
    has_key = bool(os.environ.get("OPENROUTER_API_KEY"))
    if not has_key and needs_key(model_name or os.environ.get("HARNESS_MODEL", DEFAULT_MODEL)):
        print("OPENROUTER_API_KEY is not set. Enter a key in .env (see settings.example.txt) or run without one: --model policy --checker recorded")
        return 1
    if not has_key and checker_kind == "vision" and needs_key(os.environ.get("HARNESS_CHECK_MODEL", DEFAULT_CHECK_MODEL)):
        print("no OPENROUTER_API_KEY: the image check answers from the hand ratings (--checker recorded)")
        checker_kind = "recorded"
    settings = settings_from_env(checker=checker_kind, backend=backend_kind)
    harness = build_harness(settings, model=make_model(model_name), store=store, runs_dir=RUNS_DIR, approver=ask_on_terminal)
    check = settings.checker
    print(f"image check: {getattr(getattr(check, 'model', None), 'name', None) or type(check).__name__} · images: {settings.backend.name}")

    if args.command == "start":
        if settings.data.pose(args.page, args.figure) is None:
            print(f"the book plan has no figure '{args.figure}' on page {args.page}")
            return 1
        run_id = args.run_id or f"p{args.page:02d}-{args.figure}-{time.strftime('%m%d-%H%M%S')}"
        (harness.workdir(run_id) / "checker.txt").write_text(checker_kind, encoding="utf-8")
        if settings.backend.name.startswith("wrong_way"):
            (harness.workdir(run_id) / "wrong_way.txt").write_text("images are delivered mirrored on purpose", encoding="utf-8")
        report(start_pose_run(harness, settings, run_id, args.page, args.figure))
        return 0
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
