"""Streamlit front end: start a run, approve or deny what waits for a human, inspect the trace.

Start with:  streamlit run app.py"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import streamlit as st

from harness import StateStore, Trace
from harness.llm import load_env
from workflow.poses.agent import DEFAULT_MODEL, ROOT, RUNS_DIR, build_harness, make_model, settings_from_env, start_pose_run
from workflow.poses.data import PoseData
from workflow.poses.backends import WrongWayBackend
from workflow.poses.tools import load_files

load_env(ROOT / ".env")
HAS_KEY = bool(os.environ.get("OPENROUTER_API_KEY"))
MODELS = (["policy"] if not HAS_KEY else [os.environ.get("HARNESS_MODEL", DEFAULT_MODEL), "policy"])
CHECKERS = (["recorded"] if not HAS_KEY else ["vision", "recorded"])

st.set_page_config(page_title="Pose agent", layout="wide")


def store() -> StateStore:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return StateStore(RUNS_DIR / "state.sqlite")


def harness_for(model_name: str, checker: str, db: StateStore, wrong_way: bool = False):
    settings = settings_from_env(checker=checker)
    if wrong_way:      # constructed fault for the demo: every image arrives mirrored
        settings.backend = WrongWayBackend(settings.backend)
    return build_harness(settings, model=make_model(model_name), store=db, runs_dir=RUNS_DIR), settings


def stored_model(name: str | None) -> str:
    return "policy" if (name or "").startswith("policy") else (name or DEFAULT_MODEL)


def wrong_way_of(run_id: str) -> bool:
    return (RUNS_DIR / run_id / "wrong_way.txt").exists()


def checker_of(run_id: str) -> str:
    note = RUNS_DIR / run_id / "checker.txt"
    return note.read_text(encoding="utf-8").strip() if note.exists() else CHECKERS[0]


db = store()
data = PoseData()

# --- sidebar: start a run -------------------------------------------------------------------
with st.sidebar:
    st.header("New run")
    if not HAS_KEY:
        st.info("No OPENROUTER_API_KEY found. The app runs in demo mode: a rule-following stand-in replaces the model and the image check answers from the hand ratings.")
    keys = sorted(data.poses, key=lambda k: (int(k.split("_")[0]), k))
    choice = st.selectbox("Page and figure", keys, format_func=lambda k: f"page {k.split('_')[0]} · {k.split('_')[1]}")
    model_name = st.selectbox("Controlling model", MODELS)
    checker_kind = st.selectbox("Image check", CHECKERS, help="vision: a vision model looks at the image. recorded: answers from the hand ratings (free, recorded images only).")
    st.caption(f"Images: {os.environ.get('POSES_BACKEND', 'replay')} · cost limit per run: ${os.environ.get('HARNESS_MAX_COST_USD', '0.25')}")
    wrong_way = st.checkbox("Practice fault: deliver the image mirrored", help="The recorded images face the right way. This switch mirrors them on delivery, so the check has a direction fault to find and the agent a repair to make.")
    if st.button("Start run", type="primary"):
        page, figure = choice.split("_")
        run_id = f"p{int(page):02d}-{figure}-{time.strftime('%m%d-%H%M%S')}"
        harness, settings = harness_for(model_name, checker_kind, db, wrong_way)
        (harness.workdir(run_id) / "checker.txt").write_text(checker_kind, encoding="utf-8")
        if wrong_way:
            (harness.workdir(run_id) / "wrong_way.txt").write_text("images are delivered mirrored on purpose", encoding="utf-8")
        with st.spinner("The agent is working ..."):
            start_pose_run(harness, settings, run_id, int(page), figure)
        st.session_state["run"] = run_id
        st.rerun()

# --- overview -------------------------------------------------------------------------------
st.title("Pose agent")
st.caption("An agent harness with checkpoints, limits and human approval, shown on one job: a checked figure image for one page of a picture book.")
runs = db.list_runs()
if not runs:
    st.write("No runs yet. Start one in the sidebar. Page 25 · milo shows a hand-over to a human; tick the practice fault to see a repair by mirroring.")
    st.stop()

ids = [r.run_id for r in runs]
current = st.session_state.get("run")
run_id = st.selectbox("Run", ids, index=ids.index(current) if current in ids else 0, format_func=lambda i: f"{i} · {db.get_run(i).status}")
run = db.get_run(run_id)
workdir = RUNS_DIR / run_id

a, b, c, d, e = st.columns(5)
a.metric("Status", run.status)
b.metric("Steps", run.steps)
c.metric("Cost", f"${run.cost_usd:.4f}")
d.metric("Tokens in / out", f"{run.prompt_tokens} / {run.completion_tokens}")
e.metric("Rejected calls", run.invalid_calls)
if run.stop_reason:
    st.caption(f"Reason: {run.stop_reason}")

# --- waiting for a human --------------------------------------------------------------------
pending = db.list_actions(run_id, status="pending_approval")
if pending:
    action = pending[0]
    st.subheader("Your decision is needed")
    st.write(f"The agent asks to run **{action.tool}**.")
    st.json(action.args, expanded=True)
    file = action.args.get("file")
    if file and (workdir / file).exists():
        st.image(str(workdir / file), width=360)
    note = st.text_input("Note (optional)")
    yes, no, _ = st.columns([1, 1, 6])
    decision = True if yes.button("Approve", type="primary") else False if no.button("Deny") else None
    if decision is not None:
        db.decide(run_id, action.key, decision, note)
        harness, _ = harness_for(stored_model(run.model), checker_of(run_id), db, wrong_way_of(run_id))
        with st.spinner("The agent continues ..."):
            harness.run(run_id)
        st.rerun()
elif not run.final:
    st.warning("This run was interrupted. Nothing that was finished will be repeated.")
    if st.button("Continue from the last checkpoint"):
        harness, _ = harness_for(stored_model(run.model), checker_of(run_id), db, wrong_way_of(run_id))
        with st.spinner("The agent continues ..."):
            harness.run(run_id)
        st.rerun()

if run.outcome:
    st.subheader("Result")
    st.json(run.outcome, expanded=True)

# --- images ---------------------------------------------------------------------------------
files = load_files(workdir) if workdir.exists() else {}
if files:
    st.subheader("Images of this run")
    columns = st.columns(max(len(files), 3))
    for column, (name, info) in zip(columns, files.items()):
        check = info.get("check")
        verdict = "not checked" if not check else "passed" if check["passed"] else "failed"
        column.image(str(workdir / name), caption=f"{name} · {verdict}")
        if check and check["problems"]:
            column.caption("; ".join(check["problems"]))

# --- trace ----------------------------------------------------------------------------------
st.subheader("Trace")
events = Trace(workdir / "trace.jsonl").read() if (workdir / "trace.jsonl").exists() else []
start_ts = events[0]["ts"] if events else 0
rows = []
for event in events:
    detail = {k: v for k, v in event.items() if k not in ("ts", "event")}
    rows.append({
        "t (s)": round(event["ts"] - start_ts, 2), "event": event["event"], "tool": detail.pop("tool", ""),
        "latency (s)": detail.get("latency_s", detail.get("duration_s", "")), "cost ($)": detail.get("cost_usd", detail.get("usd", "")),
        "detail": json.dumps(detail, ensure_ascii=False)[:300],
    })
st.dataframe(rows, hide_index=True)
with st.expander("Raw trace (JSON lines)"):
    st.code("\n".join(json.dumps(e, ensure_ascii=False) for e in events), language="json")
