"""The Streamlit page, driven without a browser: start a run, approve the result."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import workflow.poses.agent as agent  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_start_and_approve_in_demo_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(agent, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr("harness.llm.load_env", lambda path=".env": None)

    page = AppTest.from_file(APP, default_timeout=60).run()
    assert not page.exception
    page.sidebar.selectbox[0].select("4_lotti")
    page.sidebar.checkbox[0].check()         # practice fault: the image arrives mirrored
    page.sidebar.button[0].click().run()
    assert not page.exception
    assert page.metric[0].value == "waiting_approval"
    assert "Approve" in [b.label for b in page.button]

    next(b for b in page.button if b.label == "Approve").click().run()
    assert not page.exception
    assert page.metric[0].value == "completed"
    assert list((tmp_path / "runs").glob("*/approved/p04_lotti_a1_m.png"))
