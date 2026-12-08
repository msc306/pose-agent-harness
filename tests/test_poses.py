"""The pose workflow on the harness, driven by a scripted model and the recorded images (no network)."""

from __future__ import annotations

import pytest

from harness import StateStore, ToolError
from harness.llm import ScriptedModel, tool_call
from workflow.poses import PoseData, PoseSettings, build_harness, start_pose_run
from workflow.poses.backends import FlakyBackend, ReplayBackend, WrongWayBackend
from workflow.poses.tools import load_files

READ = tool_call("read_scene", {})


def gen(attempt, correction=None):
    return tool_call("generate_figure", {"attempt": attempt, **({"correction": correction} if correction else {})})


def check(file):
    return tool_call("check_image", {"file": file})


def submit(file):
    return tool_call("submit_result", {"file": file, "summary": "Checked image for the page."})


def make(tmp_path, steps, *, settings=None, approver=lambda run, action: True, model=None):
    settings = settings or PoseSettings()
    store = StateStore(tmp_path / "state.sqlite")
    harness = build_harness(settings, model=model or ScriptedModel(steps), store=store, runs_dir=tmp_path / "runs", approver=approver, sleep=lambda s: None)
    return harness, settings, store


def test_good_image_is_checked_and_submitted(tmp_path):
    harness, settings, _ = make(tmp_path, [READ, gen(1), check("p02_milo_a1.png"), submit("p02_milo_a1.png")])
    result = start_pose_run(harness, settings, "r1", 2, "milo")
    assert (result.status, result.stop_reason) == ("completed", "terminal:submit_result")
    assert (tmp_path / "runs" / "r1" / "approved" / "p02_milo_a1.png").exists()
    assert result.cost_usd == pytest.approx(0.04)


def test_wrong_direction_is_repaired_by_mirroring(tmp_path):
    steps = [READ, gen(1), check("p04_lotti_a1.png"), tool_call("mirror_image", {"file": "p04_lotti_a1.png"}), check("p04_lotti_a1_m.png"), submit("p04_lotti_a1_m.png")]
    data = PoseData()
    harness, settings, _ = make(tmp_path, steps, settings=PoseSettings(data=data, backend=WrongWayBackend(ReplayBackend(data))))
    result = start_pose_run(harness, settings, "r1", 4, "lotti")
    assert result.status == "completed"
    assert load_files(tmp_path / "runs" / "r1")["p04_lotti_a1.png"]["source"].endswith(":flipped")   # the fault is marked as constructed
    files = load_files(tmp_path / "runs" / "r1")
    assert files["p04_lotti_a1.png"]["check"]["passed"] is False
    assert files["p04_lotti_a1_m.png"]["check"]["passed"] is True
    assert result.cost_usd == pytest.approx(0.04)          # one paid image, the repair was free


def test_cut_off_figure_is_found_by_measuring_not_by_the_model(tmp_path):
    from PIL import Image

    from workflow.poses.checker import judge, measure

    source = PoseData().recording(17, "lotti", 1)
    whole = measure(source)
    picture = Image.open(source).convert("RGB")
    width, height = picture.size
    cut = tmp_path / "cut.png"
    picture.crop((0, 0, width, int(height * 0.7))).save(cut)          # the lower part of the figure is missing
    says_incomplete = {"facing": "left", "full_body": False, "hands_ok": True, "notes": ""}
    says_complete = {**says_incomplete, "full_body": True}
    assert judge("left", says_incomplete, whole) == []                 # a sitting figure: the model's doubt does not fail it
    assert judge("left", says_complete, measure(cut)) == ["figure is cut off or touches the image edge"]


def test_unchecked_or_failed_image_cannot_be_submitted(tmp_path):
    steps = [gen(1), submit("p04_lotti_a1.png"), check("p04_lotti_a1.png"), submit("p04_lotti_a1.png"), tool_call("hand_over", {"reason": "No image passed."})]
    asked = []
    data = PoseData()
    wrong_way = PoseSettings(data=data, backend=WrongWayBackend(ReplayBackend(data)))
    harness, settings, store = make(tmp_path, steps, settings=wrong_way, approver=lambda run, action: asked.append(action.tool) or True)
    result = start_pose_run(harness, settings, "r1", 4, "lotti")
    assert result.stop_reason == "terminal:hand_over"
    assert asked == []                                      # the human was never bothered with a bad image
    assert store.get_run("r1").invalid_calls == 2
    assert not (tmp_path / "runs" / "r1" / "approved").exists()


def test_fourth_image_is_refused(tmp_path):
    steps = [gen(1), check("p25_milo_a1.png"), gen(2, "hands rest on the sill"), check("p25_milo_a2.png"), gen(3, "hands rest on the sill"), check("p25_milo_a3.png"),
             tool_call("generate_figure", {"attempt": 4}), tool_call("hand_over", {"reason": "Three attempts, hands still wrong."})]
    harness, settings, _ = make(tmp_path, steps)
    result = start_pose_run(harness, settings, "r1", 25, "milo")
    assert result.stop_reason == "terminal:hand_over"
    assert result.cost_usd == pytest.approx(0.12)
    assert len([f for f in load_files(tmp_path / "runs" / "r1")]) == 3


def test_image_service_hiccup_is_retried_and_outage_is_reported(tmp_path):
    data = PoseData()
    flaky = PoseSettings(data=data, backend=FlakyBackend(ReplayBackend(data), fail_first=2))
    harness, settings, _ = make(tmp_path / "a", [gen(1), check("p02_milo_a1.png"), submit("p02_milo_a1.png")], settings=flaky)
    assert start_pose_run(harness, settings, "r1", 2, "milo").status == "completed"

    down = PoseSettings(data=data, backend=FlakyBackend(ReplayBackend(data), always=True))
    harness, settings, store = make(tmp_path / "b", [gen(1), tool_call("hand_over", {"reason": "Image service is down."})], settings=down)
    result = start_pose_run(harness, settings, "r1", 2, "milo")
    assert result.stop_reason == "terminal:hand_over"
    assert "not reachable" in store.list_actions("r1")[0].result["error"]


def test_run_waits_for_approval_and_continues_later(tmp_path):
    steps = [gen(1), check("p02_milo_a1.png"), submit("p02_milo_a1.png")]
    harness, settings, store = make(tmp_path, steps, approver=None)
    result = start_pose_run(harness, settings, "r1", 2, "milo")
    assert (result.status, result.stop_reason) == ("waiting_approval", "approval:submit_result")
    pending = store.list_actions("r1", status="pending_approval")[0]
    store.decide("r1", pending.key, True, "looks good")
    assert harness.run("r1").status == "completed"


def test_interrupted_run_does_not_pay_for_the_image_twice(tmp_path):
    data = PoseData()

    class CrashAfterImage(ReplayBackend):
        calls = 0

        def generate(self, **kwargs):
            type(self).calls += 1
            super().generate(**kwargs)
            raise KeyboardInterrupt        # the process dies after the image was paid for and written

    steps = [gen(1), check("p02_milo_a1.png"), submit("p02_milo_a1.png")]
    harness, settings, store = make(tmp_path, steps, settings=PoseSettings(data=data, backend=CrashAfterImage(data)))
    with pytest.raises(KeyboardInterrupt):
        start_pose_run(harness, settings, "r1", 2, "milo")
    assert store.get_run("r1").status == "running"

    harness2 = build_harness(settings, model=ScriptedModel(steps), store=store, runs_dir=tmp_path / "runs", approver=lambda r, a: True)
    result = harness2.run("r1")
    assert result.status == "completed"
    assert CrashAfterImage.calls == 1
    assert result.cost_usd == pytest.approx(0.04)


def test_cost_cap_stops_before_an_unaffordable_image(tmp_path):
    from harness import Limits

    settings = PoseSettings(limits=Limits(max_cost_usd=0.05, max_calls_per_tool={"generate_figure": 3}))
    harness, settings, _ = make(tmp_path, [gen(1), check("p25_milo_a1.png"), gen(2, "hands rest on the sill")], settings=settings)
    result = start_pose_run(harness, settings, "r1", 25, "milo")
    assert (result.status, result.stop_reason) == ("stopped", "limit:max_cost_usd")
    assert result.cost_usd == pytest.approx(0.04)


def test_arguments_outside_the_schema_are_rejected(tmp_path):
    steps = [tool_call("check_image", {"file": "../../state.sqlite"}), tool_call("generate_figure", {"attempt": 1, "page": 9}),
             tool_call("delete_everything", {}), tool_call("hand_over", {"reason": "Nothing worked."})]
    harness, settings, store = make(tmp_path, steps)
    start_pose_run(harness, settings, "r1", 2, "milo")
    assert store.get_run("r1").invalid_calls == 3
    assert store.list_actions("r1")[0].tool == "hand_over"


def test_unknown_page_is_refused_before_anything_runs(tmp_path):
    harness, settings, _ = make(tmp_path, [])
    with pytest.raises(ValueError):
        start_pose_run(harness, settings, "r1", 99, "milo")


class _FixedAnswers:
    """A vision model that gives prepared answers, to test the mirror rule without a network."""

    name = "fixed"

    def __init__(self, *facings):
        self.facings = list(facings)

    def complete(self, messages, tools=None, **options):
        import json

        from harness.llm import ModelReply

        answer = {"facing": self.facings.pop(0), "full_body": True, "hands_ok": True, "notes": ""}
        return ModelReply(message={"role": "assistant", "content": json.dumps(answer)})


def test_mirror_rule_accepts_only_answers_that_fit_together(tmp_path):
    from PIL import Image

    from workflow.poses.checker import UNCLEAR, VisionChecker, judge

    picture = tmp_path / "figure.png"
    Image.new("RGB", (64, 64), "white").save(picture)
    measured = {"background_white": True, "touches_edge": False}

    turns = VisionChecker(_FixedAnswers("right", "left"), mirror_rule=True).observe(picture)
    assert turns["facing"] == "right" and judge("right", turns, measured) == []

    stays = VisionChecker(_FixedAnswers("viewer", "viewer"), mirror_rule=True).observe(picture)
    assert stays["facing"] == "viewer"

    repeats = VisionChecker(_FixedAnswers("left", "left"), mirror_rule=True).observe(picture)
    assert repeats["facing"] == UNCLEAR
    assert judge("left", repeats, measured) and judge("any", repeats, measured)
