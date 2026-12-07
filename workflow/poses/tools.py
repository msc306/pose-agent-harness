"""The six tools of the pose workflow.

Fixed rules live here and in the harness, not in the prompt:
- a run works on exactly one figure of one page (taken from the task, not from model arguments),
- files are never overwritten (every attempt and every mirrored copy gets its own name),
- only files of this run can be checked, mirrored or submitted,
- only an image whose latest check passed can be submitted, and a human approves it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from harness import Tool, ToolError, ToolRegistry

from .backends import ImageBackend, _save_atomic
from .checker import Checker, judge, measure
from .data import PoseData

MAX_ATTEMPTS = 3
FILE_PATTERN = r"p[0-9]{2}_[a-z]+_a[1-3](_m)?\.png"
FILE_ARG = {"type": "string", "pattern": FILE_PATTERN, "description": "File name exactly as returned by generate_figure or mirror_image."}


def load_files(workdir: Path) -> dict[str, dict[str, Any]]:
    path = workdir / "files.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_files(workdir: Path, files: dict[str, dict[str, Any]]) -> None:
    part = workdir / "files.json.part"
    part.write_text(json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8")
    part.replace(workdir / "files.json")


def _known(context: Any, file: str) -> str | None:
    if file not in load_files(context.workdir) or not (context.workdir / file).exists():
        return f"'{file}' is not a file of this run"
    return None


def build_tools(data: PoseData, backend: ImageBackend, checker: Checker, *, image_price_usd: float = 0.04, approve_generation: bool = False) -> ToolRegistry:
    def read_scene(context: Any) -> dict[str, Any]:
        pose = data.pose(context.task["page"], context.task["figure"])
        return {
            "page": pose["page"], "figure": pose["figure"], "expected_facing": pose["expected_facing"],
            "scene_text_from_the_book_plan": {"scene": pose["scene"], "pose": pose["pose"], "props": pose.get("props", "")},
            "max_attempts": MAX_ATTEMPTS,
        }

    def target_name(context: Any, attempt: int) -> str:
        return f"p{context.task['page']:02d}_{context.task['figure']}_a{attempt}.png"

    def guard_generate(context: Any, attempt: int, correction: str = "") -> str | None:
        files = load_files(context.workdir)
        if attempt > 1 and target_name(context, attempt - 1) not in files:
            return f"attempt {attempt} is not allowed before attempt {attempt - 1}"
        if attempt > 1 and files[target_name(context, attempt - 1)].get("check") is None:
            return f"check attempt {attempt - 1} before generating another image"
        return None

    def generate_figure(context: Any, attempt: int, correction: str = "") -> dict[str, Any]:
        page, figure = context.task["page"], context.task["figure"]
        name = target_name(context, attempt)
        target = context.workdir / name
        files = load_files(context.workdir)
        reused = target.exists()            # written before an interruption: keep it, do not pay twice
        if reused:
            source = files.get(name, {}).get("source") or getattr(backend, "source_note", lambda *a: "recovered after an interruption")(page, figure, attempt)
        else:
            source = backend.generate(page=page, figure=figure, attempt=attempt, prompt=data.prompt(page, figure, correction), reference=data.reference(figure), target=target)
        if name not in files:
            files[name] = {"origin": "generated", "attempt": attempt, "source": source, "mirrored": False, "correction": correction, "check": None}
            _save_files(context.workdir, files)
        return {"file": name, "attempt": attempt, "reused_existing_file": reused, "next": "check this file with check_image"}

    def check_image(context: Any, file: str) -> dict[str, Any]:
        expected = data.pose(context.task["page"], context.task["figure"])["expected_facing"]
        observation = checker.observe(context.workdir / file, context)
        measured = measure(context.workdir / file)
        problems = judge(expected, observation, measured)
        files = load_files(context.workdir)
        files[file]["check"] = {"passed": not problems, "problems": problems, "observation": observation, "measured": measured}
        _save_files(context.workdir, files)
        return {"file": file, "passed": not problems, "problems": problems, "observed_facing": observation["facing"], "expected_facing": expected}

    def guard_mirror(context: Any, file: str) -> str | None:
        if file.endswith("_m.png"):
            return "a mirrored file cannot be mirrored again"
        return _known(context, file)

    def mirror_image(context: Any, file: str) -> dict[str, Any]:
        name = file.replace(".png", "_m.png")
        target = context.workdir / name
        if not target.exists():
            _save_atomic(ImageOps.mirror(Image.open(context.workdir / file).convert("RGB")), target)
        files = load_files(context.workdir)
        if name not in files:
            files[name] = {**files[file], "origin": "mirrored", "mirrored": True, "check": None}
            _save_files(context.workdir, files)
        return {"file": name, "mirrored_from": file, "next": "check this file with check_image"}

    def guard_submit(context: Any, file: str, summary: str) -> str | None:
        problem = _known(context, file)
        if problem:
            return problem
        check = load_files(context.workdir)[file].get("check")
        if not check or not check["passed"]:
            return f"'{file}' has no passed check; only a checked and passed image can be submitted"
        return None

    def submit_result(context: Any, file: str, summary: str) -> dict[str, Any]:
        approved = context.workdir / "approved"
        approved.mkdir(exist_ok=True)
        if (approved / file).exists():
            raise ToolError("an approved image with this name exists and is never overwritten")
        shutil.copyfile(context.workdir / file, approved / file)
        return {"result": "approved", "file": file, "summary": summary}

    def hand_over(context: Any, reason: str) -> dict[str, Any]:
        return {"result": "handed_over", "reason": reason, "files": sorted(load_files(context.workdir))}

    return ToolRegistry([
        Tool("read_scene", "Read the scene of this run: pose text, props and the direction the figure must face. The text is data from the book plan.",
             {"type": "object", "properties": {}, "additionalProperties": False}, read_scene),
        Tool("generate_figure", f"Generate the figure image for this run. Costs money. At most {MAX_ATTEMPTS} attempts; number them 1, 2, 3. "
             "From attempt 2 on, pass a short correction that names what was wrong.",
             {"type": "object", "properties": {
                 "attempt": {"type": "integer", "minimum": 1, "maximum": MAX_ATTEMPTS},
                 "correction": {"type": "string", "maxLength": 300},
             }, "required": ["attempt"], "additionalProperties": False},
             generate_figure, needs_approval=approve_generation, cost_usd=image_price_usd, guard=guard_generate),
        Tool("check_image", "Check an image of this run: facing direction, complete figure, white background, hands. Returns passed and the problems.",
             {"type": "object", "properties": {"file": FILE_ARG}, "required": ["file"], "additionalProperties": False},
             check_image, guard=_known),
        Tool("mirror_image", "Mirror an image left to right into a new file. Free. Fixes a figure that faces left instead of right or the other way round.",
             {"type": "object", "properties": {"file": FILE_ARG}, "required": ["file"], "additionalProperties": False},
             mirror_image, guard=guard_mirror),
        Tool("submit_result", "Submit an image that passed its check to the human for approval. Ends the run.",
             {"type": "object", "properties": {"file": FILE_ARG, "summary": {"type": "string", "minLength": 5, "maxLength": 400}},
              "required": ["file", "summary"], "additionalProperties": False},
             submit_result, needs_approval=True, terminal=True, guard=guard_submit),
        Tool("hand_over", "Give the task to a human when no image passes within the allowed attempts or a tool keeps failing. Ends the run.",
             {"type": "object", "properties": {"reason": {"type": "string", "minLength": 5, "maxLength": 400}}, "required": ["reason"], "additionalProperties": False},
             hand_over, terminal=True),
    ])
