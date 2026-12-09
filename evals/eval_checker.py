"""Checker evaluation: the vision model's reading of an image against the hand ratings.

Usage:  python -m evals.eval_checker [--model <openrouter id>] [--prompt v3|v2,v3] [--budget 0.50]

Every rated image is used twice, as recorded and mirrored (the mirrored truth is known),
which gives 58 cases with left and right balanced. Reported: accuracy of the observed
direction, accuracy of the final pass/fail verdict, missed faults (a faulty image passes,
the expensive error) and false alarms (a good image fails, costs one more attempt)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from harness import ToolError
from harness.llm import OpenRouterModel, load_env
from workflow.poses.agent import DEFAULT_CHECK_MODEL, ROOT
from workflow.poses.checker import VisionChecker, judge, measure
from workflow.poses.data import DATA_DIR

RESULTS = ROOT / "evals" / "results"
MIRROR = {"left": "right", "right": "left"}


class Meter:
    """Stands in for the tool context: collects what the checker books as cost."""

    def __init__(self) -> None:
        self.usd, self.prompt_tokens, self.completion_tokens = 0.0, 0, 0

    def book_cost(self, usd: float, *, prompt_tokens: int = 0, completion_tokens: int = 0, what: str = "") -> None:
        self.usd += usd
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens


def cases(tmp: Path) -> list[dict[str, Any]]:
    truth = json.loads((ROOT / "evals" / "data" / "ground_truth.json").read_text(encoding="utf-8"))
    out = []
    for entry in truth:
        source = DATA_DIR / "recordings" / entry["file"]
        hands_ok = "hands float" not in entry["note"]
        out.append({"case": entry["file"], "path": source, "expected": entry["expected_facing"], "actual": entry["actual_facing"], "hands_ok": hands_ok})
        mirrored = tmp / f"m_{Path(entry['file']).stem}.png"
        ImageOps.mirror(Image.open(source).convert("RGB")).save(mirrored)
        out.append({"case": f"{entry['file']} (mirrored)", "path": mirrored, "expected": entry["expected_facing"], "actual": MIRROR.get(entry["actual_facing"], entry["actual_facing"]), "hands_ok": hands_ok})
    return out


def evaluate(model_name: str, prompt_version: str, budget: float, tmp: Path) -> dict[str, Any]:
    checker = VisionChecker(OpenRouterModel(model_name, max_tokens=2000), prompt_version=prompt_version)
    meter, rows = Meter(), []
    for case in cases(tmp):
        if meter.usd >= budget:
            print("budget is spent, stopping early")
            break
        measured = measure(case["path"])
        truth_obs = {"facing": case["actual"], "full_body": True, "hands_ok": case["hands_ok"], "notes": ""}
        should_pass = not judge(case["expected"], truth_obs, measured)
        try:
            seen = checker.observe(case["path"], meter)
            passed, error = not judge(case["expected"], seen, measured), None
        except ToolError as exc:
            seen, passed, error = {}, False, str(exc)
        rows.append({
            "case": case["case"], "expected": case["expected"], "actual": case["actual"], "seen": seen.get("facing"),
            "facing_right": seen.get("facing") == case["actual"], "should_pass": should_pass, "passed": passed,
            "hands_seen_ok": seen.get("hands_ok"), "full_seen": seen.get("full_body"), "error": error,
        })
        mark = "ok " if rows[-1]["facing_right"] else "NO "
        print(f"{prompt_version} {mark} {case['case']:<34} truth={case['actual']:<6} seen={seen.get('facing')}")
    n = max(len(rows), 1)
    bad = [r for r in rows if not r["should_pass"]]
    good = [r for r in rows if r["should_pass"]]
    return {
        "model": model_name, "prompt": prompt_version, "cases": len(rows),
        "facing_accuracy": round(sum(r["facing_right"] for r in rows) / n, 3),
        "verdict_accuracy": round(sum(r["passed"] == r["should_pass"] for r in rows) / n, 3),
        "missed_faults": sum(r["passed"] for r in bad), "faulty_images": len(bad),
        "false_alarms": sum(not r["passed"] for r in good), "good_images": len(good),
        "errors": sum(r["error"] is not None for r in rows),
        "cost_usd": round(meter.usd, 4), "prompt_tokens": meter.prompt_tokens, "completion_tokens": meter.completion_tokens,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None)
    parser.add_argument("--prompt", default="v3", help="prompt version(s), comma separated")
    parser.add_argument("--budget", type=float, default=0.50, help="upper bound in USD per prompt version")
    args = parser.parse_args()
    load_env(ROOT / ".env")
    model = args.model or os.environ.get("HARNESS_CHECK_MODEL", DEFAULT_CHECK_MODEL)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for version in args.prompt.split(","):
            report = evaluate(model, version, args.budget, Path(tmp))
            print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
            name = model.replace("/", "_").replace(":", "_")
            (RESULTS / f"checker_{name}_{version}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
