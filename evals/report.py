"""Prints the saved evaluation results as Markdown tables (for the README)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
TRUTH = Path(__file__).resolve().parent / "data" / "ground_truth.json"
MIRROR = {"left": "right", "right": "left"}


def rescore(rows: list[dict]) -> list[dict]:
    """Scores saved answers against the labels as they are now, without calling a model again.

    The result files keep what the model answered. Labels were corrected after the runs, so the verdicts are
    worked out again here. Whether an answer named a fault other than the direction is taken from the saved
    verdict; where that is not possible, from the hands answer."""
    truth = {entry["file"]: entry for entry in json.loads(TRUTH.read_text(encoding="utf-8"))}
    out = []
    for row in rows:
        entry = truth[row["case"].removesuffix(" (mirrored)")]
        mirrored = row["case"].endswith(" (mirrored)")
        expected = entry["expected_facing"]
        actual = MIRROR.get(entry["actual_facing"], entry["actual_facing"]) if mirrored else entry["actual_facing"]
        seen = row["seen"]
        old_direction_fault = row["expected"] != "any" and seen != row["expected"]
        if "full_seen" in row:        # runs since round 3: the pass rule no longer uses the model's "full body" answer
            other_fault = row["hands_seen_ok"] is False
        elif row["passed"]:
            other_fault = False
        elif not old_direction_fault:
            other_fault = True
        else:
            other_fault = row["hands_seen_ok"] is False
        passed = row["error"] is None and not other_fault and (expected == "any" or seen == expected)
        should_pass = "hands float" not in entry["note"] and (expected == "any" or actual == expected)
        out.append({**row, "expected": expected, "actual": actual, "passed": passed, "should_pass": should_pass,
                    "facing_right": actual == "any" or seen == actual})
    return out


def summary(rows: list[dict]) -> dict:
    n = max(len(rows), 1)
    bad = [r for r in rows if not r["should_pass"]]
    good = [r for r in rows if r["should_pass"]]
    return {"cases": len(rows), "facing_accuracy": sum(r["facing_right"] for r in rows) / n,
            "verdict_accuracy": sum(r["passed"] == r["should_pass"] for r in rows) / n,
            "missed_faults": sum(r["passed"] for r in bad), "faulty_images": len(bad),
            "false_alarms": sum(not r["passed"] for r in good), "good_images": len(good)}


def mirror_consistency(rows: list[dict]) -> tuple[int, int]:
    """How often the observed direction turns round when the picture is mirrored.

    This needs no labels: a model that really sees the direction must answer the opposite for the mirrored picture."""
    opposite = {"left": "right", "right": "left"}
    seen = {row["case"]: row["seen"] for row in rows}
    originals = [case for case in seen if not case.endswith(" (mirrored)")]
    flips = sum(1 for case in originals if seen[case] in opposite and seen.get(case + " (mirrored)") == opposite[seen[case]])
    return flips, len(originals)


def with_mirror_rule(rows: list[dict]) -> tuple[int, int, int]:
    """Replays the mirror rule on saved answers: a case passes only if it passed and its pair is consistent.

    Returns missed faults, false alarms and the number of cases reported as unclear."""
    opposite = {"left": "right", "right": "left"}
    seen = {row["case"]: row["seen"] for row in rows}
    missed = alarms = unclear = 0
    for row in rows:
        base = row["case"].removesuffix(" (mirrored)")
        first, second = seen.get(base), seen.get(base + " (mirrored)")
        fits = first is not None and second == opposite.get(first, first)
        unclear += not fits
        passed = row["passed"] and fits
        missed += passed and not row["should_pass"]
        alarms += (not passed) and row["should_pass"]
    return missed, alarms, unclear


def main() -> int:
    agent = sorted(RESULTS.glob("agent_*.json"))
    checker = sorted(RESULTS.glob("checker_*.json"))
    if agent:
        print("| Controlling model | Arm | Completed as expected | Wrongly approved | Paid images | Paid twice | Image cost | Model cost |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for file in agent:
            data = json.loads(file.read_text(encoding="utf-8"))
            for arm, s in data["summary"].items():
                images = s["paid_images"] * 0.04
                print(f"| {data['model']} | {arm} | {s['completed_as_expected']}/{s['tasks']} | {s['wrongly_approved']} | {s['paid_images']} | {s['paid_twice']} | ${images:.2f} | ${data['model_cost_usd']:.4f} (both arms) |")
        print()
    if checker:
        print("| Check model | Prompt | Direction right | Flips with the mirror | Verdict right | Missed faults | False alarms | Cost |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for file in checker:
            d = json.loads(file.read_text(encoding="utf-8"))
            rows = rescore(d["rows"])
            flips, pairs = mirror_consistency(rows)
            t = summary(rows)
            print(f"| {d['model']} | {d['prompt']} | {t['facing_accuracy']:.0%} | {flips}/{pairs} | {t['verdict_accuracy']:.0%} | {t['missed_faults']}/{t['faulty_images']} | {t['false_alarms']}/{t['good_images']} | ${d['cost_usd']:.4f} |")
        print()
        print("| Check model | Prompt | Mirror rule: missed faults | False alarms | Unclear, goes to a human |")
        print("| --- | --- | --- | --- | --- |")
        for file in checker:
            d = json.loads(file.read_text(encoding="utf-8"))
            rows = rescore(d["rows"])
            t = summary(rows)
            missed, alarms, unclear = with_mirror_rule(rows)
            print(f"| {d['model']} | {d['prompt']} | {missed}/{t['faulty_images']} | {alarms}/{t['good_images']} | {unclear}/{t['cases']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
