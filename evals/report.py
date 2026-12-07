"""Prints the saved evaluation results as Markdown tables (for the README)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def mirror_consistency(rows: list[dict]) -> tuple[int, int]:
    """How often the observed direction turns round when the picture is mirrored.

    This needs no labels: a model that really sees the direction must answer the opposite for the mirrored picture."""
    opposite = {"left": "right", "right": "left"}
    seen = {row["case"]: row["seen"] for row in rows}
    originals = [case for case in seen if not case.endswith(" (mirrored)")]
    flips = sum(1 for case in originals if seen[case] in opposite and seen.get(case + " (mirrored)") == opposite[seen[case]])
    return flips, len(originals)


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
            flips, pairs = mirror_consistency(d["rows"])
            print(f"| {d['model']} | {d['prompt']} | {d['facing_accuracy']:.0%} | {flips}/{pairs} | {d['verdict_accuracy']:.0%} | {d['missed_faults']}/{d['faulty_images']} | {d['false_alarms']}/{d['good_images']} | ${d['cost_usd']:.4f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
