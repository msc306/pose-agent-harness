"""Which model should control the agent? Runs the cheap candidates through both evaluations.

Usage:  python -m evals.compare_models [--models a,b,c] [--budget-each 0.40]

Candidates are the cheapest OpenRouter models that offer both tool calling and image input
(price list of 2026-12-07). Price alone does not decide: a model that mirrors the wrong
image or misreads the direction costs a paid image each time."""

from __future__ import annotations

import argparse
import subprocess
import sys

CANDIDATES = ["z-ai/glm-5.3-flash", "google/gemini-2.5-flash-lite", "openai/gpt-5-nano", "anthropic/claude-haiku-5.5"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(CANDIDATES))
    parser.add_argument("--budget-each", type=float, default=0.40, help="USD per model, split over both evaluations")
    args = parser.parse_args()
    half = str(round(args.budget_each / 2, 3))
    for model in args.models.split(","):
        print(f"\n=== {model} ===", flush=True)
        subprocess.run([sys.executable, "-m", "evals.eval_checker", "--model", model, "--prompt", "v2", "--budget", half], check=False)
        subprocess.run([sys.executable, "-m", "evals.eval_agent", "--model", model, "--budget", half], check=False)
    print("\nResults are in evals/results/. Summarise them with: python -m evals.report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
