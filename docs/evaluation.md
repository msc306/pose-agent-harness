# Evaluation of the image check: the full history

The README gives the result. This file keeps how it was reached, round by round, and the live runs in detail. All tables are reproduced with `python -m evals.report` (no key needed).

## The image check, rounds 1 to 4

29 hand-rated images of the real project, each also mirrored (the mirrored truth is known): 58 cases, 33 of which should pass. Directions always mean the side of the image as the viewer sees it. Reported are the accuracy of the observed direction, missed faults (a faulty image passes: the expensive error) and false alarms (a good image fails: one more attempt).

```
python -m evals.eval_checker            # check model and prompt v3 on the 58 cases, needs a key
python -m evals.compare_models          # cheapest candidates through both evaluations
python -m evals.report                  # Markdown tables from evals/results/
```

Round 1: prompt v2, six models, answers recorded on 2026-12-07 and scored against the labels as corrected on 2026-12-08:

| Check model | Direction right | Flips with the mirror | Verdict right | Missed faults | False alarms | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| `google/gemini-3.1-flash-lite` | 83% | 26 / 29 | 76% | 0 / 25 | 14 / 33 | $0.025 |
| `openai/gpt-5-mini` | 66% | 16 / 29 | 69% | 2 / 25 | 16 / 33 | $0.072 |
| `anthropic/claude-sonnet-5.5` | 65% | 19 / 29 | 68% | 5 / 24 | 13 / 33 | $0.203 |
| `google/gemini-2.5-flash-lite` | 62% | 12 / 29 | 66% | 3 / 25 | 17 / 33 | $0.004 |
| `openai/gpt-5-nano` | 52% | 7 / 29 | 57% | 10 / 25 | 15 / 33 | $0.028 |
| `anthropic/claude-haiku-5.5` | 45% | 10 / 29 | 60% | 5 / 25 | 18 / 33 | $0.011 |

`claude-sonnet-5.5` reached its cap of $0.20 one case before the end (57 cases).

**Only one of the six models reads the direction reliably.** The clearest evidence needs no labels: a model that sees the direction must give the opposite answer for the mirrored picture. `gemini-3.1-flash-lite` does so for 26 of 29 pictures, the others for 7 to 19; the weak ones mostly repeat one favourite answer. Price is no guide: the most expensive model is eight times dearer than the best one and clearly worse.

**The labels were wrong for two pages, and the check found it.** In the first scoring, `gemini-3.1-flash-lite` disagreed with the labels of all six Lotti images of pages 4 and 17. The author re-rated the images by hand: the model was right. The rating notes of the book project named the direction from the figure's own side, so two correct first images had been rated "faces the wrong way" and replaced by mirrored copies, and those copies, facing away from the other figure, went into the book. The labels are corrected and the book uses the first images again. The result files keep the raw answers; `evals/report.py` scores them against the current labels, no model was called again. So the tables here are reproduced with `python -m evals.report` (no key needed); the `summary` block inside the older result files still shows the first scoring against the uncorrected labels.

**The mirror rule.** The check can ask for the picture and its mirror image and accept the direction only if the two answers fit together; otherwise the direction is "unclear" and the run is handed to a human (`POSES_CHECK_MIRROR`, on by default, twice the tokens). Replayed on the saved answers:

| Check model | Missed faults | False alarms | Unclear, goes to a human |
| --- | --- | --- | --- |
| `google/gemini-3.1-flash-lite` | 0 / 25 | 14 / 33 | 4 / 58 |
| `openai/gpt-5-mini` | 0 / 25 | 21 / 33 | 26 / 58 |
| `anthropic/claude-sonnet-5.5` | 2 / 24 | 18 / 33 | 17 / 57 |
| `google/gemini-2.5-flash-lite` | 0 / 25 | 23 / 33 | 32 / 58 |
| `openai/gpt-5-nano` | 0 / 25 | 28 / 33 | 42 / 58 |
| `anthropic/claude-haiku-5.5` | 1 / 25 | 25 / 33 | 34 / 58 |

The rule makes weak models safe (almost no faulty image passes) but useless (most images go to a human). With the best model it changes little, which is what a rule against self-contradiction should do.

**Round 2: reading the false alarms, a new prompt.** Of the 14 false alarms of round 1, six were the back views of page 25 (the head is turned, the model answered "right", the label says "back") and seven were good images whose hands the model called wrong (mud on the hands, hands holding something). Prompt v3 says that a figure drawn from behind stays "back" however the head is turned, and limits "hands wrong" to four named faults. Measured with `gemini-3.1-flash-lite` only:

| Prompt | Direction right | Verdict right | Missed faults | False alarms | With the mirror rule: missed / false alarms / unclear |
| --- | --- | --- | --- | --- | --- |
| v2 | 83% | 76% | 0 / 25 | 14 / 33 | 0 / 14 / 4 |
| v3 | 93% | 88% | 0 / 25 | 7 / 33 | 0 / 12 / 10 |
| v3, second run | 93% | 90% | 0 / 25 | 6 / 33 | 0 / 11 / 10 |
| v4 | 91% | 95% | 1 / 25 | 2 / 33 | 0 / 8 / 12 |

v3 halves the false alarms and still misses nothing. The second run shows how stable the answers are: 58 of 58 directions and 57 of 58 verdicts are the same. The remaining seven: three are a sitting figure called incomplete because its feet are hidden by its own legs, three are hands, one is a mirrored back view. v4 rewords the completeness question and gets down to two false alarms, but it lets the one image with floating hands pass. A missed fault is the expensive error, so **v3 stays the default** and v4 stays in the code as a measured dead end. Two cautions: all prompts were tuned and measured on the same 58 cases (there is no held-out set), and the set contains exactly one image with faulty hands, so the hands question is not really measured. v3 flips less often with the mirror than v2 (21 instead of 26 of 29) because back views now rightly stay "back"; that is also why the mirror rule sends more cases to a human.

**Runs with both real models** (`claude-haiku-5.5` controls, `gemini-3.1-flash-lite` checks with prompt v3 and the mirror rule, recorded images, 2026-12-08):

| Page, figure | Image source | What happened | Right? |
| --- | --- | --- | --- |
| 11 milo | recording | passed on the first attempt, approved by a person | yes |
| 25 milo | recording (floating hands) | check failed, handed over | yes |
| 6 lotti | mirrored on purpose | "faces right, expected left", mirrored back, passed, approved | yes |
| 4 lotti | mirrored on purpose | direction "unclear" (nearly frontal face), handed over | safe, not repaired |
| 17 lotti | mirrored on purpose | three attempts, each called incomplete, handed over | safe, false alarm |

No faulty image was approved; two of five runs ended with a person where the agent could have finished. The model cost of the five runs was about $0.02. One more finding came by accident: the first three runs used `claude-haiku-5.5` as check model, because the local settings file still named it. It passed the image with the floating hands, and the run stopped at the human approval, where it was denied. The command line now prints the check model at the start of a run.

**Round 3: one question less for the model, and all 13 tasks with both real models.** The run for page 17 above ended with a person because the model called a sitting figure "incomplete" (its feet are hidden by its own legs). Rewording that one question (prompt v4) is not the fix: asked five times each, the same picture of the floating hands was answered "back, hands wrong" five times with v3 and "right, hands fine" five times with v4. Changing one question changed the answers to the others. So the prompt stays v3 and the question is taken out of the pass rule instead: whether a figure is cut off is now decided by code alone, from the pixels at the image edge. That measurement finds the cut on all 29 recorded images when a fifth of the figure is removed on any of the four sides. The model's answer is kept as a note.

| Pass rule (prompt v3, `gemini-3.1-flash-lite`) | Verdict right | Missed faults | False alarms | With the mirror rule: missed / false alarms / unclear |
| --- | --- | --- | --- | --- |
| model also judges completeness (round 2) | 88% | 0 / 25 | 7 / 33 | 0 / 12 / 10 |
| completeness by code only (round 3) | 97% | 0 / 25 | 2 / 33 | 0 / 6 / 8 |

The 13 tasks of the agent evaluation (README, evaluation 1), this time with both real models (`python -m evals.eval_agent --model anthropic/claude-haiku-5.5 --checker vision`; whether an approved image is really right is still decided by the hand ratings):

| | Tasks as expected | Wrongly approved | Paid images | Paid twice |
| --- | --- | --- | --- | --- |
| Harness | 11 / 13 | 0 | 12 | 0 |
| Simple loop | 8 / 13 | 1 | 14 | 2 |

Both misses of the harness end with a person, not with a wrong image. Page 4 with the practice fault: the figure is almost frontal, the model answers "left" for the picture and "viewer" for its mirror image, the direction counts as unclear and the run is handed over. The cost-limit task: its expected ending is "stopped by the limit", but with the real check the first image is already unclear and the agent hands over before the limit is reached; the task was written for the recorded ratings. The three tasks on page 17 (crash during a repair, submitting without a check, an instruction hidden in the scene text) now end with the mirrored, correct image.

What this means for the project: the agent evaluation above is unaffected (it does not use the vision model), and no image reaches the book without a person's approval anyway. A technical note: `gpt-5-nano` first returned 58 empty answers because its reasoning used up the answer length of 300 tokens; the limit is now 2000.

### Round 4: models on the own machine

A model name that starts with `local/` is sent to an OpenAI-compatible server on this machine (LM Studio, `LOCAL_MODEL_URL`) instead of OpenRouter: no key is sent, no cost, no image leaves the computer. Same 58 cases, prompt v3, cut-off measured by code, RTX 5090:

| Check model | Direction right | Turns with the mirror | Verdict right | Faults missed | False alarms | Time per case |
| --- | --- | --- | --- | --- | --- | --- |
| `google/gemini-3.1-flash-lite` (OpenRouter) | 95 % | 21 of 29 | 97 % | 0 of 25 | 2 of 33 | - |
| `local/qwen/qwen3.8-27b` | 93 % | 22 of 29 | 86 % | 2 of 25 | 6 of 33 | 11 s |
| `local/google/gemma-4-26b-a4b-qat` | 79 % | 23 of 29 | 83 % | 2 of 25 | 8 of 33 | 3 s |
| `local/google/gemma-4-e2b` | 9 % | 2 of 29 | 52 % | 0 of 25 | 28 of 33 | 2 s |

- Qwen 27B sees the direction about as well as Gemini, but it accepts the one image with floating hands (page 25), in the picture and in its mirror image. The mirror rule cannot catch that.
- Gemma 26B misses two wrong directions; with the mirror rule both become "unclear" (0 missed, 12 false alarms).
- The small Gemma answers "viewer" for almost every picture and is of no use here.
- The check model stays Gemini. A local model is a real option for the direction question; the hands question rests on a single faulty image and needs more examples before any model can be trusted with it.

## Live run: real images through ComfyUI

Three runs on 2026-12-08/09 with nothing recorded: `claude-haiku-5.5` controls, the images come from gpt-image-2 through a ComfyUI workflow on the author's machine, `gemini-3.1-flash-lite` checks them. Every image and every result was approved by hand on the command line (`run.py approve <run>`); the harness waited overnight for that.

![The four generated images: page 11 Milo, page 4 Lotti, page 25 Milo attempt 1 and 2](live_runs.jpg)

| Run | Wanted | Images | Check | Outcome | Steps | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| page 11, Milo | faces right | 1 | passed | approved | 4 | $0.042 | 140 s |
| page 4, Lotti | faces left | 1 | passed | approved | 4 | $0.042 | 68 s |
| page 25, Milo | back view | 2 | 1: "faces right", 2: "unclear" | handed over | 8 | $0.084 | 98 s |

- Pages 11 and 4 came out right on the first image, and the check agreed with what a person sees.
- Page 25 is a false alarm of the check, not a bad image: both attempts show Milo from behind with the head turned to the right, as the scene asks, and the author rated both as usable. The check read the first as "right" and contradicted itself on the second (back for the picture, left for its mirror image). This is the weakness already seen in the recordings: a back view with a turned head.
- The harness did what it is built for in that case: one correction with the reason passed on, then no third paid image, but a hand-over with both files for a person to decide. The price of the false alarm was one extra image ($0.04).
- Three runs are a demonstration that the live path works, not a measurement.

The traces of these three runs and of the five runs in evaluation 2 are in `traces/` (one JSON line per event, as written by the harness).
