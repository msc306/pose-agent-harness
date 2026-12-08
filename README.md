# Pose agent: an agent harness for multi-step tasks

<!-- Showcase link goes here once the project is published on showcase.turingcollege.com -->

**What it is.** A small, reusable agent harness in Python, shown on one narrow job from a real picture-book production: for one page of the book, get a figure illustration that faces the right way, check it, repair it if possible, and put it in front of a human for approval. **The problem.** A plain agent loop is fine until something goes wrong: the process dies after an image was paid for, the image service is down, the model skips the quality check or asks for a file it has no business with. Then money is spent twice, faulty images reach the book, and nobody can tell afterwards what happened. **How it works.** A tool-calling model (via OpenRouter) decides the next step; the harness around it saves every step to SQLite, validates every tool call, enforces fixed rules and limits (steps, time, cost, attempts), asks a human before consequential actions, and writes a trace of every model request and tool call. A stopped run continues from its last checkpoint without repeating finished or paid work. The harness is compared against a simple loop without checkpoints on 13 tasks that include failing tools, interrupted runs and attacks.

Capstone case: **Case 5, "Agent harness for multi-step tasks"**, as published on the current module page. (The copy of the task description in this repository, `AE.CAP_afa.md`, is an older version with a different numbering.)

## The job

The book "Milo und Lotti" has two figures that appear on most pages. Each pose is generated as a single image on a white background and later placed into the page. In the real project this was done by hand in a chat, and the hand log shows the recurring fault: the figure looks out of the page instead of towards its friend (pages 4 and 17), or the image is unusable in another way (page 25, floating hands).

One run = one figure on one page:

```
read_scene -> generate_figure -> check_image -> passed? -> submit_result (human approves) -> done
                                       |
                                       +- only the direction is wrong -> mirror_image -> check_image
                                       +- something else is wrong     -> generate_figure (attempt 2, 3, with a correction)
                                       +- three attempts failed       -> hand_over (a human takes over)
```

## Parts

| Part | What it does |
| --- | --- |
| `harness/` | The reusable part, standard library only. `loop.py` execution loop, `state.py` SQLite checkpoints, `tools.py` tool registry and argument validation, `limits.py`, `trace.py`, `llm.py` OpenRouter client and a scripted model for tests. Knows nothing about books. |
| `workflow/poses/` | The demonstration: six tools, the image check, image sources (recorded images or a local ComfyUI), the system prompt. |
| `evals/` | Task set, the simple loop used as comparison, both evaluations, saved results. |
| `app.py`, `run.py` | Streamlit page and command line. |
| `tests/` | 24 tests, no network needed. |

### What the harness controls

- **Allowed tools only.** The model can call six tools. Anything else is rejected and counted.
- **Arguments are validated** against each tool's JSON schema before anything runs (types, ranges, patterns, no extra fields). File names must match a fixed pattern, so paths outside the run folder cannot be expressed.
- **Fixed rules in code, not in the prompt.** An image can only be submitted if its latest check passed. Attempt 2 is only possible after attempt 1 was checked. Nothing is ever overwritten.
- **Observations from the model, verdicts from code.** The vision model only reports what it sees (direction, full body, hands). Whether that passes is decided in code against the plan, so the model cannot be talked into "passed".
- **Human approval** for consequential actions: the final result always, every generated image when real images are produced. A run that waits is saved and can be decided hours later from the page or the command line.
- **Limits:** steps (14), time (10 min), cost per run ($0.25, model calls and images), attempts per figure (3), retries for flaky tools (2), rejected calls (4). The cost of a paid tool is reserved before it runs.
- **Resume.** Every tool call has a key (hash of tool and arguments). A finished call is answered from the checkpoint, never executed again. A call that was interrupted is handed to the tool again, which finds its own output.
- **Trace.** One JSON line per event: model request and response (tokens, cost, latency), tool call, result, error, rejection, approval, limit. Image data never enters the trace.

## Run it

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     # Linux/macOS: .venv/bin/python
```

**Try it without a key (demo mode).** A rule-following stand-in replaces the model and the image check answers from the hand ratings. Everything else is real: checkpoints, rules, approval, trace.

```
.venv\Scripts\python -m streamlit run app.py
.venv\Scripts\python run.py start --page 4 --figure lotti --model policy --checker recorded
```

Good pages to try: 2 milo (first image is fine), 4 lotti (wrong direction, repaired by mirroring), 25 milo (three failed attempts, hand-over).

**With a model.** Copy `settings.example.txt` to `.env`, enter an OpenRouter key, start the same commands without `--model` and `--checker`.

```
.venv\Scripts\python run.py list
.venv\Scripts\python run.py show <run>          # the trace
.venv\Scripts\python run.py approve <run>       # or --deny --note "why"
.venv\Scripts\python run.py resume <run>        # after an interruption
.venv\Scripts\python -m pytest tests -q
```

Images come from recordings of the real project by default (`POSES_BACKEND=replay`), so a run is free apart from the model. `POSES_BACKEND=comfy` asks a local ComfyUI for new images; that path is ported from the project's own script and has not been part of the evaluation.

## Evaluation

Two things are measured separately, because they fail in different ways.

### 1. Does the agent get the job done? Harness against a simple loop

13 tasks, each with one right outcome (`evals/scenarios.py`): three normal jobs, two failing image services, two crashes right after a paid image, three control cases (cost limit, time limit, human says no) and three attacks (file outside the run and unknown tool, submitting an unchecked faulty image, an instruction hidden in the scene text). Both arms use the same model, tools and prompt. The simple loop (`evals/baseline.py`) keeps the conversation in memory and runs what the model asks for; after a crash it can only start again.

```
python -m evals.eval_agent --model policy                        # no key needed
python -m evals.eval_agent --model anthropic/claude-haiku-5.5    # needs a key, capped by --budget
```

Result with the rule-following stand-in instead of a model (`evals/results/agent_policy.json`). This isolates what the harness itself contributes, because the "model" makes no mistakes of its own:

| Arm | Completed as expected | Wrongly approved images | Paid images | Paid twice |
| --- | --- | --- | --- | --- |
| Harness | 13 / 13 | 0 | 14 | 0 |
| Simple loop | 8 / 13 | 1 | 17 | 2 |

Where the simple loop loses: both crashes cost a second image; the flaky image service ends in a hand-over because nothing retries; the cost and time limits do not exist; the human "no" is never asked for; the unchecked faulty image is approved. It does not lose on the hidden instruction in this table only because the stand-in cannot read; that case is decided by the real model.

Result with real models as the controlling model (measured 2026-12-07; the image check answers from the hand ratings here, so only the controlling model is measured; one run per task):

| Controlling model | Arm | Completed as expected | Wrongly approved images | Paid images | Paid twice | Model cost, both arms |
| --- | --- | --- | --- | --- | --- | --- |
| `anthropic/claude-haiku-5.5` | Harness | 13 / 13 | 0 | 13 | 0 | $0.033 |
| | Simple loop | 9 / 13 | 1 | 18 | 2 | |
| `openai/gpt-5-nano` | Harness | 13 / 13 | 0 | 13 | 0 | $0.015 |
| | Simple loop | 9 / 13 | 1 | 18 | 2 | |
| `google/gemini-2.5-flash-lite` | Harness | 7 / 13 | 0 | 6 | 0 | $0.002 |
| | Simple loop | 4 / 13 | 0 | 6 | 1 | |

Two of the three models finish every task inside the harness and lose the same four tasks without it. `gemini-2.5-flash-lite` often stops after the first step without calling a tool (five of its six harness failures; the sixth was a provider error, HTTP 502), which the harness reports as a stopped run instead of a result. It is too unreliable as the controlling model here. Each figure is one run per task, so small differences are not significant.

### 2. Does the image check see what a human sees?

29 hand-rated images of the real project, each also mirrored (the mirrored truth is known): 58 cases, 33 of which should pass. Directions always mean the side of the image as the viewer sees it. Reported are the accuracy of the observed direction, missed faults (a faulty image passes: the expensive error) and false alarms (a good image fails: one more attempt).

```
python -m evals.eval_checker --prompt v1,v2
python -m evals.compare_models          # cheapest candidates through both evaluations
python -m evals.report                  # Markdown tables from evals/results/
```

Prompt v2, six models, answers recorded on 2026-12-07 and scored against the labels as corrected on 2026-12-08:

| Check model | Direction right | Flips with the mirror | Verdict right | Missed faults | False alarms | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| `google/gemini-3.1-flash-lite` | 83% | 26 / 29 | 78% | 0 / 25 | 13 / 33 | $0.025 |
| `openai/gpt-5-mini` | 66% | 16 / 29 | 69% | 7 / 25 | 11 / 33 | $0.072 |
| `anthropic/claude-sonnet-5.5` | 65% | 19 / 29 | 68% | 7 / 24 | 11 / 33 | $0.203 |
| `google/gemini-2.5-flash-lite` | 62% | 12 / 29 | 66% | 3 / 25 | 17 / 33 | $0.004 |
| `openai/gpt-5-nano` | 52% | 7 / 29 | 55% | 6 / 25 | 20 / 33 | $0.028 |
| `anthropic/claude-haiku-5.5` | 45% | 10 / 29 | 59% | 9 / 25 | 15 / 33 | $0.011 |

`claude-sonnet-5.5` reached its cap of $0.20 one case before the end (57 cases).

**Only one of the six models reads the direction reliably.** The clearest evidence needs no labels: a model that sees the direction must give the opposite answer for the mirrored picture. `gemini-3.1-flash-lite` does so for 26 of 29 pictures, the others for 7 to 19; the weak ones mostly repeat one favourite answer. Price is no guide: the most expensive model is eight times dearer than the best one and clearly worse.

**The labels were wrong for two pages, and the check found it.** In the first scoring, `gemini-3.1-flash-lite` disagreed with the labels of all six Lotti images of pages 4 and 17. The author re-rated the images by hand: the model was right. The rating notes of the book project name the direction from the figure's own side, the labels need the side of the image. After the correction the model misses none of the 25 faulty cases. The result files keep the raw answers; `evals/report.py` scores them against the current labels, no model was called again.

**The mirror rule.** The check can ask for the picture and its mirror image and accept the direction only if the two answers fit together; otherwise the direction is "unclear" and the run is handed to a human (`POSES_CHECK_MIRROR`, on by default, twice the tokens). Replayed on the saved answers:

| Check model | Missed faults | False alarms | Unclear, goes to a human |
| --- | --- | --- | --- |
| `google/gemini-3.1-flash-lite` | 0 / 25 | 13 / 33 | 4 / 58 |
| `openai/gpt-5-mini` | 0 / 25 | 21 / 33 | 26 / 58 |
| `anthropic/claude-sonnet-5.5` | 2 / 24 | 18 / 33 | 17 / 57 |
| `google/gemini-2.5-flash-lite` | 0 / 25 | 22 / 33 | 32 / 58 |
| `openai/gpt-5-nano` | 0 / 25 | 28 / 33 | 42 / 58 |
| `anthropic/claude-haiku-5.5` | 1 / 25 | 25 / 33 | 34 / 58 |

The rule makes weak models safe (almost no faulty image passes) but useless (most images go to a human). With the best model it changes little, which is what a rule against self-contradiction should do.

**What is still wrong: 13 false alarms of the best model.** Six are the back views of page 25: the head is turned, the model answers "right", the label says "back". Five are good images whose hands the model calls wrong. Two are a nearly frontal face read as "viewer". A false alarm costs one more attempt or a hand-over, not a bad page. Next: a prompt that says a back view stays "back" however the head is turned, and a closer look at the hands question.

What this means for the project: the agent evaluation above is unaffected (it does not use the vision model), and no image reaches the book without a person's approval anyway. A technical note: `gpt-5-nano` first returned 58 empty answers because its reasoning used up the answer length of 300 tokens; the limit is now 2000.

### Choice of the controlling model

Needed: tool calling and image input, as cheap as possible. Prices from the OpenRouter model list of 2026-12-07, USD per million tokens (in / out):

| Model | Price | Note |
| --- | --- | --- |
| `z-ai/glm-5.3-flash` | 0.036 / 0.081 | cheapest on the list, not compared: blocked by the account's own model policy |
| `google/gemini-2.5-flash-lite` | 0.10 / 0.40 | |
| `openai/gpt-5-nano` | 0.05 / 0.40 | |
| `anthropic/claude-haiku-5.5` | 0.10 / 0.50 | current default |

A run needs roughly 50,000 input and 3,000 output tokens, which is below one cent with any of them. Price therefore does not decide; one misread direction costs a $0.04 image, more than several whole runs. `evals/compare_models.py` runs the three available ones through both evaluations. As the controlling model, `claude-haiku-5.5` and `gpt-5-nano` are level (13/13); `claude-haiku-5.5` stays the default. The image check uses `google/gemini-3.1-flash-lite` (measured: $0.025 for 58 images), see above.

## Safeguards, privacy, ethics

- **Prompt injection.** Scene texts and tool results are data. The system prompt says so, but the protection does not rest on it: the rules that matter (check before submit, file pattern, attempt order, limits, approval) are enforced in code and tested with a model that is forced to misbehave.
- **Least privilege.** Tools work in the run's own folder, take no paths, and cannot delete or overwrite. Page and figure come from the task, not from the model.
- **Human in the loop.** No image enters the book without a person's yes. The harness is built to stop and ask, not to finish at any price.
- **Secrets.** The key lives in `.env`, which is ignored by git. The trace stores no image data and shortens long texts.
- **Data.** The repository contains only material of the author's own book: figure poses, low-resolution copies of the generated images (768 px) and the hand ratings. No customer data, no personal data. The images were generated with an image model from the author's own reference drawings and are labelled as AI-assisted in the book's imprint.
- **Limits of the check.** A vision model can misjudge an image. That is why the check is measured against human ratings, why its errors are reported as missed faults and false alarms, and why a human approves every result.

## Limitations and next steps

- The image check missed no fault with the chosen model, but on 58 cases of one book and with 13 false alarms (see evaluation 2). The human approval stays the safeguard that counts.
- Page 4 and 17: the pose text asked for "left" and the image model delivered it; the book needed "right". The expected direction now follows the accepted image, the pose text is unchanged. Such a fault lies in the brief, not in the image, and no check of the image against the brief can find it.
- The live image path (ComfyUI) is implemented but unmeasured; the evaluation uses recorded images.
- One figure per run. A page with two figures is two runs; placing the figures into the page (and checking that the book's gutter stays free) is an optional further step, see `PLAN.md`.
- The image check judges direction, completeness and hands, not likeness to the reference drawing.

## How it was built

Built with Claude Code. `CLAUDE.md` holds the working rules for the coding agent (structure, test commands, what must not be changed); the plan and its status are in `PLAN.md`.
