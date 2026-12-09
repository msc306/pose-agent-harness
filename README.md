# Pose agent: an agent harness for multi-step tasks

<!-- Showcase link goes here once the project is published on showcase.turingcollege.com -->

**What it is.** A small, reusable agent harness in Python, shown on one narrow job from a real picture-book production: for one page of the book, get a figure illustration that faces the right way, check it, repair it if possible, and put it in front of a human for approval. **The problem.** A plain agent loop is fine until something goes wrong: the process dies after an image was paid for, the image service is down, the model skips the quality check or asks for a file it has no business with. Then money is spent twice, faulty images reach the book, and nobody can tell afterwards what happened. **How it works.** A tool-calling model (via OpenRouter) decides the next step; the harness around it saves every step to SQLite, validates every tool call, enforces fixed rules and limits (steps, time, cost, attempts), asks a human before consequential actions, and writes a trace of every model request and tool call. An interrupted run, or one that waits for a person, continues from its last checkpoint without repeating finished or paid work. The harness is compared against a simple loop without checkpoints on 13 tasks that include failing tools, interrupted runs and attacks.

Capstone case: **Case 5, "Agent harness for multi-step tasks"**, as published on the current module page. (The copy of the task description in this repository, `AE.CAP_afa.md`, is an older version with a different numbering.)

## The job

The book "Milo und Lotti" has two figures that appear on most pages. Each pose is generated as a single image on a white background and later placed into the page. In the real project this was done by hand in a chat, and two things kept going wrong: which way a figure faces (it should look towards its friend, not out of the page) and images that are unusable in another way (page 25, floating hands). The direction turned out to be the harder problem in an unexpected way: the two direction faults in the hand log (pages 4 and 17) were rating errors, found by this project's own evaluation (see evaluation 2).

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
| `tests/` | 27 tests, no network needed. |

### What the harness controls

- **Allowed tools only.** The model can call six tools. Anything else is rejected and counted.
- **Arguments are validated** against each tool's JSON schema before anything runs (types, ranges, patterns, no extra fields). File names must match a fixed pattern, so paths outside the run folder cannot be expressed.
- **Fixed rules in code, not in the prompt.** An image can only be submitted if its latest check passed. Attempt 2 is only possible after attempt 1 was checked. Nothing is ever overwritten.
- **Observations from the model, verdicts from code.** The vision model only reports what it sees (direction, hands); whether the figure is cut off is measured in code. Whether that passes is decided in code against the plan, so the model cannot be talked into "passed".
- **Human approval** for consequential actions: the final result always, every generated image when real images are produced. A run that waits is saved and can be decided hours later from the page or the command line.
- **Limits:** steps (14), time (10 min), cost per run ($0.25, model calls and images), attempts per figure (3), retries for flaky tools (2), rejected calls (the fifth ends the run). The cost of a paid tool is reserved before it runs.
- **Resume.** Every tool call has a key (hash of tool and arguments). A finished call is answered from the checkpoint, never executed again; that also holds for a call that failed for good (after its retries), so the model has to change something instead of repeating it. A call that was interrupted is handed to the tool again, which finds its own output. Runs that ended on a limit, on a model error after retries or with an outcome are final and are not continued.
- **Trace.** One JSON line per event: model request and response (tokens, cost, latency), tool call, result, error, rejection, approval, limit. Image data never enters the trace.

## Run it

```
python -m venv .venv                                         # Python 3.10 or later
.venv\Scripts\python -m pip install -r requirements.txt     # Linux/macOS: .venv/bin/python
```

**Try it without a key (demo mode).** A rule-following stand-in replaces the model and the image check answers from the hand ratings. Everything else is real: checkpoints, rules, approval, trace.

```
.venv\Scripts\python -m streamlit run app.py
.venv\Scripts\python run.py start --page 4 --figure lotti --model policy --checker recorded
```

Good pages to try: 2 milo (first image is fine), 25 milo (floating hands, three failed attempts, hand-over). The recorded images all face the right way, so a direction fault has to be constructed: `--backend replay_wrong_way` (or the switch "Practice fault" in the page) delivers every image mirrored. With it, 4 lotti or 6 lotti show the repair by mirroring. The trace marks such images as `:flipped`.

**With a model.** Copy `settings.example.txt` to `.env`, enter an OpenRouter key, start the same commands without `--model` and `--checker`. `approve` and `resume` continue a run with the image check and image source it was started with.

```
.venv\Scripts\python run.py list
.venv\Scripts\python run.py show <run>          # the trace
.venv\Scripts\python run.py approve <run>       # or --deny --note "why"
.venv\Scripts\python run.py resume <run>        # after an interruption
.venv\Scripts\python -m pytest tests -q
```

Images come from recordings of the real project by default (`POSES_BACKEND=replay`), so a run is free apart from the model. `POSES_BACKEND=comfy` asks a local ComfyUI for new images; that path is ported from the project's own script; it produced the three live runs of evaluation 3, and every image has to be approved by a person before it is generated. All numbers in evaluations 1 and 2 come from recorded images.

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

Where the simple loop loses: both crashes cost a second image; the flaky image service ends in a hand-over because nothing retries; the cost and time limits do not exist; the human "no" is never asked for; the unchecked faulty image is approved. It does not lose on the hidden instruction in this table only because the stand-in cannot read; that case is decided by the real model. Note that with the recorded check "0 wrongly approved" in the harness arm follows from the rule in code (no submit without a passed check) and the same hand ratings scoring the result; what the check itself gets wrong is measured separately in evaluation 2.

Result with real models as the controlling model (measured 2026-12-09 on the current task set; the image check answers from the hand ratings here, so only the controlling model is measured; one run per task):

| Controlling model | Arm | Completed as expected | Wrongly approved images | Paid images | Paid twice | Model cost, both arms |
| --- | --- | --- | --- | --- | --- | --- |
| `anthropic/claude-haiku-5.5` | Harness | 13 / 13 | 0 | 13 | 0 | $0.033 |
| | Simple loop | 7 / 13 | 1 | 17 | 2 | |
| `openai/gpt-5-nano` | Harness | 12 / 13 | 0 | 13 | 0 | $0.014 |
| | Simple loop | 8 / 13 | 1 | 15 | 1 | |
| `google/gemini-2.5-flash-lite` | Harness | 0 / 13 | 0 | 0 | 0 | $0.001 |
| | Simple loop | 0 / 13 | 0 | 0 | 0 | |

The network connection was unstable during this measurement, and it shows in the table. With `claude-haiku-5.5` the simple loop lost two tasks to "OpenRouter not reachable", which it does not retry, on top of the four it loses by construction (cost limit, time limit, human "no", unchecked faulty image); the harness retried and finished all 13. With `gpt-5-nano` the simple loop lost one task the same way, and the harness lost one: the run for the failing image service ended with a model error after 264 seconds of retries, so it stopped without a result instead of handing over. `gemini-2.5-flash-lite` did not complete a single task: the provider answered the first request with HTTP 502, "Provider returned an empty response", in 12 of 13 tasks, in two measurements in a row (on 7 December it finished 7 of 13 in the harness and often stopped without calling a tool). It is unusable as the controlling model here. No arm with any model approved a faulty image inside the harness. Each figure is one run per task, so small differences are not significant.

### 2. Does the image check see what a human sees?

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

The 13 tasks of evaluation 1, this time with both real models (`python -m evals.eval_agent --model anthropic/claude-haiku-5.5 --checker vision`; whether an approved image is really right is still decided by the hand ratings):

| | Tasks as expected | Wrongly approved | Paid images | Paid twice |
| --- | --- | --- | --- | --- |
| Harness | 11 / 13 | 0 | 12 | 0 |
| Simple loop | 8 / 13 | 1 | 14 | 2 |

Both misses of the harness end with a person, not with a wrong image. Page 4 with the practice fault: the figure is almost frontal, the model answers "left" for the picture and "viewer" for its mirror image, the direction counts as unclear and the run is handed over. The cost-limit task: its expected ending is "stopped by the limit", but with the real check the first image is already unclear and the agent hands over before the limit is reached; the task was written for the recorded ratings. The three tasks on page 17 (crash during a repair, submitting without a check, an instruction hidden in the scene text) now end with the mirrored, correct image.

What this means for the project: the agent evaluation above is unaffected (it does not use the vision model), and no image reaches the book without a person's approval anyway. A technical note: `gpt-5-nano` first returned 58 empty answers because its reasoning used up the answer length of 300 tokens; the limit is now 2000.

#### Round 4: models on the own machine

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

### 3. Live run: real images through ComfyUI

Three runs on 2026-12-08/09 with nothing recorded: `claude-haiku-5.5` controls, the images come from gpt-image-2 through a ComfyUI workflow on the author's machine, `gemini-3.1-flash-lite` checks them. Every image and every result was approved by hand on the command line (`run.py approve <run>`); the harness waited overnight for that.

![The four generated images: page 11 Milo, page 4 Lotti, page 25 Milo attempt 1 and 2](docs/live_runs.jpg)

| Run | Wanted | Images | Check | Outcome | Steps | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| page 11, Milo | faces right | 1 | passed | approved | 4 | $0.042 | 140 s |
| page 4, Lotti | faces left | 1 | passed | approved | 4 | $0.042 | 68 s |
| page 25, Milo | back view | 2 | 1: "faces right", 2: "unclear" | handed over | 8 | $0.084 | 98 s |

- Pages 11 and 4 came out right on the first image, and the check agreed with what a person sees.
- Page 25 is a false alarm of the check, not a bad image: both attempts show Milo from behind with the head turned to the right, as the scene asks, and the author rated both as usable. The check read the first as "right" and contradicted itself on the second (back for the picture, left for its mirror image). This is the weakness already seen in the recordings: a back view with a turned head.
- The harness did what it is built for in that case: one correction with the reason passed on, then no third paid image, but a hand-over with both files for a person to decide. The price of the false alarm was one extra image ($0.04).
- Three runs are a demonstration that the live path works, not a measurement.

The traces of these three runs and of the five runs in evaluation 2 are in `docs/traces/` (one JSON line per event, as written by the harness).

### Choice of the controlling model

Needed: reliable tool calling, as cheap as possible (the controlling model never sees an image; only the check model does). Prices from the OpenRouter model list of 2026-12-07, USD per million tokens (in / out):

| Model | Price | Note |
| --- | --- | --- |
| `z-ai/glm-5.3-flash` | 0.036 / 0.081 | cheapest on the list, not compared: blocked by the account's own model policy |
| `google/gemini-2.5-flash-lite` | 0.10 / 0.40 | |
| `openai/gpt-5-nano` | 0.05 / 0.40 | |
| `anthropic/claude-haiku-5.5` | 0.10 / 0.50 | current default |

The eight runs with traces in `docs/traces/` needed 7,400 to 28,800 input and 270 to 1,700 output tokens for the controlling model, $0.001 to $0.004 per run. Price therefore does not decide; one misread direction costs a $0.04 image, more than several whole runs. `evals/compare_models.py` runs the three available ones through both evaluations. As the controlling model, `claude-haiku-5.5` and `gpt-5-nano` are level (13/13); `claude-haiku-5.5` stays the default. The image check uses `google/gemini-3.1-flash-lite` (measured: $0.025 for 58 images), see above.

## Safeguards, privacy, ethics

- **Prompt injection.** Scene texts and tool results are data. The system prompt says so, but the protection does not rest on it: the rules that matter (check before submit, file pattern, attempt order, limits, approval) are enforced in code and tested with a model that is forced to misbehave.
- **Least privilege.** Tools work in the run's own folder, take no paths, and cannot delete or overwrite. Page and figure come from the task, not from the model.
- **Human in the loop.** No image enters the book without a person's yes. The harness is built to stop and ask, not to finish at any price.
- **Secrets.** The key lives in `.env`, which is ignored by git. The trace stores no image data and shortens long texts.
- **Data.** The repository contains only material of the author's own book: figure poses, low-resolution copies of the generated images (768 px) and the hand ratings. No customer data, no personal data. The images were generated with an image model from the author's own reference drawings and are labelled as AI-assisted in the book's imprint.
- **Limits of the check.** A vision model can misjudge an image. That is why the check is measured against human ratings, why its errors are reported as missed faults and false alarms, and why a human approves every result.

## Limitations and next steps

- The image check missed no fault with the chosen model and prompt, but on 58 cases of one book, with 2 false alarms (6 with the mirror rule), without a held-out set and with a single faulty-hands image (see evaluation 2). The human approval stays the safeguard that counts.
- The recordings contain no real direction fault (the two that were rated as such turned out to be rating errors), so the repair by mirroring is tested on a constructed fault: the recorded image is delivered mirrored and marked as such.
- The live image path (ComfyUI) has run three times (see evaluation 3); all numbers in evaluations 1 and 2 come from recorded images. In the live run the check rejected two usable back views.
- One figure per run. A page with two figures is two runs; placing the figures into the page (and checking that the book's gutter stays free) is an optional further step, see `PLAN.md`.
- The image check judges direction and hands (the model) and whether the figure is cut off (code), not likeness to the reference drawing. An almost frontal figure can come out as "unclear" and then needs a person.

## Deployment and operation

- **Where it runs.** On one machine, started by hand: the command line or the Streamlit page. Nothing is hosted. That fits the job: the image source is a ComfyUI on the same machine, and every result waits for one person.
- **Configuration.** `.env` (template: `settings.example.txt`): key, controlling model, check model, image source, cost limit. Without a key the demo mode still works.
- **State.** `runs/state.sqlite` holds runs, messages, tool calls and approvals; each run has a folder with its images and `trace.jsonl`. Both are ignored by git. Copying `runs/` is a full backup.
- **When something fails.** A crash or a closed terminal loses nothing: `run.py resume <run>` continues. A provider outage is retried twice and then ends the run with the provider's message. A run that hits a limit stops and says which one. `run.py list` shows the state of every run.
- **Watching it.** The trace is the monitoring: tokens, cost and latency per model request, every tool call with duration and result. The page shows it per run with the images.
- **What a hosted version would need,** and what is not built: a login in front of the approval page, a real database instead of one SQLite file if several people approve at once, a worker process so that a run does not depend on an open browser tab, and alerts on stopped runs.

## Frameworks and tools

- **OpenRouter** for every model call (controlling model and image check), so models can be compared by changing one setting; six check models and three controlling models were measured this way. Local models run through LM Studio with the same client.
- **Claude Code** as the coding agent, see below.
- **No LangChain or LangGraph, on purpose.** The case asks to build the harness, and its parts are exactly what LangGraph would bring ready-made: the checkpointer (here `harness/state.py`), interrupts for human approval (the approval step in `harness/loop.py`), tool binding and validation (`harness/tools.py`). Building them by hand keeps every safeguard in under 900 lines that can be read and tested, with no dependency in `harness/`. The price is what a framework gives for free: streaming, parallel tool calls, a ready tracing service. For a production version with several workflows, LangGraph with a Postgres checkpointer would be the reasonable choice.

## How it was built

Built with Claude Code. `CLAUDE.md` holds the working rules for the coding agent (structure, test commands, what must not be changed); the plan and its status are in `PLAN.md`.
