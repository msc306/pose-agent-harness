# Pose agent: an agent harness for multi-step tasks

**Showcase:** https://showcase.turingcollege.com/project/b9dd7b50-0e8b-47c7-8a48-2d47cab76381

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

Two things are measured separately, because they fail in different ways: the agent around the tools (1) and the image check inside one tool (2). A live run with newly generated images follows (3).

Four terms used below:

- **Stand-in (`--model policy`):** a few lines of code that call the tools in the right order instead of a model. Free, repeatable, makes no mistakes of its own.
- **Recorded check:** the image check answers from the author's hand ratings instead of asking a vision model. Used wherever only the agent is measured.
- **Practice fault:** the recordings hold no image that faces the wrong way, so for some tasks a recorded image is delivered mirrored on purpose and marked as such.
- **Simple loop:** the comparison arm. Same model, tools and prompt, but no checkpoint, no limits, no approval, no retry.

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

29 hand-rated images of the real project, each also mirrored (the mirrored truth is known): 58 cases, 33 of which should pass. Directions always mean the side of the image as the viewer sees it. A missed fault (a faulty image passes) is the expensive error; a false alarm (a good image fails) costs one more attempt.

```
python -m evals.report                  # all tables from the stored answers, no key needed
python -m evals.eval_checker            # ask the check model again on the 58 cases, needs a key
```

The check was improved in three steps and then compared with local models. Each row is the best state after that step, with `google/gemini-3.1-flash-lite` unless named otherwise:

| Step | What changed | Direction right | Verdict right | Missed faults | False alarms |
| --- | --- | --- | --- | --- | --- |
| 1 | six models compared, first prompt | 83% | 76% | 0 / 25 | 14 / 33 |
| 2 | prompt v3: a back view stays "back", "hands wrong" only for named faults | 93% | 88% | 0 / 25 | 7 / 33 |
| 3 | whether the figure is cut off is measured in code, not asked | 95% | 97% | 0 / 25 | 2 / 33 |
| 4 | same check with a local model (`qwen3.8-27b`, LM Studio, no cost, 11 s per image) | 93% | 86% | 2 / 25 | 6 / 33 |

What the steps showed:

- **Only one of six models reads the direction reliably.** The evidence needs no labels: for a mirrored picture a model must give the opposite answer. `gemini-3.1-flash-lite` did so for 26 of 29 pictures, the others (`gpt-5-mini`, `claude-sonnet-5.5`, `gemini-2.5-flash-lite`, `gpt-5-nano`, `claude-haiku-5.5`) for 7 to 19. Price is no guide: the dearest model cost eight times as much as the best one and was clearly worse.
- **The check found two wrong labels.** It disagreed with the hand ratings of all Lotti images of pages 4 and 17. The author rated them again: the model was right, the notes had named the direction from the figure's own side. The labels were corrected, the book uses the right images again, and all stored answers were scored again without calling a model.
- **Questions in one prompt influence each other.** A fourth prompt reworded only the completeness question and brought the false alarms down to 2, but it let the one image with floating hands pass, five times out of five. It stays in the code as a measured dead end; the completeness question was taken out of the prompt's verdict instead (step 3).
- **The mirror rule.** The check can ask for the picture and for its mirror image and accept the direction only if both answers fit together; otherwise the direction is "unclear" and the run goes to a person (`POSES_CHECK_MIRROR`, on by default). With the chosen model: 0 missed, 6 false alarms, 8 of 58 unclear. It makes weak models safe but useless (up to 42 of 58 unclear).
- **Local models** are an option for the direction question. `qwen3.8-27b` missed the floating hands in the picture and in its mirror image, so the mirror rule does not help there; the check model stays Gemini.

The 13 tasks of evaluation 1 with both real models (`claude-haiku-5.5` controls, `gemini-3.1-flash-lite` checks; `--checker vision`):

| Arm | Completed as expected | Wrongly approved images | Paid images | Paid twice |
| --- | --- | --- | --- | --- |
| Harness | 11 / 13 | 0 | 12 | 0 |
| Simple loop | 8 / 13 | 1 | 14 | 2 |

Both misses of the harness end with a person, not with a wrong image: once the direction of an almost frontal figure counted as unclear, and the cost-limit task hands over before its limit is reached, because it was written for the recorded ratings.

Cautions: the prompts were tuned and measured on the same 58 cases of one book (no held-out set), and the set holds exactly one image with faulty hands, so the hands question is not really measured.

### 3. Live run: real images through ComfyUI

Three runs with nothing recorded (2026-12-08/09): `claude-haiku-5.5` controls, gpt-image-2 draws through a ComfyUI workflow on the author's machine, `gemini-3.1-flash-lite` checks. Every image and every result was approved by hand; the harness waited overnight for that.

![The four generated images: page 11 Milo, page 4 Lotti, page 25 Milo attempt 1 and 2](docs/live_runs.jpg)

| Run | Wanted | Images | Check | Outcome | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| page 11, Milo | faces right | 1 | passed | approved | $0.042 | 140 s |
| page 4, Lotti | faces left | 1 | passed | approved | $0.042 | 68 s |
| page 25, Milo | back view | 2 | 1: "faces right", 2: "unclear" | handed over | $0.084 | 98 s |

Page 25 is a false alarm of the check: both images show Milo from behind with the head turned, as the scene asks, and the author rated both as usable. The harness did what it is built for: one correction, then no third paid image but a hand-over with both files. Three runs show that the live path works; they are not a measurement.

The full history (all six models, every prompt, single runs) is in [`docs/evaluation.md`](docs/evaluation.md), the traces of eight documented runs in `docs/traces/`.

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
- Known gaps in the code, found in review and left as they are:
  - On the live path a crash between ordering an image and downloading it pays for that image twice: the order number is not saved. The recorded path is covered by two crash tasks; the ComfyUI client has no test.
  - Asking for attempt 1 again with a different correction text reuses the file but books another $0.04 and uses up one of the three attempts.
  - A run that ended (limit reached, model error after the retries, reply without a tool call) is final and has to be started again; only interrupted and waiting runs continue.
  - A call that failed for good is answered from the checkpoint like a finished one, so the same call is not tried again within that run.
  - The model's message and its token count are saved in two steps, not one; a crash exactly between them loses the count of one request, not the message.
  - Dependencies are not pinned, and the commands in this file are written for Windows.

## In use: the whole book workflow (shown, not graded)

This repository is the graded project. Outside of it, the same pose agent already works as one step of the real book production. That part is shown in the presentation but is not part of the submission, because its code lives in the private production repository and is not measured the way the agent is.

- **One start file for eleven steps,** from the topic to the two print files: topic, scene plan, generate poses, check poses (this agent), backdrops, split backdrops into movable objects, edit, lay out, cover, upscale, print. `python buch.py <project>` shows the state of each step, proposes the next one and names the cost before anything is paid.
- **Agent or fixed script.** Only the pose step uses the agent loop with a model deciding the next action. The other steps are fixed scripts or graphical ComfyUI workflows, with a person approving at the hand-over points. This is on purpose: their order never changes, so a model choosing it would add cost and risk without adding anything.
- **The harness is reused unchanged.** The book workflow imports it as a library; nothing in `harness/` knows about books, and nothing was changed for this use.
- **What has run.** Book 1 (`ml-sparen-01`) went all the way to the print PDFs (30 inside pages and a cover, margins checked on the finished files). On its 23 pose images the image check passed 21 and flagged 2 for the hands; both were false alarms (these numbers come from the book's own log, not from `evals/results`). Book 2 (`ml-fahrrad-01`) has its texts, scene plan, figures, backdrops and 14 laid-out double pages; cover, upscaling and print files are still open.
- **What has not run:** a paid correction pass by the agent inside the book workflow, a task set and a comparison against a simple loop for the whole workflow, and a run by anybody other than the author.

Slides: [`presentation/index.html`](presentation/index.html) (this project) and [`presentation/option-b.html`](presentation/option-b.html) (the whole book workflow). Open them in a browser and use the arrow keys. Speaker notes: [`presentation/speaker-notes.md`](presentation/speaker-notes.md) and [`presentation/speaker-notes-option-b.md`](presentation/speaker-notes-option-b.md).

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
