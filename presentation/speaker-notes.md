# Speaker notes for the presentation (10 minutes, then 5 minutes of questions)

Slides: open `index.html` in a browser and use the arrow keys. The second deck, on the whole book workflow (Option B), is `option-b.html`; its notes are in `speaker-notes-option-b.md`.

| Slide | Time | Key message |
| --- | --- | --- |
| 1 Title | 0:20 | Case 5: a small agent harness, shown on one step of my real picture-book production. |
| 2 Problem | 1:00 | Every pose is a paid image. Two kinds of fault: the figure faces the wrong way, or it is cut off or has broken hands. Until now this was done by hand in a chat, with no memory and no safeguard. |
| 3 Where it fits | 0:50 | The whole way from topic to book in eleven steps (new: step 6 "split backdrops"). The pose agent is step 4; only this step is tested and measured here. The other steps are now run by the start file `buch.py` (Option B, separate deck). |
| 4 Solution, structure | 1:10 | Harness and workflow are separate. Four roles: Haiku controls, Gemini checks, gpt-image-2 draws, a person approves. No LangChain, on purpose. |
| 5 What the harness controls | 1:00, then demo 1:30 | Six points. Demo: start a run, interrupt it, resume it, approve it. |
| 6 Data | 0:50 | 29 images rated by hand, each one also mirrored: 58 cases. The mirror test needs no labels. 13 tasks for the agent. |
| 7 Evaluation of the agent | 1:00 | Same model, same tools. The harness never approves a wrong image and never pays twice; the simple loop does both. |
| 8 Evaluation of the image check | 1:00 | Three steps, each one derived from a measurement. False alarms down from 14 to 2, no fault missed. To be honest: the same 58 cases were used for tuning and for measuring. Direction 95 %: the two cases from page 27 (direction does not matter there) count as correct; the script itself counts them as wrong and gets 91 %. |
| 9 Live run | 0:40 | Three real runs. Page 25 is a false alarm of the check, and the harness hands over to the person. |
| 10 Difficulties | 1:00 | My own labels were wrong, and the measurement showed it. Left and right is hard for vision models. |
| 11 Next steps | 0:30 | Done since the first version: a start file for the whole workflow; book 1 with 23 images checked, 21 passed, 2 false alarms accepted by hand; book 2 up to the page layout (14 double pages, 21 backdrops, 24 animals as figures of their own); figures and backdrop objects can be placed by hand in ComfyUI and rotated around three axes. Open: rate the figure images of book 2 by hand and use them as an independent test set, the gap on the live path, a paid correction pass (built, only tried without cost), the poses of book 2. Continue with Option B (link at the bottom of the slide). |

## Demo (no key, no cost)

In the repository root:

```
python run.py start --page 6 --figure lotti --model policy --checker recorded --backend replay_wrong_way --run-id demo1
python run.py show demo1
python run.py approve demo1
```

The first command shows a correction (the image is delivered mirrored on purpose) and stops at the approval. At the prompt just press Enter; the run then waits. Rehearse it once before the presentation and pick a new `--run-id`.

## Questions that may come up

- **Why no LangChain or LangGraph?** Checkpoints, safeguards and approval are the subject of the project. With LangGraph, checkpoints and interrupts would have come ready-made; the safeguards before paid actions I would have had to write myself anyway.
- **What happens after a crash?** Every tool call has a key made of its name and arguments. A finished call is answered from the checkpoint. Gap: on the live path, between ordering an image and downloading it.
- **How do you make sure changes do not make things worse?** 27 tests; the 13 tasks run without a model in seconds; saved model replies can be rated again without new calls.
- **Why is "0 wrongly approved" credible?** The safeguard sits in the code: an image that was not checked or did not pass cannot be submitted. With the recorded check, though, the zero is partly true by construction; the README says so.
- **Privacy?** No personal data, the images are my own illustrations, the key is only in `.env`, and the trace contains no image data.
- **Cost?** The controlling model costs 0.1 to 0.4 cents per run, one image 4 cents. A misread image costs more than several whole runs.
