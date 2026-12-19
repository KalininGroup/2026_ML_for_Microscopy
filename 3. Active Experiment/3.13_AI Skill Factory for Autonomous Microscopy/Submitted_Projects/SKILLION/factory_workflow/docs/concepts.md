# Concepts: lessons, seed splits, thumbnails

Answers to the questions left as notes during the step-by-step validation (steps 3, 14 and 17).

## 1. Lessons (step 3)

**What they are.** A lesson is one short sentence of transferable knowledge about the microscope or the method, for
example *"A height (eucentric) error shows up as defocus: an image can look out of focus because Z is wrong."* Lessons
are the factory's memory *across* iterations and across tasks: the code of a skill is rewritten every iteration, but a
lesson stays and is read again before every draft. They play the role that "reflection" and "experience" memories
play in LLM agents (Reflexion, ExpeL), with no model training.

**Where they live.** One Markdown file, [`lessons.md`](lessons.md), with one section per scope:

```
## Global              <- read for every task (instrument facts, rules)
## tem_autofocus       <- read only for this task
## eucentric_height
...
```

**Format of a line.**
```
- [seed] {L1 +0/-0} The column is a Titan 300 at 300 kV ...                       <- written by the team
- [tem_autofocus it3 train 80%] {L7 +2/-0} Contrast is minimal at Gaussian focus  <- written by Claude
- [find_particles it2 smoke 0%] {L19 +0/-2 retired} ...                           <- voted down, hidden
```
`{Lnn +up/-down}` is the lesson's id and its votes (added automatically to old lines on the first read).
The tag in brackets says where the lesson comes from: `[seed]` for the lessons the team wrote and reviewed before any
run, or `[task itN stage success%]` for a lesson Claude wrote after iteration N, with the stage and the success rate
of that iteration. So the team (and Claude) can tell validated knowledge from a guess made after a failure.

**Lifecycle.**
1. **Read** (`memory.relevant`, step 3): before every draft, the prompt receives the Global section plus the task's
   section.
2. **Written** (`memory.add`, step 15): every Claude answer starts with a `<diagnosis>` (why the worst seed failed,
   with numbers) and ends with 0 to 3 `<lesson scope="task|global">` lines, each an actionable rule "When
   <condition>, <do this> (evidence: ...)", failures included (ReasoningBank). After the evaluation the factory
   appends them to the right section with their tag. Exact and near duplicates (90 % of the shorter lesson's words
   in an existing one of the same section) are ignored.
2b. **Voted** (`memory.vote`): the answer cites the lessons it applied in `<used>L3 L12</used>`. Each cited lesson
   gets +1 if the success rate rose against the previous evaluated iteration, -1 if it fell, nothing on a tie. A
   learned lesson at down - up >= 2 is marked `retired`: kept in the file, no longer shown to Claude. `[seed]`
   lessons are voted on but never retired (ACE helpful/harmful counters; only cited lessons, so a lesson is not
   credited for merely being in the prompt).
3. **Curated** by the team: wrong or vague lessons are deleted by hand; good ones can be promoted to `[seed]` after
   expert review.

**Two modes (decision 0005).**
- Development runs read every lesson (seed + learned), so knowledge accumulates from run to run.
- Runs shown to the jury use `--seed-lessons-only`: only `[seed]` lessons are read, so the measured cost of a skill is
  not hidden by lessons learned on that same task in earlier runs.

**Isolation.** The demo and the validation runners write their lessons to a copy under `runs/`, never to
`docs/lessons.md`.

## 2. Seed splits: smoke, train, val, holdout (step 14)

A **seed** is a number given to the bench's `prepare()`: it fixes the random start state of the twin (stage
position, starting defocus, hidden misalignments). Same seed, same start; another seed, another start. The official
test uses seeds we never see, so the factory splits its seeds like a machine-learning dataset:

| split | seeds | seen by Claude? | role |
|---|---|---|---|
| **smoke** | 1, 2 | yes | cheap first test of every new draft |
| **train** | 1–5 (smoke + 3, 4, 5) | yes | the score the loop optimises |
| **val** | 101–105 | no (only pass/fail) | gate before freezing: the skill must generalise |
| **holdout** | 1000–1009 | no | measured once, after freezing, for the report only |

**Smoke** ("smoke test": does it even work?). Every new draft first plays seeds 1 and 2. If it fails one of them,
the evaluation stops there: most first drafts fail, and there is no point spending twin time (1–5 s per frame) on the
3 other seeds. **Train**: only a draft that passes both smoke seeds plays seeds 3, 4 and 5; the five results are
merged into the train success rate and mean time. The loop freezes a skill only when train success is 100 % **and**
the margin is safe: on the worst train seed, the skill must end within 70 % of the success tolerance (for example
|defocus| < 35 nm when the bench asks for 50 nm). A skill that passes at the limit fails on new seeds. If the margin is
too thin, the selector asks Claude to harden the best skill (at most 2 extra calls), then freezes the best anyway.
`python -m skillfactory run` picks the train and val seeds by the seed survey so that every start condition
(beam off the field, large error...) is among them (`--no-select-seeds` keeps the fixed lists of this table).

**Chain start.** The tasks form a chain (autofocus → eucentric height → C2 aperture → find_particles → raster_count),
and the official bench never resets the column between tasks: find_particles and raster_count start on the column the
previous task left, misaligned by `twin.randomize`. The factory reproduces it: before `prepare` of those two tasks it
calls `twin.randomize=<seed>` (all factory evaluations, not the `bench` command; `--no-chain-start` turns it off), and
the prompt carries the code of the frozen upstream skills so that Claude reuses their corrections.
tem_autofocus gets the same start (16 Dec): the bench only resets its defocus, and in a chain it inherits a
randomized column and the intensity raster_count leaves (0.695), so the beam is not visible at 200 kx. Its factory
seeds start from `twin.randomize=<seed>` plus that intensity (`LEFTOVER` in `evaluator.py`).

In the validation (step 14): a skill that does nothing stopped after the 2 smoke seeds; the example skill passed smoke
and was played on all 5 train seeds (4/5 succeeded).

**Val** protects against overfitting to the 5 train seeds: the best candidate must reach 80 % on 5 seeds it was never
tuned on before it is delivered. **Holdout** is the honest number for the jury: those 10 seeds are never used for any
decision.

## 3. Thumbnails ("vignettes", step 17)

A **thumbnail** is a reduced copy of a camera frame that the skill acquired, kept so that Claude can *see* what the
skill saw.

- **Made by the guard** (`guard.py`, `Recorder.image`): every time the skill calls `acquire_camera_image`, the guard
  keeps the frame subsampled to about 256 px (a 1024 px frame keeps one pixel in four). It keeps at most 6 per seed:
  the first two and the latest ones.
- **Saved** by the evaluator as PNG files: `runs/<run>/<task>/itNN/<stage>/seedS_frameK.png`.
- **Sent to Claude** (`feedback.images`): the last frame of up to 2 seeds, failing seeds first, attached as images to
  the repair prompt (setting `images_in_feedback = 2`). Example: an autofocus that ended out of focus shows a blurred,
  high-contrast frame; a beam off the camera shows an almost black frame.

Why so few and so small: an image costs many more tokens than numbers. The per-frame numbers (state set, ground truth,
image metrics) cover *every* frame in the feedback's frame table; the thumbnails are a visual check on top.
