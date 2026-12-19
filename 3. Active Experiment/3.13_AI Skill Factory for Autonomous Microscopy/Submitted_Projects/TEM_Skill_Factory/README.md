# TEM skill factory (MLM3 Challenge 3.13)

An LLM (Claude Opus 5.5, via the Anthropic API) writes **microscope skills**: small Python files that run a procedure on a TEM through Thermo Fisher's AutoScript API. A digital twin of the microscope tests every skill, and the LLM repairs it until it works. The skills themselves contain no LLM: they
are plain Python that could run on a real instrument.

This is a learning project from a hackathon (MLM3). It is work in progress: 4 of the 5 tasks work fairly well on 100 random seeds and `find_particles` is not solved. The goal is to learn how such a factory works and to end with a clean, documented repo; clear, explainable steps matter more than squeezing out points.

How it works, in short:

```
            LESSONS from earlier runs
                       │ Claude reads them first
                       ▼
 experiments  →  write the skill  →  test on practice seeds  →  repair ─┐
 (may read the                                                          │
  true answers)            ▲────────────────────────────────────────────┘
                       │ passes every practice seed
                       ▼
             exam on new seeds → skill saved, new LESSONS written
```

The skill itself never sees the lessons or the true answers: it is plain Python that only talks to the microscope.

## How to run it

**Setup.** The challenge's bench (`mlm3`) is already included, in `third_party/mlm3_challenges/`. It is the
**old version of 2026-12-11** (commit `7043f1d` of [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges),
Apache 2.0, copied unchanged), the one all results below were made with. The challenge was updated on 2026-12-17
(same start per seed, exact stage moves for the particle tasks, and more); that update is **not** used here.

The digital twin is not included: it comes from [EDMORE](https://github.com/ben-mengz/EDMORE) (with the
AutoScript client), whose twin has its own terms. Clone it **next to this repo**; the results were made with
EDMORE commit `82263a1` (2026-12-11).

```bash
mkdir tem && cd tem
git clone https://github.com/the-zava/tem-skill-factory
git clone https://github.com/ben-mengz/EDMORE
git -C EDMORE checkout 82263a1          # the twin version used for the results
cd tem-skill-factory && python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt ../EDMORE/vendor/talos-twin/wheels/*.whl
playwright install chromium             # the twin's page runs in a headless browser
# the twin, in its own terminal (with the same .venv active):
cd ../EDMORE/vendor/talos-twin && python -m tem_twin3 --headless
```
(If EDMORE is elsewhere, set the variable `EDMORE` to its folder.)

**API key.** Put it once in the file `~/.anthropic_key` (one line, outside the repo):
`echo "sk-ant-..." > ~/.anthropic_key`, or set the variable `ANTHROPIC_API_KEY`. Never put a key in a file of
the repo.

The factory talks to Claude Opus 5.5 at effort "medium" by default (`--model`, `--effort` to change). Aperture,
height and autofocus were made at effort "low", raster_count at "medium".

How the folder is organized:

```
tem-skill-factory/
├── factory/              the factory: factory.py, runner, recorder, viewer, seed picker
│   ├── guides/           instructions pasted into Claude's prompt
│   ├── plans/            optional experiment plans per task (written by us)
│   └── probes/           our own early hand-written experiments (a record)
├── generated_skills/     the product: the skills (plain Python) + 2 bookkeeping files
│   └── _attempts/        experiments, attempts, logs, pictures of runs (not in git)
├── results/              jury-style checks: scores and printouts
├── third_party/
│   └── mlm3_challenges/  the challenge's bench, old version 2026-12-11 (Apache 2.0)
├── requirements.txt
└── LICENSE
```

How to write a skill (here the one that solved raster_count):

```bash
python factory/factory.py --tasks raster_count --redo --start jury --probe 6 --pictures 5 \
    --auto-seeds 40 --scan-first 500 --max-train 6 --max-iters 5 \
    --val-seeds 1800 1801 1802 1803 1804 1805 1806 1807 1808 1809 --val-threshold 0.8
```

What happens when you run it:

1. **Practice seeds** (~10 min of twin time, no Claude): it scans seeds 500-539 and picks the hard ones, plus up to
   2 seeds where the last version of a skill failed. This is done at the start of every run; to skip it, list the
   seeds yourself with `--train-seeds` (e.g. the last pick, `525 515 522 503 505 509`).
2. **For each task:** Claude may run experiments, writes the skill, the factory tests it on the practice seeds and
   sends back the results, Claude repairs it, until it passes them all (or the tries run out).
3. **Exam** on the `--val-seeds`: use **new** numbers for every run, never practice or earlier exam seeds.
4. **At the end:** the skill is saved in `generated_skills/` if it passed the exam, and Claude writes lessons.
   Everything else (experiments, attempts, logs, pictures) goes to `generated_skills/_attempts/`.

What the options mean:

| Option | Meaning |
|---|---|
| `--tasks raster_count` | which task(s) to write a skill for |
| `--redo` | write it again even if a solved skill exists (the old one stays unless the new one passes) |
| `--start jury` | start each test like the jury's bench (only the aperture step before it); default: after our solved aperture, height and focus skills |
| `--probe 6` | Claude may run up to 6 experiments |
| `--pictures 5` | up to 5 pictures per message to Claude |
| `--auto-seeds 40 --scan-first 500` | **practice seeds**: scan seeds 500-539 and pick the hard ones automatically (or give them yourself with `--train-seeds 525 515 ...`) |
| `--max-train 6` | at most 6 practice seeds |
| `--max-iters 5` | at most 5 tries at the skill |
| `--val-seeds 1800 ... 1809` | **exam seeds**: any numbers you like, as long as they are not practice seeds |
| `--val-threshold 0.8` | pass rate needed on the exam (default 0.67) |

All options: `python factory/factory.py --help`. A task with a plan in `plans/` gets it
automatically (`--no-plans` switches it off).

Other tools:

```bash
# look at what each experiment / attempt did, picture by picture (also while a run is going)
python factory/viewer.py --task raster_count  # -> generated_skills/_attempts/viewer_raster_count.html

# score the finished skills like the jury does (no LLM, no factory), on any seeds you choose: here 7000-7099.
# It writes result.json into the folder, so use a copy of the skills
# (raster_count.py uses eucentric_height.py from the same folder, so copy both).
python factory/bench.py <copy of generated_skills> --seeds 100 --first-seed 7000

# read the results of all factory runs, worst first
python factory/failure_report.py
```

## How the factory works

**Experiments and skill tests.** Claude never runs anything itself: it only writes Python files, and the factory
runs them on the twin. Each of Claude's answers is one of two kinds, and Claude chooses which:

| | Experiment | Skill |
|---|---|---|
| What it is | a small program to *learn* how the microscope behaves (`def experiment(microscope, truth, params)`) | the program to *deliver* (`def run(microscope, ...)`) |
| May read the true answers? | yes, through `truth()` | no (the factory rejects it) |
| Run by | `probe_runner.py`, on 2 practice seeds (a seed that just failed first) | `runner.py`, on all practice seeds, then the exam seeds |
| How many | at most `--probe N` per task; Claude may also use none | until it passes, at most `--max-iters` tries |
| Delivered? | never | yes, if it passes the exam |

**What Claude gets back, and when it sees pictures.** Every experiment and every skill test is recorded
(`recorder.py`): each setting, stage move and camera picture. Then the factory sends Claude:

| After | Printout | True answers | Pictures |
|---|---|---|---|
| an experiment | yes | its program printed them itself | yes |
| a skill test on practice seeds that failed | yes | yes, per seed | yes, failing seeds first |
| a skill test on exam seeds that failed | yes | **no** | yes, failing seeds first |
| a skill that passes everything | (nothing: the task is done) | | no |

Pictures: at most `--pictures` per message (default 8), from at most 2 seeds. The program can choose which ones by
printing `SHOW: 2, 5` (picture numbers in the order taken); otherwise they are spread over the run. Each picture
comes with a label (size, exposure, zoom, focus, intensity, stage position, pixel size, brightness, noise). After
about 12 MB of pictures (~45) a task gets no more, because the whole conversation is resent on every call. The
viewer marks the pictures Claude got (`viewer.py --claude-only` shows only those).

In detail:

```
 US: rules, guides, clean test setup       LESSONS (Claude's notebook, shared by all tasks)
                 │                                   │
                 ▼                                   ▼
   ┌──────────────── FACTORY (factory.py) ─────────────────────┐
   │ 0. picks ONE shared set of PRACTICE seeds for all tasks:  │
   │    extremes of every task + earlier failures             │
   │    (seedpick.py, no Claude)                               │
   │ 1. asks Claude via the API: "write a skill for task X"    │
   │    (+ the confirmed lessons for X right next to the task) │
   │ 1b. probe mode: Claude may first send EXPERIMENTS; they   │
   │    run on the twin and may read the true values;          │
   │    Claude gets the printout AND SEES up to 8 of the       │
   │    pictures they took; Claude notes FACT lines            │
   │ 2. checks the file (no twin.*, no auto functions, no LLM) │
   │ 3. runs it on the PRACTICE seeds ──► twin (runner.py,     │
   │    chain mode: clean reset, then the solved skills of the │
   │    earlier steps really run on the same seed); every step │
   │    and picture is recorded (recorder.py)                  │
   │ 4. failed? → Claude gets the results + the true answers   │
   │    + some pictures → repairs → back to 2 (max 5-6 tries)  │
   │ 5. passed? → EXAM SEEDS (new, never used for practice):   │
   │    if it fails, Claude gets pass/fail, the printout and   │
   │    some pictures, NOT the true answers → repairs          │
   │ 6. ≥ 67 % of the exam seeds passed → skill saved;         │
   │    Claude writes lessons                                  │
   └───────────────────────────────────────────────────────────┘
                 │
                 ▼
     generated_skills/  ← the product: plain Python files, no LLM inside
                 │
                 ▼
     JURY: runs them in its own order on unseen seeds → score
     (we imitate that with the jury-style check)
```

"≥ 67 % of the exam seeds" (`--val-threshold 0.67`): with 5 exam seeds, as in our runs, that means at least 4 of 5. All solved skills so far passed 5 of 5.

Main pieces (in `factory/`):

| File | Role |
|---|---|
| `factory.py` | the loop above; logs Claude calls, tokens and twin time to `generated_skills/factory_log.json` |
| `runner.py` | runs one skill on one seed in its own process. Chain mode: clean reset, then the SOLVED skills of the earlier steps really run on the same seed in real-world order (aperture → height → autofocus), then the task; a run whose setup step failed is not counted |
| `probe_runner.py` | runs one experiment (probe mode) the same way, and restores the twin afterwards |
| `recorder.py` | a see-through wrapper around the microscope (idea from my hackathon teammates' `guard.py`): writes down every setting, call and picture of an experiment or skill, with the microscope state at each picture, into `_attempts/frames/<run>_seed<n>/`. Changes nothing, blocks nothing; not part of the delivered skill |
| `viewer.py` | builds one HTML page per task from the logs and the recordings: for each experiment / skill attempt and seed, the setup before it, every step and picture in order (the pictures Claude saw are marked "sent to Claude"), the printout, and for find_particles a stage map of the true and the returned positions. No twin, no LLM |
| `seedpick.py` | scans seeds and picks practice seeds that cover the extremes of the start conditions, plus earlier failures (see below) |
| `failure_report.py` | table of every run: worst first (FAIL / CLOSE to the limit / SLOW) |
| `plans/<task>.md` | optional experiment plan written by people for one task: a method and experiments worth doing, no results |
| `guides/` | guides the factory pastes into Claude's instructions: `autoscript-api`, `write-microscope-skill`, `write-experiment`, `lessons` |
| `probes/` | our own hand-written experiments (how we learned the twin's quirks; kept as a record, may need small path changes to run), and `twin_status.py` |

`generated_skills/` holds the skills plus two small bookkeeping files: `factory_state.json` (which tasks are solved;
the factory skips them unless `--redo`) and `factory_log.json` (Claude calls, tokens and twin time of the **last**
run only; the full costs are in the cost table).

### Why a real-world order would be better (imho) ?

A microscopist would probably work in a fixed order: **C2 aperture → eucentric height → focus → the actual work** (find or count particles). Each step needs the one before: focus cannot be reached if the height is far off, and particles cannot be found in a blurred picture.

The jury's bench does not work like that: it tests each task on its own, starting from whatever the previous task left behind. So every skill has to make sure of the earlier steps itself (raster_count, for example, fixes the height before counting), and that costs twin time on every run. In a real session each preparation step would be done **once**: one session = one seed, all steps in order, and a step judged only if the steps before it worked. 
The particle tasks would then start from a properly prepared microscope, and would be both more reliable and faster.

The factory already builds the setup skills that way (chain mode), but we have no score for a whole ordered session.

## Results 

### Jury-style checks (the challenge's own bench, complete runs only)

These use the challenge's own bench (`python -m mlm3.skills`) unchanged, on seeds the factory never used, with no LLM. For each task, then each seed, the bench does three steps:
1. `prepare`: loads the sample, moves the stage to a random spot (from the seed) and sets the task's puzzle (a focus error, new hidden misalignments such as height error and aperture offset, or the region to count);
2. `run`: runs the skill (only this step is timed);
3. `check`: grades the result against the twin's true answer.
Nothing else is reset between runs: stage height, intensity, beam shifts, the C2 aperture and (except for autofocus) the focus stay as the previous skill left them, as on a real microscope. Score per task = success rate / (1 + mean time / 300 s).

**100 seeds per task, current skills, 2026-12-17.**
Run in the bench's default order (the jury's order is not known; this is what its bench does unless told otherwise): autofocus → height → aperture → find_particles → raster_count, all seeds of one task before the next.
Scores as the bench wrote them in `results/` (raster_count was checked on its own, on seeds 10000-10099, after one aperture run, because its current version came later; the others on seeds 7000-7099).

| Task (in the order they ran) | What the skill does | Passed | Mean time | Score | Notes |
|---|---|---|---|---|---|
| `tem_autofocus` | focus the objective lens | 93/100 | 62.3 s | 0.770 | the 7 failures are spots with almost no contrast (nothing to focus on), all after ~4 h of twin uptime |
| `eucentric_height` | put the sample at the stage's tilt axis | 100/100 | 40.7 s | 0.881 | |
| `center_c2_aperture` | centre the C2 condenser aperture | 88/100 | 25.0 s | 0.812 | it steers to a fixed calibrated target, which seems to drift after hours (our guess) |
| `find_particles` | find particles of a given size and shape | no skill | | 0 | not solved (see below) |
| `raster_count` | count the particles in a region | 93/100 | 65.2 s | 0.764 | the 7 failures missed the 15 % limit by a little (+15.5 % to +28 %, 6 of them overcounts). The time is probably too high: in another check (seeds 5000-5009) the same skill did the same steps in 44-52 s, so the twin was likely slower during this one |

Raw results: `results/`.

### How the particle tasks stand

- **`raster_count`** runs the solved `eucentric_height.py` first (its own tilt method as a fallback if `eucentric_height.py` does not exist), then measures the particle density on clean film and multiplies it by the region's area.
- **`find_particles`** is not solved: detection works, but the camera does not look exactly where the stage says (a hidden shift of up to ~1 µm, see "What we learned").

## Practice seeds

A seed is a whole session: one number fixes the hidden start of every task (how far aperture, height and focus are
off, which patch of the sample is in view, which particles to look for). So the factory picks **one set of practice
seeds** at the start, shared by all tasks (`seedpick.py`, no LLM, ~11 min):

- it scans seeds 500-539 and takes the fewest seeds that cover the **extremes** of each task's start values
  (largest/smallest aperture offset, height error and defocus; fewest/most particles; each find_particles size and
  shape), at most 6;
- plus at most 2 seeds where the **latest version of a skill failed or came close** to its pass line.

The exam always uses **new** seeds, never practice ones. Last pick: 525, 515, 522, 503, 505, 509 (+ 1302, 1303);
the picks and reasons are saved in `generated_skills/_attempts/seedpick_session.json`. Extremes are not always the
hardest (a height error close to 0 was one of the trickiest seeds), so covering many at once pays off.

## What the experiments found

Experiments (see "How the factory works") may read the twin's true values, so Claude can check whether a signal
really follows what it wants to measure (guide: `guides/write-experiment.md`). It writes what it learned as `FACT:`
lines during a task (`_attempts/probe_facts_<task>.md`); at the end of a task the useful ones become lessons
(`guides/lessons.md`), CONFIRMED only if the task was solved. Claude also sees pictures since 2026-12-16: before
that it once spent five experiments deciding the particles were "invisible", while the recorded pictures showed
them clearly.

Main findings, per task:

- **tem_autofocus:** the start picture at 190 kx is almost dark and its contrast does not change with focus.
  Squeezing the beam a bit (intensity 0.35-0.4) and exposing longer gives a clean contrast minimum at focus.
- **eucentric_height:** tilting measures the height only when the picture is strongly out of focus (about 30 µm),
  otherwise the repeats disagree ("junk"). With the focus knob at +30 or -30 µm one of the two always works. The
  stage stops 10-30 % short on negative tilts, so the read-back angles must be used.
- **center_c2_aperture:** a partly squeezed beam's disc moves when the intensity changes, linearly with the aperture
  offset plus a fixed "walk". One experiment re-measured the walk when the old number from the lessons was wrong.
- **raster_count:** the gold particles are tiny (3-21 nm, ~60 per µm²) and show best at -5 µm defocus and ~59 kx.
  Run 1's first skill replaced its count with a fixed density taken from the true answers; we stopped that run.
  Run 2 overcounted on seeds that needed big height corrections. Run 3 found the main trap below; counting the
  density on clean film and scaling it to the region works around it.
- **find_particles:** at -3 to -5 µm defocus, intensity 0.3 and 1 s exposure the particles are clearly visible
  and **detection works**, but the **positions do not match** the truth. The picture is also turned against the
  stage by an angle that is not a multiple of 90° (mirrored, ~276°).

**The main trap: the camera does not look exactly where the stage says.** The view is shifted by up to ~1 µm,
differently per seed and per run; in one picture all 67 detected particles matched true ones after one shift.
Claude linked the shift to a hidden misalignment value; our teammates see a hidden stage error that adds up over
moves. Nothing a skill can read shows it (shifts and tilts read 0, and focus, intensity or magnification changes do
not reveal it). For counting it hardly matters; for find_particles (positions within 10-35 nm) it is decisive.

## What still comes from us

Even with no task-specific text, the factory does not start from nothing. We built the toolbox around it:

- the **API cheat sheet** (correct microscope commands, checked by us on the twin),
- the **skill-writing rules** and the **experiment-writing guide** ("measure the noise first", "change one thing
  at a time", "check the signal against the true values"),
- **facts we measured** with our own probes (or read in the twin's source): for any task in
  `guides/autoscript-api.md`, for one task in its plan (`plans/`); the lessons file holds only what the factory
  learned itself,
- the **runner** (clean, real-world starts) and the **seed picking**.

These are general: they help with any task. An experiment plan (`plans/`), by contrast, is specific to one task.
How the current skills were made (all through the API, in the chain-mode run):

| Skill | Task-specific help from us | Experiments Claude ran | Seed picking |
|---|---|---|---|
| C2 aperture | none | 1 | yes (shared set) |
| eucentric height | our probe facts (`plans/eucentric_height.md`) | 0 (it followed the lessons and facts) | yes (shared set) |
| autofocus | none | 0 (it followed the lessons) | yes (shared set) |
| raster_count (solved in run 3) | plan with our stitching method (raster with ~20 % overlap, capped phase correlation), "count from the images", step 0 (fix height and focus), eyes -> code, noise-based detection, zoom signs, and experiment directions (start state, count stability, why some seeds overcount, alignment check) | run 3: 6 | yes (shared set) |
| find_particles (in progress) | plan with our detection method (background subtraction, two-sided noise threshold, limited hole filling, labelling, splitting touching particles, rough size/shape sorting), a zoom-in-until-stable rule with concrete signs (1-2 px blobs → zoom in; oversized blob → hole or film edge?), step 0 (check/fix height and focus), "look at the pictures, then put each decision into code", the order of experiments (picture → stage link first, then truth check with a tolerance, detection sweep with contrast vs noise, holes, tiling), and one UNCONFIRMED visibility finding from run 3 (seeds 525/515 only) | run 3: 5 (stopped) | yes (shared set) |

Part of what the skills rely on comes from the lessons, and some of those were written by the factory in earlier
runs that still used our hand-written hints (since removed). So this is "experiments +
lessons + our facts", not "from scratch".

**Our guides and experiment plans were written by non-experts.** The experiments in `plans/` are *our suggestions*
(from documentation, trial and error on the twin, and what went wrong in earlier runs), not an expert's protocol:
Claude may follow them, change them or skip them. A TEM expert would do better: suggest the right experiments and
standard routines microscopists use (for example the alignment checks), name the few numbers that really matter
for each task and give typical values. The factory would then need fewer experiments and Claude calls. Experiments would still be needed for the twin's own quirks
(things a real-microscope expert cannot know in advance), but the expert could say *what* to check.

## What we learned (the twin's traps)

- **Thin films are invisible in focus.** The sample is a thin carbon film: near focus it shows almost no pattern,
  so image comparisons follow noise. The height measurement needs a strongly defocused image.
- **The lowest magnification is too noisy** for measuring image shifts (pictures wobble by 20-40 px without any
  move).
- **Too dark at high magnification.** With a wide beam at 190000x the camera sees ~4 counts per pixel. The first
  autofocus skill only worked because an earlier program had left the beam bright. Probe mode found this by
  itself.
- **A built-in beam walk.** Changing the intensity moves the beam sideways even with a perfectly centred C2
  aperture; it must be measured and subtracted. We found it with three probes; probe mode later found it alone.
- **The bench does not reset everything.** Stage Z, intensity, shifts and the C2 aperture stay as the previous
  skill left them, so every skill must set the knobs it needs and restore them. Stage Z carrying over made
  height errors up to ~70 µm possible, and one jury-style check failed on that until we practised it.
- **Measure the noise first, and know when a measurement is junk.** Every hard problem above was solved by first
  finding out when a measurement can be trusted.
- **The answer must come from the images.** Experiments may read the true answers; a skill must not reuse them.
  The first raster_count skill turned the true particle density into a fixed answer, which "passed" on the
  practice sample. Both particle plans now say so explicitly, and a pass that looks too good (the same count on
  every seed) is worth checking by hand.
- **The camera may not look where the stage says.** A hidden misalignment shifts the field of view by up to ~1 µm,
  different for every seed, while all readable deflectors show 0 (found by Claude in raster_count run 3, two
  seeds; not yet checked by us). Likely the "offset issue" my teammates also saw, and likely the reason find_particles failed.
  Probably on purpose: real microscopes have such offsets and are aligned or calibrated against them.
- **Particles are faint in focus.** Like the thin film, small particles show little contrast in a perfectly
  focused picture; which zoom, exposure or defocus makes them visible has to be measured against the truth.
