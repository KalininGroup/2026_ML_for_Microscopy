# SKILLION — Skills acquisition at scale

*Building intelligent agents that learn to master scientific instruments.* AI Skill Factory for TEM (MLM3 Hackathon, Challenge 3.13).

An LLM writes microscope procedures ("skills") for a TEM, runs them on EDMORE's digital twin, reads the result against
the twin's ground truth, repairs them and repeats. What comes out is a folder of **plain-Python skills** (AutoScript +
numpy / scipy / scikit-image) that run **without any LLM, network or twin-only call**.

```
seed survey ─► draft (LLM) ─► static check ─► smoke seeds ─► train seeds ─► selector ─┬─► repair / harden (LLM, with feedback)
                                                                                     └─► validation seeds ─► freeze ─► holdout seeds ─► compare with reference
```

## Results

> **The organisers changed the 3.13 bench on 15-17 December, without announcement**, the last change on 17 December at
> 18:46 (exact stage moves in find_particles and raster_count), after the feature freeze and a few hours before the
> deadline. Our skills were developed and validated on the version of 14 December. We report both versions and the two
> skill changes the new version required.

### Current challenge version (17 December): official bench on unseen seeds

`python -m mlm3.skills skills --seeds 5 --first-seed 5005`, MLM3_Challenges `e87da64`, EDMORE `4d8f5d6`. Seeds 5005-5009
were not used while adapting the skills. Log:
[`results/official_bench_v17dec_seeds_5005-5009_fixed.log`](results/official_bench_v17dec_seeds_5005-5009_fixed.log).

| Skill | Success | Mean time | Score |
|---|---|---|---|
| tem_autofocus | 5/5 | 75.9 s | 0.798 |
| eucentric_height | 5/5 | 44.7 s | 0.870 |
| center_c2_aperture | 5/5 | 16.9 s | 0.947 |
| find_particles | 4/5 | 118.7 s | 0.573 |
| raster_count | 5/5 | 103.8 s | 0.743 |
| **Challenge score** | | | **0.786** |

Score per skill = success rate / (1 + mean time / 300 s). Each skill runs its own prerequisites in the order
C2 aperture → eucentric height → autofocus → find / raster.

**What the new version changed for us.** With the skills as validated on 14 December, the new bench gives 0.485
(seeds 5000-5004, [`results/official_bench_v17dec_seeds_5000-5004_before_fixes.log`](results/official_bench_v17dec_seeds_5000-5004_before_fixes.log)):
autofocus, eucentric height and raster still pass 5/5, C2 and find drop to 0/5. Two changes fixed that; the factory
itself is unchanged.
- **center_c2_aperture**: the C2 task now runs with the beam on the C2 lens axis, so the centred aperture is the one
  with no beam walk. The skill targeted the old column's own walk (`TARGET_WALK = (114.4, -85.9)` px per unit
  intensity); it now targets zero. 0/5 → 5/5.
- **find_particles v4**: the check now grades positions in the frame of the start view, at the start magnification,
  and the twin's image offset depends on the magnification. The particles were found, but every position was off by
  the same 30-80 nm, beyond the 10-20 nm matching tolerance. The skill now takes a spread-beam frame of the start view
  before its prerequisites and registers its 8300x frame to it. 0/5 → 4/5, F1 0.83-0.86 on the passing seeds, with
  no correction on the evaluation side.
- **find_particles v4.1** (the delivered version, after the bench above): registration on the particle pattern itself
  (the image correlation became a fallback), and a return to the start x/y when the prerequisites moved the stage.
  Seed 5007 now passes (F1 0.85). On five more unseen seeds (5015-5019): 3/5, F1 0.83-0.95 on the passing ones; the
  two failures are near misses (F1 0.57 and 0.58) on sparse fields of 35-40 particles. Log:
  [`results/find_particles_v4.1_seeds_5015-5019.log`](results/find_particles_v4.1_seeds_5015-5019.log).

### Previous challenge version (14 December): official bench on unseen seeds

`python -m mlm3.skills skills --seeds 10 --first-seed 5000`, with the skills as validated then (before the two changes
above). Log: [`results/official_bench_v16dec_seeds_5000-5009.log`](results/official_bench_v16dec_seeds_5000-5009.log).

| Skill | Success | Mean time | Score |
|---|---|---|---|
| tem_autofocus | 10/10 | 70.7 s | 0.809 |
| eucentric_height | 9/10 | 39.9 s | 0.794 |
| center_c2_aperture | 10/10 | 20.3 s | 0.937 |
| raster_count | 10/10 | 89.6 s | 0.770 |
| find_particles | 0/10 (see below) | 115.1 s | 0 |
| **Challenge score** | | | **0.662** (0.83 over the four other tasks) |

On our own chained bench (seeds 1000-1009, `results/chained_bench_1000-1009_*.json`): C2 10/10 (0.939), eucentric
height 10/10 (0.879), autofocus 10/10 (0.783), raster 9/10 (0.654), find 0/10 raw. The eucentric failure on seed 5006
started at Z = 73 µm, beyond the ±45 µm range the skill was developed on (that version kept the height left by the
previous task).

**find_particles on that version.** Every stage move carried a hidden, accumulating error, about 1 µm by the time
`find_particles` ran, so its raw F1 was about 0 although it found the particles: the 2-D histogram of (true − found)
positions shows a single sharp peak at the offset. Shifted by that peak, the F1 on the imaged area is 0.73-0.93 on
10/10 seeds. The shift needs the ground truth, which a skill may not read, so it could only be computed on the
evaluation side. Evidence and a script that reproduces it without a twin:
[`results/find_particles_offset/`](results/find_particles_offset/README.md). The 17 December update (exact stage moves)
removed this error.

## The factory (`factory_workflow/`)

- **Seed survey.** Before any draft, the factory runs a probe on 30 seeds and labels each start condition (no beam,
  clipped beam, large or small error…). The train and validation seeds then cover every condition.
- **Draft and repair.** Claude gets the following, then answers with a diagnosis, a skill and optional lessons:
  - the task description;
  - the lessons memory (`docs/lessons.md`);
  - the kit of validated primitives (`skillfactory/skillkit.py`);
  - the history of attempts;
  - per-seed feedback: final error against the ground truth, a frame-by-frame table of image metrics next to the
    twin's hidden variables, thumbnails.
- **Static check.** A skill that imports an LLM or network client, calls `twin.*`, or skips its prerequisites is
  rejected before it uses any twin time.
- **Evaluation.** Each skill is tested on smoke seeds, then train seeds, from a chained start (the column as the
  previous tasks leave it). The selector keeps the best skill, ranked by train evidence, then the worst seed's
  margin, then speed. A skill that passes every train seed with a thin margin is "hardened" before freezing.
- **Freeze.** The best skill must pass validation seeds covering every start condition. It is then frozen into
  `factory_out/`, run on the holdout seeds 1000-1009, and compared seed by seed with the team's reference skill
  (`vs_reference.json`).
- **Supervision** (optional, no effect on the factory):
  - `watch.py` follows the run and, after every iteration, starts a read-only analyst that writes a note in
    `analyses/`;
  - `factory_guard.py` (no LLM) stops a run on wall time, a stall, no progress, two STOP recommendations from the
    analyst, or a second run on the same twin.
- **Dashboard.** `python -m skillfactory dashboard` (http://127.0.0.1:8765) shows the event bus live.

The delivered skills in `skills/` were developed with this factory (its runs, diagnoses and lessons) and finished by
hand where needed. Logged factory runs (LLM calls / wall time):

| Task | Runs | LLM calls | Wall time |
|---|---|---|---|
| tem_autofocus | 11 | 29 | ~4 h |
| eucentric_height | 4 | 8 | ~1 h 15 |
| raster_count | 2 | 14 | ~1 h |
| find_particles | 2 | 8 | ~1 h 15 |
| center_c2_aperture | 1 | 1 | ~10 min |

## Two speeds: autonomous factory, assisted fast track

The factory is built for the normal case: it learns a task on its own, run after run, and keeps what it learns (lessons,
validated kit primitives, diagnoses against the ground truth). For the extreme case, when the target itself moves, we
add a **fast track**: an expert works with an AI coding assistant (Claude Code) directly on top of the factory's
tools, the twin, its ground truth and the bench, to diagnose and patch a skill in minutes instead of a full factory run.

- **Normal speed, the factory.** It produced the drafts, the diagnoses that found the hard physics (e.g. the coma bias
  of the contrast minimum, the column's own C2 walk, the hidden stage offset), the lessons and the kit of primitives
  the delivered skills are built on. The skills were then finished by the team with the assistant, from the factory's
  diagnoses (factory runs and LLM calls in the table above). We measured how far that accumulated
  knowledge carries: with it, Claude Haiku 5.5 and Sonnet 5.5 each wrote a working C2 skill in a single LLM call.
- **Fast track, the 17 December rule change.** The organisers changed the bench on submission day. The fast track
  located both breakages on the twin and patched them in about an hour of work: C2 from 0/5 to 5/5 (one constant),
  find_particles from 0/5 to 3-4/5 (registration to the start view), challenge score from 0.485 to 0.786 on unseen
  seeds. A full factory cycle (about 1 h of twin time per task, after updating its task descriptions to the new rules)
  did not fit in the time left.
- **Supervision is read-only.** The factory's watcher (an analyst agent after every iteration) and its guard only
  observe and stop runs; they never change a skill. Every change to a delivered skill goes through the bench.

## How to run

Clone the challenge bench and the TEM twin next to this repository, at the versions our results were measured on
(the 17 December challenge version):

```sh
git clone https://github.com/Jules-Pchot/SKILLION
git clone https://github.com/christophys/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE
git -C MLM3_Challenges checkout e87da64      # 17 Dec challenge version
git -C EDMORE checkout 4d8f5d6               # TEM twin with exact stage moves (stageErrors)

python3.12 -m venv .venv && source .venv/bin/activate
pip install -r MLM3_Challenges/requirements.txt
pip install EDMORE/vendor/talos-twin/wheels/*.whl   # AutoScript client for the TEM twin
```

Start the TEM twin in its own terminal (it listens on port 7524; with 8 GB of memory, `export TEM_TWIN_WAVE_CACHE=1`
first):

```sh
cd EDMORE/vendor/talos-twin && python -m tem_twin3 --headless
```

Bench the delivered skills, from the folder that holds the three clones (no LLM; about 35 min for 5 seeds). Seeds
5005-5009 should give about 0.786, as above:

```sh
cd MLM3_Challenges && python -m mlm3.skills ../SKILLION/skills --seeds 5 --first-seed 5005
```

Run the factory (it finds `MLM3_Challenges` next to this repository; set `$MLM3` otherwise):

```sh
cd SKILLION/factory_workflow
python -m skillfactory run --task center_c2_aperture --via claude-code   # Claude Code CLI subscription
python -m skillfactory run --task center_c2_aperture --via api           # needs ANTHROPIC_API_KEY in the environment
python -m skillfactory run --task center_c2_aperture --fake --iters 3    # fake LLM + fake twin, no cost

# optional supervision, next to a run
python watch.py --run <run_id>
python factory_guard.py --run <run_id> --pid <pid of the run>
```

- Model: `FACTORY_MODEL` (default `claude-opus-5-5`). Effort: `FACTORY_EFFORT` (default `high`).
- API keys: environment variables only, never in a file.
- One twin per factory run: two runs on the same twin corrupt each other's results.

## Layout

| Path | What |
|---|---|
| `skills/` | the deliverable: one plain-Python skill per task |
| `factory_workflow/skillfactory/` | the factory (orchestrator, prompts, feedback, diagnose, selector, freezer, kit, dashboard) |
| `factory_workflow/docs/` | architecture, concepts, the lessons memory |
| `factory_workflow/candidates/` | the validated skills with their README and holdout bench (the factory's reference) |
| `results/` | bench logs behind the numbers above (both challenge versions) |

## Limits

- find_particles passes 3-4 seeds in 5 on the current version; the misses are sparse fields (see above).
- The factory reaches working drafts on its own. The delivered skills were finished with human review of its
  diagnoses.
- One twin at a time: about 1 h of factory run per task.

## Credits

EDMORE TEM digital twin and the MLM3 challenge bench (MLM3_Challenges). Built at the ML in Microscopy Hackathon 3,
EPFL, December 15-17, 2026. License: MIT.
