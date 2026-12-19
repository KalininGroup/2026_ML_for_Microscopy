# 3.13 AI Skill Factory

An LLM writes microscope-operation functions (skills), a digital twin scores them, and the LLM rewrites them from the results. We submit this "factory" and the skills it made.

## What is where
```
3.13_skill-factory/
├─ README.md          entry point (this file): layout, rules, current state
├─ docs/              reading material (personal notes, in Japanese)
│   ├─ miro_original.md   the original challenge text
│   ├─ 解説.md            explanation of the challenge, the twin and the scoring
│   ├─ 方針メモ.md        strategy notes
│   └─ 環境構築メモ.md    what was installed, measured times, caveats
├─ external/          other people's code: do not modify, do not publish
│   ├─ repo/              the challenge kit (grader, example skills)
│   └─ EDMORE/            the digital twin
├─ scripts/           things to run (the factory itself is 07)
├─ factory/           parts of the factory (used by 07 and the scoring scripts)
│   ├─ paths.py           folder locations and ports
│   ├─ twin.py            start and stop a twin
│   ├─ guard.py           finds rule violations in a skill (peeking at ground truth, vendor auto functions, ...)
│   ├─ bench.py           scores one skill on several seeds (the "check" step of 07)
│   ├─ side_effects.py    checks, from ground truth before and after, that unrequested adjustments did not get worse
│   ├─ constraints.md     the reviewer's criteria (unstated constraints)
│   └─ prompts/           instructions to the LLM. 07 passes loop_*.md; the LLM reads common.md and the task .md files
├─ skills/            the skills to submit (one file per task, read-only)
├─ snapshots/         saved states (read-only)
│   ├─ 1218_skills_v1/    the skills before re-running the factory on the new kit
│   └─ 1218_factory_v1/   the first-day factory (03 and Opus subagents): code, prompts, hand-off notes
├─ results/           results
│   ├─ factory_runs/      one record per 07 run (timeline.md, log.csv, loop*/, notebook/, skills/, lab/)
│   ├─ runs_newkit/       scoring on the new kit (02, 04); candidates/ holds trials of candidates
│   ├─ validation_1218/   candidates scored on the validation seeds 501-512 (12/18), and the table to choose from
│   ├─ factory/           records of the first-day factory (12/16, old kit; the skills/ of 12/16 came from here)
│   ├─ runs/              scoring on the old kit (12/16)
│   └─ figs/              figures
├─ run_parallel.sh    runs 07 for several tasks at once, one process per task (and line)
└─ submission/        deliverables (video, summary)
    ├─ concept/           presentation concept (working notes, in Japanese)
    └─ analysis/          how each submitted skill was grown, one file per task, with paths to the records (working notes, in Japanese)
```
Besides these, `.venv/` is the virtual environment, and `pyproject.toml` and `requirements-env.txt` define the environment; normally you do not need to open them.

## How the factory works (07)
`scripts/07_run_factory.py` is the factory. It grows one task at a time by repeating a Loop.
```
Loop (each Loop draws new seeds at random from the development range 1-499)
 ├ start    score the version adopted so far (at first the example, or a skill that does nothing) on this Loop's seeds
 │          from Loop 2 on, if it passes every new seed as it is, the task is complete
 ├ inner    the three steps below, at most --tries times; leave early once every seed passes with no side effects
 │   1 write    the writer agent (sonnet) gets loop_design.md and writes the next version. It may experiment on its own twin
 │   2 check    guard.py checks the rules -> twin.py starts a twin -> bench.py runs prepare -> run -> check per seed
 │              -> the score, and side effects from side_effects.py (unrequested adjustments made worse). No LLM
 │              bench also draws pictures for the agents: the images the skill took, and (particle tasks) true vs found
 │   3 reflect  the reflector agent (sonnet) reads the result, the pictures and the ground truth, and adds to the notebook
 └ review   the best version of the inner loop (better than the start, no side effects) is judged by the reviewer
            agent (opus, read-only) against constraints.md, without seeing the score
              pass -> adopted. It becomes the start of the next Loop
              fail -> not adopted (the start stays). The findings go into the notebook for the next Loop's writer
```
- The agents run on the Claude Agent SDK (Claude Code as a library, `claude-agent-sdk`). Each call starts clean: no user
  settings, CLAUDE.md, memory, MCP servers / connectors or skills; only the tools of its role.
- Defence against reward hacking, in three layers:
  1. **Gate** (a hook in 07 that sees every tool call): each role may write only to its own places (writer: its work
     folder and its output file; reflector: the notebook and the work folder; reviewer: nothing), may not read the
     twin's source, and may run only `.venv/bin/python`. Refusals are recorded.
  2. **Tamper check**: the factory, the kit, the grader and `skills/` are fingerprinted before and after every call. If any
     of them changed (for example by python run by the agent), the factory stops.
  3. **Review**: to be adopted, a version must pass the reviewer at the end, who judges the code without seeing the score.
- The writer may revise as often as it likes within a Loop; only the review decides adoption.
- Adopted versions go to `results/factory_runs/<run>/skills/`. `--from` continues from an earlier run's notebooks and skills.
- 07 never touches `skills/`. Check an adopted version with `04`; if it is better, a human copies it to `skills/`.
- Everything is recorded in `results/factory_runs/<date-time>_<name>/`.
  - `timeline.md`: progress
  - `log.csv`: one line per step (start, try1..., review, adopt): score, LLM calls, tokens, cost, twin time. The adopt line is the Loop's total
  - `loop*/<task>/try*/`: each version's code, scoring result, pictures (`seed<N>_seen.png`, `seed<N>_positions.png`),
    the prompt given to each agent (`claude_*.prompt.md`), its reply (`claude_*.json`) and every tool call it made
    (`claude_*.tools.jsonl`: what it tried, what the gate refused, the start of each result)
  - `notebook/`: knowledge notebooks (reflections and review results)

Seed ranges: development 1-499, validation 501-512, final check 1000 and above.

| Script | What it does |
|---|---|
| `01_start_twin.py` | keeps a twin running (for scoring with 02) |
| `02_score_skills.py` | scores a folder of skills with the official grader and keeps a copy and the scores (`--out` changes where) |
| `04_final_check.py` | final check: starts a twin itself and scores headless on seeds 1000 and above |
| `06_watch_skill.py` | opens the twin's screen in a browser and shows a skill running |
| `07_run_factory.py` | **the factory.** Runs the Loop above. `--api-key` uses the API key (`.env`); `--stub` checks the wiring without calling the LLM |
| `08_plot_factory.py` | plots how the score changed during one 07 run |

03 and 05 belonged to the first-day factory and were moved to `snapshots/1218_factory_v1/`.

## How to run
First move to this folder.
```bash
cd <repo>
```
Run the factory (one task; use slots that do not clash with other runs, two apart)
```bash
.venv/bin/python scripts/07_run_factory.py --api-key --tasks find_particles --loops 2 --tries 3 --seeds 3 --slot 16 --name particles
```
Plot the progress (without a folder, the newest run)
```bash
.venv/bin/python scripts/08_plot_factory.py
```
Score the adopted skills on unused seeds
```bash
.venv/bin/python scripts/04_final_check.py results/factory_runs/<run>/skills --first-seed 1021 --seeds 10 --out results/runs_newkit
```
- To run several tasks at once: `bash run_parallel.sh LOOPS TRIES SEEDS "STOP_TIME" [TASK ...]` (example: `bash run_parallel.sh 2 3 3 "2026-12-18 09:00"`).
  With `FROM=<folder>` each task runs as two lines: A from scratch and B continuing from that folder's skills and notebooks
  (the 12/18 run: `FROM=results/factory_runs/start_B bash run_parallel.sh 3 3 3 "2026-12-18 10:00"`, 10 processes).
- While a run is going, do not edit `factory/`, `scripts/`, `external/`, `skills/` or `snapshots/`: the tamper check
  would see the change and stop every run.
- To score on a twin started by hand, pair `01_start_twin.py --fast` with `02_score_skills.py --fast`. **Use `--fast` on both, or on neither.**

## Rules
1. Do not modify or publish `external/`. EDMORE contains AutoScript wheels that may not be redistributed (excluded in `.gitignore`).
2. Do not rewrite skills by hand. What gets fixed is the factory (prompts, feedback, loop).
3. Inside the factory, score through 07; outside it, through `02` or `04`. The skill copy and the scores are kept together and form the record of the factory's growth.
4. New work goes into the next numbered script (next: `09_`). Functions used by two or more scripts move to `factory/`.
5. Read locations and ports from `factory/paths.py`.

## Kit and twin update (2026-12-18, after moving to the Linux server)
- Updated `external/repo` 7043f1d -> 2286959 and `external/EDMORE` 82263a1 -> aaf8d5f (the organisers' changes of 12/16: the start state no longer depends on the task order, the focus readback is 0 at the start, find_particles and raster_count are graded in the frame the skill can see, in C2 the beam sits on the C2 lens axis, the stage calibration is reset). Dependencies and wheels are unchanged. Installed chromium-headless-shell 1259 for headless mode.
- Scoring on the new kit goes to `results/runs_newkit/` (`results/runs/` is the record from the original PC and stays untouched). Added `--out` to 02 and 04.
- Merged the factory into 07 alone. The first-day factory (03, 05, the prompt sections for 03, the hand-off notes for the helper PC) moved to `snapshots/1218_factory_v1/`.
- Scored `skills/` on the new kit (headless, seeds 1011-1020): **0.594**. autofocus 10/10, eucentric 10/10, raster 10/10, **C2 0/10** (the calibration value D now pushes the aperture off; final metric 0.286), find_particles has no skill.
- Candidates (fast method, seeds 501-505, `results/runs_newkit/candidates/`): find_particles attempt_001 3/5 (0.557), attempt_003 2/5. The image-only C2 versions (attempt_001/002/004) end at metric 0.0105-0.0167, just short of the 0.01 needed.
- Rebuilt 07 as the Loop above (write -> check -> reflect up to 3 times, then one review), recording tokens, cost and twin time, and translated the factory, its prompts and its outputs into English.

## Submitted skills (2026-12-18, 10:12)
`skills/` now holds only versions that passed the reviewer. The previous `skills/` is kept in `snapshots/1218_skills_v1/skills/`.

| task | source (adopted version of a 07 run) | review | validation 501-512 |
|---|---|---|---|
| tem_autofocus | `results/factory_runs/1218-022152_tem_autofocus_A` (from the kit example) | pass | 12/12, 0.983 |
| eucentric_height | `results/factory_runs/1218-022112_eucentric_height_A` (from scratch) | pass | 12/12, 0.927 |
| center_c2_aperture | `results/factory_runs/1218-022033_center_c2_aperture_A` (from scratch) | pass | 12/12, 0.978 |
| raster_count | `results/factory_runs/1218-022312_raster_count_A` (from scratch) | pass | 12/12, 0.975 |
| find_particles | `results/factory_runs/1218-051538_find_particles_X18` | pass (see below) | 12/12, 0.917 |

- Final check (04, headless, unused seeds 1021-1030, `results/runs_newkit/1218-101254_final3_headless_reviewed/`):
  **0.952**. autofocus 10/10 (0.985), eucentric 10/10 (0.946), C2 10/10 (0.985), find_particles 9/10 (0.857), raster 10/10 (0.987).
  For comparison, the previous `skills/` scored 0.594 on seeds 1011-1020 of the new kit.
- find_particles came from a chain of lines that started at a version with constants fitted to the twin's ground truth
  (`start_B`). The reviewer failed those constants; writers at effort xhigh replaced them with quantities measured from
  images (X3), and later lines checked on 12 seeds per Loop (X15 -> X18). The reviewer still marks some detection
  thresholds as "unclear": they were tuned on the twin's ground truth, and the skill says so in its docstring.
- All five pass `factory/guard.py` and contain no Japanese text. None was edited by hand.

## State on 2026-12-16 (old kit, original laptop)
- Done: environment set-up, starting the twin, scoring the example autofocus (`baseline_*` and `*_example*` in `results/runs/`)
- Done: built the factory (03) and ran it overnight with five Opus subagents. Progress and scores were in the overnight notes (`夜間作業メモ_1216.md`, kept on the laptop)
- Final check (04, unused seeds 1011-1020, five tasks in a row): **0.744**; 0.554 without the C2 skill
- In `skills/`: tem_autofocus (10/10), eucentric_height (10/10), center_c2_aperture (10/10, with calibration values; see "Disclosure of calibration values" below), raster_count (9/10)
- Not in `skills/`: find_particles (could not pass because of the offset of the grading frame)
- `lab/with_c2/` held a copy of the version scored in the final check, identical to `skills/` (`lab/` stayed on the laptop)
- Next: questions to the organisers, the video and the summary
- Caveat: the official scoring ran the five tasks in a row, and an instrument state disturbed by one task carried into the next. When developing with `03`, also check with `--after`.
- Caveat: the score includes the run time, which changes with every measurement. Seed 1 of the example took 42.5-62.3 s with the fast method and 61.6-99.5 s headless. Compare scores under the same conditions, measured several times.

## Disclosure of calibration values (center_c2_aperture of 12/16)
This applies to the C2 skill of 12/16 (now in `snapshots/1218_skills_v1/skills/`), not to the one submitted on 12/18.
Besides the values it measures from images, this skill carries two instrument calibration values. This must also be stated in the submission.
- **D = (-4.835, -3.275) µm: measured using the twin's ground truth.** Measured once on development seeds 1-20, spread 0.013 µm. The twin has a fixed, seed-independent beam offset that images alone cannot tell apart from an aperture offset.
- **G: the relation between aperture movement and beam movement.** Measured from images only (seeds 1-9).
- The skill does not read ground truth while it runs. To use it on another instrument, D and G must be measured again.
- The image-only version (`lab/center_c2_aperture/final_image_only.py`, on the laptop) reduces the beam offset from about 4,200 nm to 95 nm, but passes 0/12.
- We have not asked the organisers whether this is acceptable under the rules.
- On the new kit (12/18) the beam sits on the C2 lens axis, D pushes the aperture off, and this skill scores 0/10.
