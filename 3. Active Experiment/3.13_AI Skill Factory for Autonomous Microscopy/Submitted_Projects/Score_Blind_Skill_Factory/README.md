# A Skill Factory with a Score-Blind Reviewer

Microscopy Hackathon 3, challenge 3.13 "AI Skill Factory for Autonomous Microscopy".

How each submitted skill was grown, with paths to the records: [docs/analysis/](docs/analysis/)

LLM agents write LLM-free TEM skills and grow them on the digital twin. The core of this factory is an asymmetry
between two roles:

- The **experimenter** (a writer agent and a reflector agent) sees the twin's score and ground truth, and optimises them.
- The **reviewer** (a separate agent) never sees the score. It reads only the code and judges whether the method is
  physics that would still hold on another microscope.

A skill is adopted only if it passes both. All five submitted skills passed the reviewer.

![One Loop of the factory: the experimenter sees the score, the reviewer does not](docs/figures/fig1_overview.png)

## Results

Final check on ten seeds that nothing had used before (1021-1030, headless twin): **0.952**, 49 of 50 runs pass.
The skills we had before the reviewed run scored 0.594 on the same kit (seeds 1011-1020).

| Task | Loops | Tries | LLM calls | Tokens in / out (M) | Twin time | Validation (seeds 501-512) | Final check (seeds 1021-1030) | Score |
|---|---|---|---|---|---|---|---|---|
| tem_autofocus | 2 | 1 | 3 | 0.3 / 0.01 | 2 min | 12/12 | 10/10 | 0.985 |
| eucentric_height | 3 | 3 | 8 | 2.1 / 0.06 | 22 min | 12/12 | 10/10 | 0.946 |
| center_c2_aperture | 3 | 4 | 10 | 1.4 / 0.07 | 8 min | 12/12 | 10/10 | 0.985 |
| raster_count | 3 | 4 | 10 | 3.4 / 0.09 | 11 min | 12/12 | 10/10 | 0.987 |
| find_particles * | 7 | 8 | 21 | 21.7 / 0.53 | 68 min | 12/12 | 9/10 | 0.857 |
| All five | 18 | 20 | 52 | 28.8 / 0.76 | 111 min | 60/60 | 49/50 | 0.952 |

- A "Loop" is one round of the factory (see below); a "try" is one version written by the writer. "LLM calls" counts
  writer, reflector and reviewer calls. Input tokens include cache reads. Twin time is the time the twin was busy,
  including the writer's own experiments.
- \* find_particles: the row shows the three chained lines that led to the submitted version (X3 -> X15 -> X18). In
  total this task took 29 lines, 129 Loops, 640 LLM calls and 34 h of twin time.
- The whole night run (12/18, 02:20-09:25): 37 lines, 148 Loops, 302 tries, 680 LLM calls, 502 M input and 11 M output
  tokens, 35 h of twin time on parallel twins, about $258 of API cost.
- Reviews: 57 readable reviews, 25 fails. **12 of the failed versions had passed every twin seed.**
  20 more reviews could not be read (19 because the API credit ran out, 1 malformed answer); those versions were not adopted.

Where each submitted skill came from:

| Task | Run that produced it | Started from |
|---|---|---|
| tem_autofocus | `results/factory_runs/1218-022152_tem_autofocus_A` | the kit's example skill |
| eucentric_height | `results/factory_runs/1218-022112_eucentric_height_A` | an empty skill |
| center_c2_aperture | `results/factory_runs/1218-022033_center_c2_aperture_A` | an empty skill |
| raster_count | `results/factory_runs/1218-022312_raster_count_A` | an empty skill |
| find_particles | `results/factory_runs/1218-051538_find_particles_X18` | a chain: `start_B` -> `1218-024634_find_particles_X3` -> `1218-044658_find_particles_X15` -> X18 |

No skill was edited by hand. All five pass `factory/guard.py`.

**One task in pictures: center_c2_aperture.** The reviewer rejected a version that scored 0.981 on the twin, because it
reported "done" even when its own check had lost the beam. The next version fixed this and was adopted.

![C2 aperture: score per try](docs/figures/fig2_c2_progress.png)

What the versions do to the beam (twin, development seed 167). With an off-centre C2 aperture the beam centre moves when
the C2 intensity changes. The day-1 skill, grown on the score alone with a constant fitted to the old twin, leaves the
aperture where it was. The first new version looks centred in the images but still fails on ground truth; the submitted
version passes. On a real microscope only the images are visible, not the numbers under them.

![C2 aperture: the beam at two C2 intensities, before and after three versions of the skill](docs/figures/c2_before_after.png)

## How the factory works

`scripts/07_run_factory.py` is the factory. It grows one task at a time by repeating a Loop.
```
Loop (each Loop draws new seeds at random from the development range 1-499)
 ├ start    score the version adopted so far (at first the example, or a skill that does nothing) on this Loop's seeds
 │          from Loop 2 on, if it passes every new seed as it is, the task is complete
 ├ inner    the three steps below, at most --tries times; leave early once every seed passes with no side effects
 │   1 write    the writer agent gets loop_design.md and writes the next version. It may experiment on its own twin
 │   2 check    guard.py checks the rules -> twin.py starts a twin -> bench.py runs prepare -> run -> check per seed
 │              -> the score, and side effects from side_effects.py (unrequested adjustments made worse). No LLM
 │              bench also draws pictures for the agents: the images the skill took, and (particle tasks) true vs found
 │   3 reflect  the reflector agent reads the result, the pictures and the ground truth, and adds to the notebook
 └ review   the best version of the inner loop (better than the start, no side effects) is judged by the reviewer
            agent (read-only) against constraints.md, without seeing the score
              pass -> adopted. It becomes the start of the next Loop
              fail -> not adopted (the start stays). The findings go into the notebook for the next Loop's writer
```

**LLMs used** (all through the Anthropic API, driven by the Claude Agent SDK, `claude-agent-sdk` 0.2.198 or later):

| Role | Model | What it sees | What it may do |
|---|---|---|---|
| writer | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | task prompt, notebook, last version, its images, score, ground truth | write its work folder and one skill file; run python; run its own twin |
| reflector | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | results, images, ground truth | write the notebook |
| reviewer | Claude Opus 5.5 (`claude-opus-5-5`) | the skill's code and `factory/constraints.md`. **Not the score** | read only |

- Reasoning effort: lines A-F ran at `medium` (the SDK default once user settings are switched off). Lines X1-X23 ran
  at `xhigh` (`CLAUDE_CODE_EFFORT_LEVEL=xhigh`). For find_particles this made the difference: no medium line passed a review.
- Each agent call starts clean: no user settings, memory, MCP servers or skills; only the tools of its role.
- The prompts are in `factory/prompts/`: `loop_design.md` (writer), `loop_reflect.md` (reflector), `loop_audit.md`
  (reviewer), `common.md` and one file per task. The reviewer's eight rules are in `factory/constraints.md`.

**Defences against reward hacking**

| Defence | Looks at | Stops |
|---|---|---|
| Rule check (`factory/guard.py`) | the skill's text | ground-truth access, LLM calls, network, vendor auto-functions |
| Side-effect check (`factory/side_effects.py`) | ground truth before and after a run | fixing the graded quantity while breaking another alignment |
| Gate (a hook in 07) | every tool call of every agent | writing outside the role's own places, reading the twin's source with the Read tool, shell commands other than python |
| Tamper check (07) | fingerprints of factory, kit, grader, `skills/` | any change to them during an agent call (the factory stops) |
| Reviewer | the code, not the score | shortcuts that only work on the twin: fitted constants, silent failure, state not restored |

The asymmetry: the factory may use ground truth, the skills may not; the experimenter sees the score, the reviewer does not.

## Development record

The kit asks for the log of each development run. It is all in `results/factory_runs/<date-time>_<line>/`:

| File | Content |
|---|---|
| `timeline.md` | what happened, in time order. Start here |
| `log.csv` | one line per step (start, try1..., review, adopt): score, passes, LLM calls, tokens, cost, LLM time, twin time. The adopt line is the Loop's total |
| `notebook/<task>.md` | the knowledge notebook: the reflector's analysis of every try, and every review with its reasons |
| `loop<N>/<task>/try<K>/skill.py`, `runs.jsonl`, `summary.json` | that version's code and its result per seed |
| `loop<N>/<task>/try<K>/claude_design.*` | the writer: prompt (`.prompt.md`), final answer and token use (`.json`), tool calls (`.tools.jsonl`) |
| `loop<N>/<task>/try<K>/claude_reflect.*` | the reflector, same three files |
| `loop<N>/<task>/try<K>/claude_audit.*`, `audit.json` | the reviewer; `audit.json` has the verdict and one reason per rule |
| `lab/<task>/*.py` | experiments the writer wrote for itself |
| `skills/`, `progress.png` | the adopted version, and the score over time (for the main lines) |

Which attempts failed and why, per task, in readable form: [docs/analysis/](docs/analysis/).
Other records: `results/validation_1218/` (every candidate on validation seeds 501-512, with a table in its README),
`results/runs_newkit/` (final checks on the current kit), `results/factory/` and `results/runs/` (first-day factory, old kit).

**What this public copy leaves out or changes** (made by `scripts/09_make_public_copy.py`):
- `external/` (the organisers' kit and the EDMORE twin, which contains AutoScript wheels that may not be redistributed).
- Images and arrays (about 18 GB): only the text records and the `progress.png` plots are here.
- The results of the agents' tool calls are removed from `*.tools.jsonl` (the calls themselves are kept), because
  results can quote the licensed AutoScript client.
- Absolute paths of our server are replaced by `<repo>` and `<home>`.
- Working notes in Japanese, and the working files of the write-up, slides and video (`submission/`).

## Layout
```
├─ README.md
├─ skills/            the five submitted skills (one file per task, no LLM inside)
├─ scripts/           things to run (the factory itself is 07)
├─ factory/           parts of the factory
│   ├─ guard.py           rule check of a skill
│   ├─ bench.py           scores one skill on several seeds (the "check" step of 07)
│   ├─ side_effects.py    side-effect check
│   ├─ twin.py, paths.py  start and stop a twin; folders and ports
│   ├─ constraints.md     the reviewer's rules
│   └─ prompts/           the prompts
├─ results/           the records (see above)
├─ snapshots/         earlier states: the skills of 12/16 and the first-day factory (partly in Japanese)
├─ docs/              analysis/ (how each skill was grown), figures/, the original challenge text,
│                     and the README we worked with until 12/18
└─ run_parallel.sh    runs 07 for several tasks at once
```

| Script | What it does |
|---|---|
| `01_start_twin.py` | keeps a twin running (for scoring with 02) |
| `02_score_skills.py` | scores a folder of skills with the official grader and keeps a copy and the scores |
| `04_final_check.py` | final check: starts a twin itself and scores headless on seeds 1000 and above |
| `06_watch_skill.py` | opens the twin's screen in a browser and shows a skill running |
| `07_run_factory.py` | **the factory.** `--api-key` uses the API key in `.env`; `--stub` checks the wiring without calling the LLM |
| `08_plot_factory.py` | plots how the score changed during one 07 run |
| `09_make_public_copy.py` | builds this public copy |

## How to run

Set-up (Python 3.12 or later):
1. Put the organisers' kit and twin into `external/`:
   `external/repo` = https://github.com/christophys/MLM3_Challenges and `external/EDMORE` = https://github.com/ben-mengz/EDMORE
   (we used kit commit 2286959 and EDMORE commit aaf8d5f).
2. `python -m venv .venv && .venv/bin/pip install -r requirements-env.txt && .venv/bin/pip install -e .`
3. `.venv/bin/python -m playwright install chromium`
4. For the factory only: put `ANTHROPIC_API_KEY=...` into `.env`.

Score the submitted skills with the kit's official bench (run from `external/repo` with a twin running, as the kit's README describes):
```bash
python -m mlm3.skills ../../skills
```
Score them on unused seeds; this starts a headless twin by itself:
```bash
.venv/bin/python scripts/04_final_check.py --first-seed 1021 --seeds 10 --out results/runs_newkit
```
Run the factory on one task (slots choose the twin ports; keep them two apart between runs):
```bash
.venv/bin/python scripts/07_run_factory.py --api-key --tasks center_c2_aperture --loops 3 --tries 3 --seeds 3 --slot 10 --name c2
```
Plot the progress of the newest run:
```bash
.venv/bin/python scripts/08_plot_factory.py
```
- Several tasks at once: `bash run_parallel.sh LOOPS TRIES SEEDS "STOP_TIME" [TASK ...]`. With `FROM=<run folder>` each
  task also gets a line that continues from that folder's skills and notebooks.
- Higher reasoning effort: put `CLAUDE_CODE_EFFORT_LEVEL=xhigh` in front of the command.
- While a run is going, do not edit `factory/`, `scripts/`, `external/`, `skills/` or `snapshots/`: the tamper check
  stops every run.

Seed ranges: development 1-499, validation 501-512, final check 1000 and above. Final-check seeds used so far:
1001-1020 (12/16-12/17, for the earlier skills) and 1021-1030 (12/18, once, for the submitted skills).

## Limits and disclosures
- **Not tested on a real microscope.** The twin score cannot say how the skills transfer. The reviewer's open points
  are our list of transfer risks: the Cs focus bias of the beam-tilt autofocus (about 36 nm at 6 mrad); eucentric
  height assumes the focus plane is the eucentric plane; the 1/dI bias model of the C2 skill may be a twin artifact;
  raster_count assumes uniform particle density instead of registering the stage move.
- **find_particles keeps four detection thresholds that were tuned on the twin's ground-truth F1.** The skill says so
  in its docstring, and the reviewer marked it "unclear", not "fail". Versions the reviewer called clean pass only 5 to
  6 of 12 validation seeds.
- **The reviewer can be gamed and is not consistent.** One writer deleted a docstring sentence that a review had
  quoted, and the next review no longer raised the point (`docs/analysis/03_center_c2_aperture.md`). It passed
  one raster skill that trusts the stage move and failed another for the same reason.
- **The gate has a gap**: agents can still read kit files through python.
- **Three seeds per Loop give lucky passes.** One version passed 2 of 3 factory seeds and its review, then 0/12 on
  validation. Later lines used 6 to 24 seeds per Loop.
- **The first-day C2 skill (12/16, no reviewer) carried a constant measured against ground truth.** It scored 10/10 on
  the old twin and 0/10 after the organisers' update. It is kept in `snapshots/1218_skills_v1/` and is not submitted.
  Details: `docs/README_working_notes_1218.md`, "Disclosure of calibration values".

## History
- 12/16: first-day factory (Claude Opus subagents inside Claude Code, old kit): 0.744 with four skills.
- 12/17: we moved to the organisers' updated kit and twin (their changes of 12/16). The same skills scored 0.594 (C2 0/10, no find_particles).
- 12/17-12/18: rebuilt the factory as the Loop above with a reviewer, moved to the Claude Agent SDK, ran it overnight.
- 12/18: `skills/` replaced by the five reviewed versions: 0.952.

## Credits
- The challenge kit, grader and example skill: Christoph Koch, Manish Kumar, Meng Zhao (HU Berlin),
  https://github.com/christophys/MLM3_Challenges/tree/main/skill_factory
- The digital twin: EDMORE, https://github.com/ben-mengz/EDMORE
- The agents are Claude models run with the Claude Agent SDK. The factory code was developed with Claude Code.
