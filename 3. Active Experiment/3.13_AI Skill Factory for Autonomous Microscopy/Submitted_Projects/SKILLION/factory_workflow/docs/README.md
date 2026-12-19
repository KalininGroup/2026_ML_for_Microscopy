# Skill factory v1 (MLM3 challenge 3.13): architecture

This v1 sets up the factory's architecture, **with no skill in it**: the reference methods in `tasks.py` are empty and
the optimizer is a stub. `skillkit.py` only holds the **image metrics** (perception), shared by the factory and the
skills. Every block talks through an **event bus**: each message between two blocks becomes one line of
`runs/events.jsonl`. That file is at once the cost journal, the feed of the live dashboard and the replay of a run.

Concepts (lessons, seed splits, thumbnails): see [concepts.md](concepts.md).

```
 Tasks  ─┐                                  ┌────────── reject ──────────┐
 Memory ─┼─► Prompt ─► Claude ─► Orchestrator ─► Static check ─► Bundler ─► Evaluator ─► Guard ─► TEM twin
         │                          ▲   ▲                                     │  ▲              │
         └──── lesson ◄─────────────┤   └─────────── Feedback ◄──── report ───┘  └── check ─────┘
                                    │
                        Selector ───┼─► Optimizer (tune, no LLM)
                                    └─► Freeze ─► val ─► out/ ─► holdout (report only)
```
Note: the orchestrator bundles the code silently *before* the static check (so that `from skillkit import ...` is
checked as inlined code); the graph shows the logical order check → bundler.

## Running
```sh
source <your venv>/bin/activate   # MLM3_Challenges found via $MLM3, or cloned next to the repo
cd factory_workflow
python -m skillfactory dashboard            # http://127.0.0.1:8765 (standard library only)
python -m skillfactory demo                 # other terminal: 5 tasks, fake LLM + fake twin, ~3 min
python -m skillfactory run --task tem_autofocus             # real Claude + real twin (port 7524)
python -m skillfactory run --task all --seed-lessons-only   # run shown to the jury (decision 0005)
python -m skillfactory check skill.py --task tem_autofocus  # static rules (free)
python -m skillfactory metrics export [--run ID | --all] --out metrics.csv   # one row per frame
python -m skillfactory metrics analyze --task tem_autofocus                  # which metric tracks the truth
python -m skillfactory report [--run ID | --all]            # cost per task of the latest run (calls, $, twin seconds)
python -m skillfactory validation list | run N | ok N | reopen N             # step-by-step review
```
Credentials: `ant auth login`, or `ANTHROPIC_API_KEY` in the environment (never in a file).
The demo writes its lessons and placeholder skills to `runs/<run>/`: it touches neither `docs/lessons.md` nor `out/`.
Frozen skills land in `out/` (not versioned). The skill owner copies a winner to the repo's `skills/` (see GIT_RULES.txt).

## Blocks (one module each, one node of the graph)
| block | module | role |
|---|---|---|
| bus | `bus.py` | `emit(src, dst, kind)`, `status(node, state)`, context (task, iteration, stage), shared with child processes |
| orchestrator | `orchestrator.py` | loop per task: draft → checks → smoke → train → decision |
| tasks | `tasks.py` | specifications from the 3.13 README; reference methods **to be filled in** |
| memory | `memory.py` + `docs/lessons.md` | shared lessons; `[seed]` = seed lessons reviewed by the team |
| prompt | `prompts.py` | cached system prompt + variable message (history, best candidate, feedback, frames) |
| claude | `llm.py` | `ClaudeLLM` (Opus 5.5, adaptive thinking, effort, server-side fallback) and `FakeLLM` (demo) |
| static check | `static_check.py` | challenge rules, before any second of twin time |
| bundler | `bundler.py` | inlines `skillkit` into the delivered skill |
| skillkit | `skillkit.py` | image metrics (numpy/scipy/skimage): intensity, sharpness, spectrum, beam, particles, shift; `diagnose()` (18 ms) with flags `no_beam`, `saturated`, `beam_off_centre`, `beam_clipped`, `empty_field` |
| metrics | `metrics.py` | one row per acquired frame (state set, ground truth, all metrics) in `runs/<run>/metrics.jsonl`; its time is removed from the skill's timer; metric ↔ truth correlations in the prompt; CSV export |
| evaluator | `evaluator.py` | child process with a time limit; real bench (`mlm3.skills`) or simulated twin |
| guard | `guard.py` | AutoScript proxy: trace, thumbnails, blocks `twin.*` / `get_value` |
| feedback | `feedback.py` | quantified text for Claude, warnings for the expert |
| selector | `selector.py` | best candidate (success, safe margin, speed); decides: repair, harden, tune or freeze |
| optimizer | `optimizer.py` | tunes `SKILL["parameters"]` with no LLM: **stub** |
| freezer | `freezer.py` | val seeds → `out/` → holdout seeds (report only) |
| journal | `journal.py` | cost per skill, computed from the events |
| validation | `validation.py` + `steps.py` | the 20 review steps in execution order, one runner per step; state in `validation.json` |
| dashboard | `dashboard/` | SSE server (standard library) + live SVG page; **one run at a time** (follows the latest run, or one picked in the menu); "Replay ×4"; step-by-step validation panel |

## Event format
```json
{"ts": 1797...,"run": "20261215-1252-07d9", "src": "evaluator", "dst": "feedback", "kind": "report",
 "task": "tem_autofocus", "it": 3, "stage": "train", "success_rate": 0.8, "twin_seconds": 61.2}
```
Events without a `run_start` (direct evaluator call, another process) are shown in no run.
`dst = null` for a state change (`kind = "status"`, `state` ∈ idle | busy | ok | fail).

## Seeds
smoke 1–2, train 1–5 (seen by Claude), val 101–105 (gate before freezing), holdout 1000–1009 (never optimised on).
Details in [concepts.md](concepts.md).

## Format of a `metrics.jsonl` row
`{run, task, it, stage, seed, frame, t_s, pixel_nm, state: {AutoScript path: value set}, truth: {twin.metrics}, m: {metrics}}`.
JSONL rather than CSV: rows appended from several processes, new metrics without breaking a header, nested fields.
The flat CSV (`state.*`, `truth.*`, `m.*`) comes from `metrics export`.

## Step-by-step validation (15 Dec 2026)
All 19 steps validated by the user in the dashboard (step 11, image metrics, skipped for now). Points found during the
review: the per-seed time limit is not enforced per seed (fixed margin of 60 s on the child process); the example skill
passes 4/5 train seeds.

## Missing (next versions)
- the skills: reference methods in `tasks.py`, action primitives in `skillkit.py`;
- particle counting at high magnification (0 detection at 190 kx);
- the parameter optimizer;
- several twins in parallel (one port per task);
- handling the state left by the previous task (the bench's `prepare` does not reset `twin.randomize`).
