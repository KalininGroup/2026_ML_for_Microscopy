# 0003: Solvers, bench and viewer (design)

Date: 2026-12-15
Decided by: proposed by Boris, needs a Slack `DECISION` post and reviewer-merger approval
Status: proposed

## Summary

- A **solver** is a policy that plays one **episode** (task and seed) on a metered, logged microscope and returns a
  **submission**. A plain focus stack and a prompted LLM agent are both solvers.
- The **bench** runs solvers, scores them with the organizers' functions and writes a **run record** per episode.
- The **viewer** in the web app reads run records and has two modes: the **result** (what came out) and the
  **trajectory** (how the solver got there, step by step, on the instrument clock).
- The bench records the full instrument state at every step, so the viewer only draws and never replays logic.
- Everything is additive: today's frame set, `reconstruct` functions and web app API stay as they are.
- **v0** (section 8): start a solver on a task and seed from the web app or the command line, and look at its result
  and score. Trajectory mode is planned, not built in v0, but the bench records the trace from day one.

## Context

We want to try many ways to solve S2 and S3, from a plain focus stack to trained models and LLM agents. Each one
must get a number from the same evaluation, and each one must be easy to look at on a single example, both its
result and the path to it.

The current contracts in `INTERFACES.md` split the work into acquisition (take frames) and reconstruction (turn a
fixed frame set into a result). That split fits a classical pipeline. It does not fit a solver that decides what to
image next from what it has seen, and an LLM agent does exactly that. It also gives the web app only the frame set
and the result, not the decisions and the time that produced them, and time is part of the score.

`acquisition/run_s2.py` already has the right shape: `run(s)` gets a session, does everything, returns the result.
This design names that shape and builds the evaluation and the viewer around it.

## Model

| Concept | What it is | Who makes it |
|---|---|---|
| Episode | One task and one seed, with a metered and logged microscope | bench |
| Solver | Code that plays the episode | its author |
| Submission | What the score function needs. S2: image, focus WD, height per pixel. S3: a PLY model | solver |
| Run record | Everything the episode left behind: settings, trace, frames, submission, score, cost | bench |
| Report | Many run records aggregated into tables | bench |
| Viewer | One run record (or two side by side) in the web app | web app |

The solver decides, the bench measures, the viewer shows. A web app upload of a frame set becomes a run record too
(solver `reconstruct:<name>`, trajectory = the list of frames), so there is one viewer, not two.

## 1. Episode and instrument

```python
# bench/episode.py
class Episode:
    task: str            # "S2-a" ... "S3-d"
    seed: int
    spec: dict           # the task's row of S2_TASKS / S3_TASKS (kV, mag, target, ROI, tau)
    scope               # the microscope, see below
    clock_s: float       # instrument time so far (this is what the score uses)
    workdir: Path        # scratch space for the solver
    def log(self, event: str, **fields) -> None   # free-form notes into the trace
```

`ep.scope` wraps the session's SmartSEM object. It passes through `Get`, `Set`, `Execute`, `MoveStage`,
`GetStagePosition` and `Grab`, plus the helpers `grab()`, `set_kv()`, `move_stage()`, `goto_region()`,
`image_angle_deg()`, `view_to_region()`. Each call goes into the trace with the clock before and after and the
instrument state after it. Each grabbed frame is saved, with a thumbnail.

It refuses the calls that read hidden state, because they do not exist on the real microscope and secret seeds
have no truth: `TwinTruth`, `TwinLastTruth`, `TwinProbe`, `TwinColumn`, `TwinSet`, `TwinRandomize`, and the
`mlm3` functions `last_truth`, `s3_truth`, `Session.truth`. A static check over `solvers/` looks for the same names.

## 2. Solver

```python
# solvers/<name>/solver.py
class Solver:
    name = "s2_stack_baseline"
    tasks = ("S2",)                 # "S2", "S3" or both
    params = {"step_factor": 1.0}   # defaults; the bench can override them
    def solve(self, ep: Episode, params: dict) -> dict: ...
```

Return value: S2 `{"image": uint8, "focus_wd_mm": float32, "height_um": float32}` (same arrays as today's
`reconstruct`); S3 `{"model_path": str}` (PLY in µm, frame as in `INTERFACES.md`). Rule for S2: the last grabbed
frame must be the task field, because `score_s2` reads it. The bench checks the shape and fails the run otherwise.

Each solver folder has a short `README.md`: idea, parameters, typical instrument time and, for agents, typical cost.
A classical solver can stay a thin wrapper around `acquisition/` and `reconstruction/`, so their contracts remain
as building blocks.

## 3. Run record

Not in git (`runs/` goes in `.gitignore`). Interesting runs go to Drive.

```
runs/<task>/<solver>/<UTC time>_seed<seed>/
  run.json           solver, git commit, params, task, seed, backend, status (running, done, failed), error,
                     instrument_time_s, wall_time_s, score (all fields of score_s2 / score_s3),
                     cost (LLM tokens in and out, USD; zero for code solvers)
  trace.jsonl        one event per line, appended while the run goes (format below)
  frames/, meta.json the frame set, in the format of INTERFACES.md (kind "episode" when mixed)
  thumbs/            one JPEG per frame, about 256 px wide, for the timeline
  result/            S2: image.png, height_um.npy, focus_wd_mm.npy, height_preview.png
                     S3: model.ply, model_lod.ply
  diagnostics/       written by the bench on practice seeds only:
                     S2: height_error.png, in_focus_mask.png; S3: model_error.ply (coloured by distance), P and R
  agent/             agents only: system prompt and full transcript
```

A trace event:

```json
{"i": 12, "t_clock_s": 18.4, "t_wall_s": 41.0, "kind": "frame",
 "name": "Grab", "args": {}, "result": "ok",
 "state": {"wd_mm": 5.012, "kv": 15.0, "mag": 40000, "tilt_deg": 0.0, "rot_deg": 0.0,
           "stage_mm": [65.0, 65.0, 42.3], "detector": "InLens", "aperture_um": 20},
 "frame": "frames/012.png", "thumb": "thumbs/012.jpg", "ref": null}
```

`kind` is `call`, `frame`, `note`, `agent_msg` or `tool_call`. `state` is the full instrument state after the
event, so nobody has to reconstruct it (for example `goto_region` changes the stage and the WD at once). `ref` links
an instrument event to the agent message or tool call that caused it.

## 4. Bench

```sh
python -m bench.run --solver s2_stack_baseline --tasks S2-a,S2-b,S2-c,S2-d --seeds dev --backend harness
python -m bench.report --tasks S2 --out runs/leaderboard.md
```

Seed sets: `smoke` = [3], `dev` = [0..4]. The split into train, val and test seeds and the standard
evaluation (`python -m bench.eval`) are in `docs/decisions/0005-evaluation-procedure.md`. The old `holdout`
= [500..509] is now inside train.
The bench opens the session, runs the solver, scores the submission, writes thumbnails, diagnostics and the run
record. The report gives one table per task: mean score, its parts (in-focus fraction and height RMS, or P and R),
instrument time, wall time and cost, per solver and parameter set. Rows we keep also go into `docs/EXPERIMENTS.md`.

### Backends: harness and twin

They are two different simulators with the same SmartSEM calls, not a client and a server:

| | Harness (option B) | Twin (option A) |
|---|---|---|
| What it is | `mlm3.sem.GeminiSEM`, a microscope model inside our Python process. It reuses the twin's specimen, contrast and column code as a library | `python -m sem_twin`, a separate server process (EDMORE), reached over TCP like the real GeminiSEM |
| Focus blur | wave-optical probe per pixel | Gaussian PSF per working-distance bin |
| Clock (`s.clock_s`) | its own instrument clock: frames, stage moves, kV changes | wall time, with each grabbed frame counted at its scan time (`_TimedTwin`): our compute and an LLM's thinking count |
| Speed per frame | 1 to 30 s (an S3-c frame at 2048 x 1536 took 130 s on the team server) | 0.1 to 10 s |
| Drift | off unless `stage_errors=True` | on in the twin's settings |
| Auto functions | none | autofocus, autostig |
| Instances | one per Python process, nothing to start | one per running server; two scripts on one twin share one stage |

Both are scored by the same functions. The same solver can score differently on the two, because the blur model
differs. Official numbers come from the harness, since its clock counts only instrument time. We report wall time
separately and ask the organizers which backend and clock the secret seeds use.

## 5. Viewer (in the web app)

### Result mode: what came out

- S2: all-in-focus image, WD map, height map. On practice seeds also the true height, the height error map and the
  in-focus mask.
- S3: the 3D viewer (`model_lod.ply` first, then `model.ply`). On practice seeds the model coloured by distance to
  the truth, with P, R and F.
- A score card that shows the factors: in focus x height x time (S2), F x time (S3).
- **Compare**: two runs of the same task and seed side by side. This is the main tool for choosing between solvers.

### Run mode: start a solver (v0)

A form: task, seed, params (defaults from the solver class). The solver is fixed by the task (server/app/presets.json:
S2-a and S2-b run S2 Tin Balls (`s2_tin_fast`), S2-c and S2-d run S2 Silk Paper (`s2_cd_liza_diameterj`), every S3 task
runs S3 3D (`s3_unified`)); there is no solver dropdown. It starts a bench run in the web app's
existing worker pool, on the harness, and opens the result screen of the new run. Heavy runs go through a queue
of width one on the team server (8 GB: an S3 frame alone can take 1.9 GB). Only registered solvers can be started,
never arbitrary code. The same run can be started from the command line with `bench.run`.

### Trajectory mode: how it got there (planned, not in v0)

- A timeline on the instrument clock. Tracks: WD, tilt and rotation, kV, detector, stage moves. Every frame is a
  mark with its thumbnail.
- A scrubber: pick a step and see the full frame, the instrument state at that moment and, for an agent, the
  message or tool call behind it (`ref`).
- The time factor curve, 1/(1 + t/600 s) or 1/(1 + t/1800 s), so the cost of each step is visible.
- Live: while `status` is `running`, the client polls the trace and the timeline grows.

### API (additive, the current endpoints stay)

| Method | Path | Response | In v0 |
|---|---|---|---|
| GET | `/api/solvers` | registered solvers with their tasks, params and defaults | yes |
| POST | `/api/runs/start` | JSON `{"solver", "task", "seed", "params"}`, returns `{"run_id": "..."}` | yes |
| GET | `/api/runs?task=&solver=` | list of runs with a summary (task, seed, solver, status, score, times, cost) | yes |
| GET | `/api/runs/{run_id}` | `run.json` (its `status` is polled while the run goes) | yes |
| GET | `/api/runs/{run_id}/files/{path}` | frames, thumbnails, result, diagnostics, agent transcript | yes |
| GET | `/api/runs/{run_id}/trace?from=N` | events from index N on, `{"events": [...], "next": M, "status": "..."}` | no |
| POST | `/api/runs` | multipart `file` (ZIP of a run record from a laptop), returns `{"run_id": "..."}` | no |

Polling `trace?from=N` once a second is enough for the live view; no websocket. Files of a finished run are
immutable and get the same caching as job files today. Files of a running run are not cached.

### Where runs live

The bench on the team server writes to one shared `runs/` folder, and the web app on the same machine reads it
(one more subdomain next to the twins). Runs made on a laptop are uploaded with `POST /api/runs`.

## 6. The two extreme baselines

**a) Simplest code solver.** `solvers/s2_stack_baseline` calls `acquisition.run_s2.run` with the episode's scope,
no algorithm change. `solvers/s3_topview_baseline` takes an S2-style stack at 0 degrees and turns it into a mesh with
`heightmap_mesh`. In the viewer the trajectory is a short regular staircase of WD steps.

**b) LLM agent with a prompt.** `solvers/llm_agent`: one solver, one prompt file per task, provider in params
(Claude, GPT or Gemini). Tools:

- the instrument: get, set, execute, move stage, go to region, grab (returns a small thumbnail to the model and a
  frame id; the full frame stays on disk);
- `python`: runs code in a separate process with numpy and scipy, the grabbed frames available by id, and no
  `mlm3` on the path, so the agent can compute a fused image, a height map or a mesh;
- `submit`: hands over the result arrays or the PLY.

Limits in params: maximum tool calls, tokens and instrument time. API keys come from environment variables, never
from the repo. The agent must not get the twin's MCP server directly: it has a `ground_truth` tool and bypasses
the meter. In the viewer the trajectory shows the transcript next to the instrument timeline.

Both produce the same run record, so the same report and the same two viewer modes work for both.

## 7. Relation to the team plan

The team plan for 3.23 (Google Doc "Challenge 3.23: SEM Surface Reconstruction" in the shared Drive) describes one
classical workflow per task and a web app. It fits this design as a special case:

| In the plan | Here |
|---|---|
| S2 focus-stacking baseline on S2-a | `solvers/s2_stack_baseline` (wraps `acquisition/run_s2.py`) |
| S3 tilt series on S3-b, features plus known geometry, then a dense PLY | `solvers/s3_tilt_baseline` |
| Track in-focus fraction, height RMS, P and R, instrument time | columns of the report, the score card in the viewer |
| Report acquisition and processing time separately | `instrument_time_s` and `wall_time_s` in `run.json` |
| Optional: fewer WD steps or views, InLens vs SE2 | the same solver with different `params`; report and compare mode |
| Optional: high-magnification detail for S3 | a parameter or a separate solver, scored the same way |
| Simulator truth only for evaluation | the instrument wrapper blocks truth calls inside solvers |
| S2 view and rotatable S3 model in the web app | result mode |
| First milestone: S2-a and S3-b with a score, web demo on both uploads | `bench.run --seeds smoke` on S2-a and S3-b, result mode |

Three notes from the first S2 numbers in `docs/EXPERIMENTS.md` that the plan does not cover yet:

1. **Height accuracy decides S2, not frame count.** On S2-a (seed 3) the score is 0.948 in focus x
   1/(1 + 1693 nm / 100 nm) x 1/(1 + 33 s / 600 s): the height term costs a factor of 18, the time term 5 %. On S2-c
   the height term costs a factor of 247. "Sharpest frame, its WD is the height" gives the height only to the WD
   step, so the main S2 work is a finer height: interpolate the sharpness peak between frames, sample more densely
   where needed, possibly add stereo or the aBSD.
2. **Fewer images can win at most a few percent.** At 30 to 50 s the time factor is already 0.92 to 0.95 (S2) and
   S3 allows 1800 s. More frames, a smaller WD step, are cheap and can help a lot: S2-b had only 9.6 % of pixels in
   focus with a 2 µm step.
3. **One upload format.** The plan suggests "a ZIP of images with a CSV". `INTERFACES.md` already defines the frame
   set with `meta.json`, and the web app backend reads a ZIP of that. We keep the frame set and do not add a CSV.

Continuous tilt (frames during stage motion) is worth a 10-minute check before anyone builds on it. We have not
seen motion during a frame in the harness code, where a stage move looks like a single timed event.

## 8. v0 scope, phases and owners

### v0: start a solver, see its result

v0 keeps every format of this document (run record, trace event, API paths) and cuts only the implementation:

| Part | v0 |
|---|---|
| Instrument wrapper | A proxy put in place of `s.twin` for the time of `solve()`, the real twin restored before scoring. The `mlm3` helpers (`grab`, `set_kv`, `move_stage`, `goto_region`) and `acquisition/` only use `s.twin`, so `acquisition.run_s2.run(s)` works unchanged |
| Trace | Written from day one. `state` only on frames and after stage moves; other events may leave it empty |
| Thumbnails | Written from day one (cheap), so trajectory mode can come later without re-running |
| Backend | Harness only |
| Diagnostics | S2 height error map only (the scorer already reads `wd_true`). The S3 model coloured by distance comes later |
| Seeds | `smoke` and `dev`, one episode at a time. Parallel runs later, in separate processes (`grab` uses a temp file per process) |
| Solver discovery | `solvers/<name>/solver.py` exports `SOLVER`; `--solver` is the folder name |
| Solvers | `s2_stack_baseline`, `s3_topview_baseline` |
| Report | One script, CSV and markdown |
| Web app | `/api/solvers`, `/api/runs/start`, run list, result screen with the score card. No compare screen (two tabs do), no upload of run records, jobs stay as they are |

### Known gaps in v0

1. **The truth guard is not airtight for code solvers.** The proxy covers `s.twin` only. A solver could still reach
   the truth through `s.sem` (the harness object), `mlm3.sem.score.s3_truth` or `sem_twin.scene3d`. For code
   solvers v0 relies on review plus a grep for `truth`, `s.sem`, `scene3d` and `Twin`. The LLM agent gets an
   airtight guard: its `python` tool runs in a separate venv without `mlm3` (on the team server `mlm3` is on the
   shared venv's path).
2. **S3 runs are slow on the harness.** A tilt series of ten 2048 x 1536 views can take about 20 minutes per
   episode. v0 runs S3 on `smoke` only, and S3 solvers may use smaller frames. A frame bank behind the same
   `Episode` is the likely fix, after v0.
3. **The team server has 8 GB.** One bench worker at a time, through the web app queue.
4. **The LLM agent may score zero.** At thumbnail size the fine texture that shows focus is gone, so the agent must
   compute in `python`. Its v0 goal is a valid submission and a recorded run, not a score.

### Phases

Times are Belgrade, against the timeline in `CONTEXT.md`.

| Phase | What | Owner | Done when | By |
|---|---|---|---|---|
| 0. Bench core | Proxy, `bench/run.py`, run record with trace and thumbnails, report, `solvers/s2_stack_baseline`; one fixture run record for the frontend | bench owner | `smoke` on S2-a writes a run record whose score matches `python -m acquisition.run_s2 S2-a 3 harness` | Tue 24:00 |
| 1. Start and result (v0) | `/api/solvers`, `/api/runs/start`, `/api/runs`, files; start form, run list, result screen with score card; `solvers/s3_topview_baseline` | backend + frontend; bench owner | A solver started from the web app on the team server ends on its result screen, for S2-a and S3 | Wed 14:00 |
| 2. LLM agent | `solvers/llm_agent`, one provider, S2-a `smoke` | agent author | The agent's run appears in the list with a valid submission | Wed 20:00 |
| 3. Trajectory mode (planned) | Timeline, scrubber, agent panel, then live polling | frontend | Both baselines' trajectories viewable | after v0, if time allows |
| 4. Compare, uploads, jobs as runs | The rest of section 5 | backend + frontend | | after v0 |

The research solvers (`s3_tilt_baseline` from the team plan, better S2 height) run in parallel with these phases;
they need only phase 0.

## Consequences

- New folders: `bench/` (episode, instrument wrapper, run, report) and `solvers/` (one folder per solver, each owned
  by its author).
- `acquisition/` and `reconstruction/` keep their contracts and become parts that solvers reuse.
- `INTERFACES.md` gets new sections after the `DECISION` post: Solver, Run record (with the trace event), Bench CLI,
  and the `/api/runs` endpoints. Nothing existing changes.
- The web app backend serves run records next to jobs. A job becomes a run record of solver `reconstruct:<name>`.
- `.gitignore` gets `runs/`.

## Alternatives considered

- **Keep acquisition and reconstruction as the only contract.** Fine for classical pipelines, but an agent or an
  adaptive solver does not fit, and the viewer cannot show how the time was spent.
- **Solver as a function of a fixed frame bank** (offline replay). Fast to evaluate, and worth adding later as a
  backend of the same `Episode` (a frame bank that answers `Grab` from disk). Not the main contract, because the
  agent and adaptive solvers must choose their own frames.
- **Give agents the twin's MCP server.** Fastest to set up, but it exposes the truth and is not metered.
- **Rebuild the instrument state in the client from the list of calls.** Fragile, and every new helper would need
  client code. The bench writes the state instead.
- **A separate static replay page.** Useful without a server, but a second viewer to keep in sync. Not needed now
  that the web app runs on the team server.

## Open questions

1. Who owns `bench/`? Suggestion: the acquisition pair, since the instrument wrapper sits next to their code.
2. Which clock do the organizers use for the secret seeds (harness or twin wall time)?
3. Budget and keys for LLM runs, and which providers we try first.
4. Can the backend and frontend pairs take phase 1 (start and result) by Wed 14:00?
