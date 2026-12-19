# 0006: Exam mode: evaluate what we hand in, as the organisers run it

Date: 2026-12-16
Decided by: proposed by Boris, for the reviewer-merger and Nemanja to approve
Status: proposed. Builds on ADR 0005 (seed split, `bench.eval`). `INTERFACES.md` does not change.

## Context

The organisers published how they evaluate 3.23 (MLM3_Challenges `sem_3d_surface/README.md`, "Final evaluation",
and `sem_3d_surface/evaluate.py`, commit 0a7f657):

- We hand in a Git repository with `solution.py`: `solve_s2(session) -> dict(image, focus_wd_mm, height_um)` and
  `solve_s3(session, out_path)`, pinned requirements, weights if any, a short README.
- They run it on 3 secret seeds per task on option A, the EDMORE SEM twin, with their `evaluate.py`: one process per
  seed, `open_session(task, seed)`, a guarded session (no truth; `TwinProbe` and `TwinColumn` are allowed), a
  wall-clock limit of 1.5 h per seed, scoring with `mlm3.sem.score`.
- On the twin, `clock_s` is wall time, with each grab counted at its scan time (`AP_FRAME_TIME`) instead of the
  twin's rendering time. Our own computation between frames costs score. On the harness it costs nothing.

ADR 0005's `bench.eval` measures something else: a solver from `solvers/` on the harness, through our instrument
proxy, which saves every frame. That is a good fast proxy, but not the exam.

## Decision

1. **The team's `solution.py` at the repo root is the hand-in** (added in PR #54/#55: S2 via `solvers/s2_bottom_up`,
   S3 via `acquisition/run_s3.py`), with the team's pinned `requirements.txt`. Exam mode adds nothing to the
   requirements: it runs the organisers' `evaluate.py` and their twin, which are installed as their README says.
   This PR adds only the S2 aperture guard to `solution.py` (point 4 of the findings). At the root because
   `evaluate.py` puts the solution's folder on `sys.path`, so `acquisition/`, `reconstruction/` and `solvers/` import
   as they are.
2. **`python -m bench.eval --mode exam` evaluates `solution.py` as the organisers do**, on our seed split:
   - every episode calls the organisers' own `run_seed` from their `evaluate.py` (session, guard, limit check,
     deliverables, scoring). The only change to their code path is the port: one SEM twin per worker, started and
     stopped by the bench, instead of one twin on port 8300;
   - the seeds of one worker run one after the other on the same twin process, as theirs do;
   - no instrument proxy and no frame saving during the solve (they would cost wall time, which is score here). Only
     the grabs are counted;
   - an episode is stopped after the organisers' limits (600 s to open the session, the 1.5 h limit, 900 s to score)
     and scores 0;
   - the run fails if the session did not run on the twin. `evaluate.py` quietly falls back to the harness when no
     twin answers on its port;
   - output: the same run records and `summary.json` / `summary.md` as the proxy mode, so `--baseline` works across
     runs of the same mode.
3. **The primary metric is exam mode on the twin**: `--seeds val-fast` (or `val`) for choosing between methods,
   `--seeds test` for the final numbers in the summary and the paper. A change counts as an improvement when exam
   mode says so, paired (`--baseline`), on val-fast.
4. **The harness (proxy mode) is a debugging tool**: deterministic, with truth diagnostics (height error maps) and
   the trace viewer, and fast for sweeps. Its numbers can differ a lot from the exam (S2 0.064 against 0.022 below).
   **Any harness number in a report, a PR, the experiment log or a Slack post must be labelled as harness.**

## Acceptance (measured, S2-a)

S2-a, val seeds 800, 802, 806, `solution.py` with the current solver, GPU machine (shared, 192 cores):

| Run | Seed 800 | Seed 802 | Seed 806 | Mean |
|---|---|---|---|---|
| A: the organisers' `evaluate.py` as is, one twin on port 8300 | 0.1560 | 0.0192 | 0.0047 | 0.0600 |
| B1: exam mode, 1 worker | 0.15604 | 0.01924 | 0.00467 | 0.0600 |
| B2: B1 again | 0.15606 | 0.01924 | 0.00467 | 0.0600 |
| C: exam mode, 3 workers at once | 0.15587 | 0.01880 | 0.00479 | 0.0598 |

- Exam mode gives the organisers' numbers (A against B1: equal to the 4 decimals they print).
- Repeating a run changes the score in the 5th decimal (instrument time 41.1 to 41.3 s): wall time is not exactly
  repeatable. In-focus fraction and height RMS were identical.
- With 3 workers at once the score moved by up to 0.0004 (2 % on seed 802), and the height RMS by up to 25 nm: the
  twin's frames are not exactly the same under parallel load. Small against the differences between methods we care
  about, but compare runs made with the same number of workers.
- Instrument time is 41 to 42 s for 7 frames in every run: most of it is the frames' scan time, our computation adds a
  few seconds (the S2-a solve took 41 to 51 s of wall time).

## Baseline in exam mode (val-fast)

Measured with the solver that was our default before PR #55, `s2_subframe_fit` (Petar's fixed stack and
reconstruction), handed in through a `solution.py` of the same shape, with the 20 um aperture. **The new default
(`s2_bottom_up`) needs its own exam baseline**; these numbers are the reference it should beat. Seeds 800 to 809,
6 workers x 4 threads on the GPU machine, batch wall time 1018 s, 40 episodes, none failed:

| Task | Exam (twin) | Harness (ADR 0005) | In focus, exam | Height RMS (nm), exam | Instrument time (s), exam | Wall per episode (s) |
|---|---|---|---|---|---|---|
| S2-a | 0.077 | 0.123 | 0.66 | 1822 | 41.7 | 62 |
| S2-b | **0.003** | 0.125 | **0.08** | 2147 | 70.1 | 110 |
| S2-c | 0.006 | 0.005 | 0.93 | 14345 | 58.8 | 134 |
| S2-d | 0.002 | 0.003 | 0.33 | 15369 | 133.0 | 281 |
| **S2** | **0.022** | 0.064 | | | | |

Per seed, S2-a on the twin: 0.155, 0.009, 0.019, 0.143, 0.008, 0.065, 0.005, 0.162, 0.010, 0.198 (800 to 809).

- **The tin balls fall apart on the twin, S2-b completely** (in focus 0 to 0.47, mostly below 0.1). Petar's fixed
  stack for S2-b covers +8 to -2 um around the starting WD, with a depth of field of about 2 um, and the twin's
  starting WD is off by N(0, 4 um) per seed, so the stack mostly misses the surface. The fixed S2-a stack fails on 6
  of 10 seeds for the same reason.
- Of the four tin-ball seeds that failed on the harness (801, 805, 808, 809), 801 and 808 fail on the twin as well,
  805 is partly in focus (0.065) and 809 is the best seed on the twin (0.198). 802, 804 and 806 fail on the twin only.
  So the failures follow the per-seed focus error of each backend, not the specimen.
- Paper is about the same on both (far from good on both, see the S2-d analysis).
- Instrument time is the frames plus a few seconds of our computation (S2-a: 41.7 s for 7 frames).
- Conclusion: the fixed WD range is now the biggest loss on the exam. Finding the surface first (a coarse, cheap pass,
  as `adaptive_focus_stack` starts to do) matters more than anything in the reconstruction.

## Findings

- **The twin does not start at the 20 um aperture.** In our runs it started at 7 um, and S2 scores 0 below 20 um.
  The harness starts at 20 um, and none of our solvers set the aperture, so every S2 result of the current solver
  would have scored 0 in the final evaluation. In the team's `solution.py`, `s2_bottom_up` sets 20 um on its tin-ball
  path (S2-a, S2-b), but its paper path (S2-c, S2-d) calls `acquisition/run_s2.run`, which does not: paper would
  have scored 0. `solve_s2` now enforces the rule in code for every solver, not by convention: before the solver it
  puts the 20 um aperture in if the current one is smaller; during the solve `session.twin` refuses any
  `DP_APERTURE` / `AP_APERTURESIZE` setting below 20 um before it reaches the microscope; after the solve it checks
  the aperture again and restores 20 um if needed. The proxy mode has the same rule since Nemanja's twin backend in
  main (an S2 run cannot use or end on an aperture below 20 um). S3 is not affected (it uses 60 um on purpose).
  With the guard, S2-a seed 800 scored 0.1560 with `s2_subframe_fit`, as without it, and 0.1814 with the team's `s2_bottom_up` (34 frames, 59.5 s of instrument time).
- **The twin's starting focus is off by N(0, 4 um) per seed** (`mlm3.sem.api.Session`, as the harness's hidden
  offset). Anything that assumes the starting WD is the stub surface (fixed stack ranges, a known substrate height)
  carries that error.
- **`TwinProbe` and `TwinColumn` are allowed** in the exam (the probe size at a given defocus). The bench's proxy mode
  refuses them; it is stricter than the exam there.
- **Brightness and contrast change the image on the twin**, not on the harness (ADR 0005), so they can only be tuned
  in exam mode.

## Resources

- One worker is one twin plus one solver process: about 5 GB at peak on paper, and 2 x `--threads` cores. Default
  workers: min((RAM - 2 GB) / 5 GB, CPUs / 16).
- Wall time is score on the twin, so machine load changes the result. Keep the machine quiet, use few workers, and
  compare runs made with the same number of workers (see the acceptance table for the effect).

## Consequences

- To try a new method on the exam: make it a solver, point `solve_s2` (or `solve_s3`) in `solution.py` at it, run
  `python -m bench.eval --mode exam --baseline <earlier exam run>`. Each run record names the solver the hand-in
  used (`hand_in_solver`, read from the `_solver("...")` call in `solution.py`).
- The organisers' check itself: `python $MLM3/sem_3d_surface/evaluate.py --solution solution.py --task S2-a --seeds
  800 802` with a twin on port 8300.
- MLM3_Challenges must be at a commit with `sem_3d_surface/evaluate.py` (0a7f657 or later). EDMORE stays at v0.4.2.

## Alternatives considered

- **Copy the organisers' evaluation logic into the bench.** It would drift from theirs. Importing their file keeps it
  the same code.
- **Run their `evaluate.py` unchanged, one twin on 8300.** Exact, but one episode at a time: about 40 x 2 to 6 min for
  val-fast. Kept as the reference check.
- **A twin per episode instead of per worker.** Cleaner state, but not how they run it, and slower.

## Open questions

- Their GPU and CPU are not ours, so our wall time is only an estimate of theirs.
- S3 in exam mode is wired (`solve_s3`) but not evaluated yet: an S3 episode takes minutes to tens of minutes.
