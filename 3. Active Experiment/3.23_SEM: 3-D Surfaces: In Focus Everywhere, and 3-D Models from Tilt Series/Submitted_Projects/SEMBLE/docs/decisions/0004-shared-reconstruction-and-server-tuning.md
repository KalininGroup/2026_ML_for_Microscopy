# 0004: One reconstruction code for the web app and the bench, tuned on the server's SEM

Date: 2026-12-15. Decided by: proposed by Nemanja, for Boris, Bojana and the reconstruction owners to confirm.
Status: **proposed**. `INTERFACES.md` does not change.

## Context

The web app now has two parts on one server (`webapp.<domain>`):

- **Upload** (steps 1 to 3): a user uploads a frame set and gets a height map or a 3D model. `server/app/pipeline.py` is meant to call `reconstruction/`, which does not exist yet, so it returns mock results.
- **Bench runs** (`#/run`, Boris, ADR 0003): a solver drives the simulator and is scored. The baselines call `acquisition/run_s2.py` and a top-view S3 script.

Both need the same algorithm. If each part grows its own copy, they will give different numbers and we will fix every bug twice.

## Decision

1. **One algorithm per task, in `reconstruction/`**, exactly as `INTERFACES.md` already says: `reconstruction/s2.py` and `reconstruction/s3.py`, pure functions from frames and meta to a result. They never call the instrument.
2. **Acquisition stays in `acquisition/`.** `run(s)` acquires, calls the reconstruction function, and returns what the scorer needs (also already in `INTERFACES.md`).
3. **A bench solver is a thin wrapper** around `acquisition.run_s2.run` and its S3 equivalent, plus recording and scoring. **The upload job calls the same reconstruction function** on the uploaded frames. Same code, same numbers. Until `reconstruction/` exists, `run_s2.py` keeps its inline placeholder.
4. **Fitting and optimisation run on the team server's SEM.** Sweeps (step size, number of frames, sharpness window, sub-frame focus fit, S3 view choices) run as bench runs on the server, on practice seeds 0 to 999 only. Secret seeds (1000 and above) are refused. We measure score, in-focus fraction, height error, instrument time and wall time, and keep what improves them.
   - Default backend: the harness, in-process on the server (`mlm3`). It does not move anyone's stage and runs in the bench queue.
   - The two shared twins (`twin1`, `twin2`) are for final checks and for anything the harness cannot do. Say so in Slack first, because acquisition uses them by hand.
5. **Handover.** When the reconstruction and acquisition owners finish their versions, they replace ours behind the same function names, by PR. Each one is scored against our baselines with the same bench runs, and merges only if the score is not worse (or the time is clearly better).
6. **Algorithms only, no ML for now.** The goal is the best score for the least instrument time, and fast code.

## Consequences

- **Reconstruction owners:** write to the `INTERFACES.md` signatures. Your code is tested by bench runs and by uploads without changes.
- **Boris (bench):** solvers stay thin. The algorithm itself goes into `reconstruction/`. His "jobs as runs" idea (ADR 0003, phase 4) is how the upload job later shows up in the run list.
- **Nemanja and Bojana (web app):** `pipeline.py` calls `reconstruction.s2.reconstruct` and `reconstruction.s3.reconstruct` when they land. The mock stays until then and stays labelled as mock.
- **Server limits.** 4 CPUs and 8 GB, shared with the twins. One bench run at a time (own queue, at most 5 waiting). An S3 harness run can take about 20 minutes and 2 GB, so sweeps use small frames and a few seeds first.
- **Instrument time:** sweeps must report it per run. A faster algorithm that costs more instrument time is not a win.

## Alternatives considered

- **Separate code for upload and bench.** Faster to start, but two answers for the same input.
- **Tune on the twins only.** More faithful, but they are shared and slow, and a sweep would block acquisition.
- **Tune locally.** Everyone needs `mlm3` and EDMORE installed, and results differ between machines. The server is one place.

## Open questions

1. Which of the two twins, if any, can be reserved for sweeps?
2. Do we cap a single sweep (for example 30 runs or 2 hours) so one person cannot hold the queue?
3. Who owns `reconstruction/s2.py` first? The acquisition and reconstruction people need to agree on that in Slack.
