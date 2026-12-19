# Session: PC 2 onboarding, DTMicroscope twin probed

- Checkpoint: 2026-12-14T14:25:14+01:00
- Tool: Claude Code (PC 2)
- Task / plan: [project setup](../plans/2026-12-11-project-setup.md)

## Outcome
- PC 2 onboarded: conda env `microhack` created from `environment.yml`, untracked `CLAUDE.local.md` written,
  DTMicroscope cloned to a data drive outside the repo. Setup plan rows 6 and 7 done.
- AFM twin read (source) and measured on PC 2 for training-data use; findings in
  [digital twins 2026](../concepts/digital-twins-2026.md), section "Using the twin for training data".
- Tour notebook `scratches/DTM_Test.ipynb` made portable: it picks the DTMicroscope clone from a per-PC
  `_candidates` list. Its double-tip text was corrected.
- Not done: reading the Miro challenges; project goal, scope and first milestone are still undefined.

## Decisions and findings
- Convention (user, 2026-12-14): sample data stays outside the repo, on a data drive, as on PC 1. See
  [patterns](../patterns.md). No ADR (setup choice, easily reversed).
- The twin replays a real Asylum MFP-3D recording and applies one of three filters (blunt tip, double tip,
  feedback loop). It emulates no specific instrument and cannot generate surfaces.
- For datasets: skip the server; the filters are plain functions on any 2D array. Upstream `real_PI` takes
  7.8 s per image; the numba version in `scripts/dt_server.py` takes about 18 ms in-process.
- Two earlier RMSE claims were mostly constant z offsets (double tip, PID with `dz`): corrected on the concept
  page. Level or mean-subtract images before training, or the artefact class leaks through the offset.
- Tip parameters are relative to each image (pixels, z range), not physical. Only 17 real height maps exist.
- The non-activated-env BLAS crash also occurs on PC 2; multi-line `conda run ... python -c` fails there. See
  [gotchas](../gotchas.md).
- Failed approach: a plain `git pull` with uncommitted KB edits is refused when PC 1 touched the same files.
  Stash, pull, pop worked twice; the notebook conflicted once and was resolved by re-applying three cell edits.
  Committing through `/git-sync` before pulling avoids this.
- Hackathon site re-read: no stated 2026 theme; judging quote confirmed. See [project overview](../project-overview.md).

## Evidence and validation
- Observed 2026-12-14 on PC 2: `scratches/dtm_probe.py` output (speeds, offsets, data inventory); all 14 code
  cells of `scratches/DTM_Test.ipynb` passed in a headless run, in server mode (against `scripts/dt_server.py`)
  and in in-process mode, last with data from the D: clone.
- User report 2026-12-14: "everything works" on PC 2 (taken to cover running the notebook in their editor).
- Not verified: `scripts/dt_feedback.py` (PC 1's feedback and Z-piezo model) was not run on PC 2; cause of the
  BLAS crash; sample material of `dset_spm1.h5`; site claims beyond the pages read.

## Working state at checkpoint
Repo `main` at `6f318b8`, two commits behind `origin/main` (`e90b565`). Uncommitted: this checkpoint's KB files,
`knowledge_base/patterns.md`, `scratches/DTM_Test.ipynb`, new `scratches/dtm_probe.py`. `/git-sync` follows
this checkpoint. No processes running.

## Handoff
Next: read the Miro challenges with the user and file them in the KB, then define project goal, constraints and
first milestone. If the choice is a model trained on twin data, build a generator on the filter functions
(in-process, levelling, own noise and drift, tip in nm, own surfaces); check `scripts/dt_feedback.py` first.
Relevant files: [current task](../current-task.md), [digital twins 2026](../concepts/digital-twins-2026.md),
`scripts/dt_server.py`, `scripts/dt_feedback.py`, `scratches/DTM_Test.ipynb`.
