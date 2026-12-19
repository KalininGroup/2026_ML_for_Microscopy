# Session: Grilling session, scan co-pilot overview

- Checkpoint: 2026-12-15T12:57:11+01:00
- Tool: Claude Code (PC 2)
- Task / plan: [scan co-pilot overview](../plans/2026-12-15-scan-copilot-overview.md)

## Outcome

- Completed: a question-by-question interview (33 questions, 6 rounds) that turned "3.10 main, 1.12 side" into one
  project idea, the scan co-pilot. Each decision was accepted by the user in the session.
- Partially completed: the assembled overview was handed to the user for a final read; the user has not confirmed
  it as a whole yet (the user asked for a git sync next).
- Not started: the detailed milestone plan for two people; any implementation.
- Attempted, not finished: PyTorch in `microhack` on PC 2 (see below).

## Decisions and findings

- All decisions: [overview](../plans/2026-12-15-scan-copilot-overview.md). Main changes against the earlier plan:
  story first instead of score first; 1.12 is no longer a side project but the quality score inside the co-pilot;
  the decision guide's go/no-go checkpoints are replaced by targets.
- Auburn spec read in full (spec, tip-model, twin and harness notes): no action channel in the scored API, blind
  test strips the sample type, tau from 40 clean scans, latency floor from unobservable double tips
  ([Auburn tip emulator](../concepts/auburn-tip-emulator.md), section "Spec facts").
- Open data and blind-tip-reconstruction code surveyed by a subagent
  ([page](../concepts/open-spm-data-and-btr-code.md)); second-hand, not re-checked.
- Anthropic award wording on the awards page: "Three Anthropic awards: Overall Winner, Overall Runner-up, and The
  best agent-driven instrument project". No eligibility text on the awards, home, sponsors or organiser Q&A pages
  (fetched by a subagent, 2026-12-15).
- University cluster: facts from another session of the user, login failed, and the user says it is down for
  maintenance; not used ([page](../concepts/university-cluster.md)).
- Failed approach: `pip install torch==2.14.1+cu126` breaks any script that mixes torch and numpy BLAS (two OpenMP
  runtimes). Removed again. The conda-forge CUDA build installs cleanly in a dry run; the first real install was
  stopped by the host for low memory before it changed anything ([gotchas](../gotchas.md)).

## Evidence and validation

- Run in this session on PC 2: `scripts/dt_feedback.py` self-check passes after the pip wheel was removed (twice)
  and after the stopped conda install; `scripts/auburn_fast.py` self-check passes after the removal (with
  `AUBURN_ROOT` set in the shell). `conda list` after the stopped install showed no torch package.
- Not verified: the user's own run of the conda-forge install; torch together with numpy and numba; the dataset
  licences and formats in the survey; ColabBTR's speed.
- No project code was written. `environment.yml` is unchanged.

## Working state at checkpoint

- Repository `MicroHack_3`, branch `main`, HEAD `3db6e07` before this checkpoint's commit.
- Uncommitted before the sync: KB pages only (concepts, gotchas, plans, project overview, this snapshot).
- Outside the repo, PC 2 session scratchpad (may be cleared): a torch/numpy/numba check script and the env export
  taken before the PyTorch attempts. The check is described in [gotchas](../gotchas.md).
- Running processes: none started by this session.

## Handoff

1. User reads and confirms (or corrects) the [overview](../plans/2026-12-15-scan-copilot-overview.md).
2. Then: write the detailed milestone plan (2-4 h milestones, two people in parallel, merge session after each),
   and record the confirmed scope as an ADR.
3. In parallel, PC 2: verify PyTorch as described in [gotchas](../gotchas.md), then add it to `environment.yml`.
Blockers: none. Open: who takes which half of the work; Nanosurf data access after the official start.
