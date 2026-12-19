# Session: PC 2 - plan approved, unified simulator, re-checks, Nanosurf dataset

- Checkpoint: 2026-12-15T14:27:40+01:00
- Tool: Claude Code (session "GrillMeHack", PC 2)
- Task / plan: [milestone plan](../plans/2026-12-15-milestone-plan.md)

## Outcome

- Completed: the user decided on the critique and approved the milestone plan with changes; scope recorded as
  [ADR-0003](../decisions/0003-scan-copilot-scope-and-working-mode.md).
- Completed: `scripts/afm_sim.py`, one numba feedback loop replacing the three prototypes (written by a subagent,
  self-check rerun by this session).
- Completed: re-check of the unverified claims and two follow-up questions (speed papers, FRC objections and
  alternatives): [novelty re-check](../concepts/novelty-claims-recheck.md).
- Completed: first look at the Nanosurf 1.12 data: [dataset page](../concepts/nanosurf-roughness-silicon-dataset.md).
- Not started: P0.1 (shared interfaces in `copilot/`), the metric bench (Q1c), PC 3 setup. PyTorch on PC 2 is
  still unverified.

## Decisions and findings

- User decisions: [overview, "Amendments after the critique"](../plans/2026-12-15-scan-copilot-overview.md):
  two signals (tip event, quality alarm); quality in two parts with the reference-free part chosen by experiment;
  transformer in parallel, not on the never-dropped list; agent sessions in parallel, nothing cut in advance;
  results reported twice; overnight mode; package folder `copilot/`; a shared network drive and a third PC with the
  same hardware are available.
- Per-pixel speed planned from the previous line is published (Nguyen 2025). Ours differs by using the error
  signal, a fixed line time and the link to tip state and quality; use their rule as a baseline.
- FRC on AFM exists for averaged biomolecules; its objection there (very high SNR, tip-limited) does not hold near
  SNR 1, but a cutoff from repeats measures reproducibility, not resolution.
- Nanosurf data: roughness is 2.4-3.7 times the trace/retrace noise in all 40 files; line-offset jumps of 0.5-1 nm
  are the largest disturbance; even/odd-line splits and noise-floor fits do not fit this data; no sweeps, no tip
  change, no labels; the mode is WaveMode, not contact mode.
- Blind-test CSV has no tip or surface columns (read in `code/evaluation/blind_submit.py`); the challenge text has
  no download link for the blind-test package.

## Evidence and validation

- Run by this session on PC 2, 2026-12-15: `scripts/afm_sim.py` self-check "all checks passed" (9 s);
  `scripts/auburn_fast.py` self-check passes afterwards (official output bit-identical); `scripts/villarrubia.py`
  and `scripts/auburn_pid.py` self-checks pass.
- Not re-checked by this session: the research agents' readings of papers; the dataset agent's per-file numbers
  (one detail figure was looked at and is consistent).
- No commit was made between 12:57 and this checkpoint; everything goes out with the sync that follows.

## Working state at checkpoint

- `main`, level with `origin` before this checkpoint's commit.
- Outside the repo on PC 2: Nanosurf data and the exploration folder (paths in PC 2's `CLAUDE.local.md`).
- Running processes or agents: none.

## Handoff

Next: P0.1 shared interfaces in `copilot/` with the end-to-end test (both people together), then the metric bench
(Q1c) on `afm_sim`, calibrated to the Nanosurf numbers on the dataset page. Open with the user: roles A and B, who
looks after PC 3, questions to the organiser and to Nanosurf, PyTorch check on PC 2.
