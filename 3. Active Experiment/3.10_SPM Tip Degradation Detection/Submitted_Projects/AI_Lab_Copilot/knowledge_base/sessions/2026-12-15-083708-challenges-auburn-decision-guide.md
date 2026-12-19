# Session: Challenges filed, Auburn emulator, 3.10 + 1.12 decision guide

- Checkpoint: 2026-12-15T08:37:08+01:00
- Tool: Claude Code (PC 1)
- Task / plan: [decision guide 3.10 + 1.12](../plans/2026-12-14-decision-guide-3-10-1-12.md)

## Outcome

- Completed: 62 challenges ingested from the user's Miro CSV export
  ([challenges](../sources/2026-12-14-hackathon-challenges.md), raw in `raw/2026-12-14-miro-challenges.*`).
- Completed: survey of other twins per shortlisted challenge
  ([digital twins 2026](../concepts/digital-twins-2026.md), section "Other twins per challenge").
- Completed: Auburn 3.10 emulator downloaded, tested, profiled and sped up
  ([Auburn tip emulator](../concepts/auburn-tip-emulator.md)). New `scripts/auburn_fast.py`, `scratches/Auburn_Tour.ipynb`.
- Completed: subagent decision guide for combining 3.10 and 1.12, with experiment `scratches/qexp_3_10_vs_1_12.py`.
- Unresolved: project topic. Not chosen.

## Decisions and findings

- Claude's recommendation to the user (not a team decision): 3.10 main; 1.12 only as a side demo with real silicon data;
  fallback 2.10; 3.1 only as a hedge; drop 1.20, 1.23, 3.8. Build both on tip-shape estimation, not a generic quality score.
- Generic image-quality metrics measure the sample more than the tip (surface confound 3.6-29x the tip shift);
  double tips are invisible to them; trace-retrace mismatch carries no tip signal in the emulator (same kernel both ways).
- DTM cannot model a mid-scan tip change (one modification per image).
- Organisers' 3.10 baseline misses 38/40 degraded val scans at FAR 0: large headroom.
- Failed approach: running `python.exe` directly crashes in `numpy.polyfit` (0xc06d007f); use `conda run` ([gotchas](../gotchas.md)).

## Evidence and validation

- Auburn zip SHA-256 matches the challenge text; emulator unit tests 93/94 (one POSIX-only permission assert).
- `scripts/auburn_fast.py` `__main__` self-check: bit-identical to originals; dilation 9-31x, baseline stream 3.3x faster.
- `scratches/Auburn_Tour.ipynb` ran headless (all cells pass); 50-scan val scoring reproduces the organisers'
  `baseline_t009_scores.json` (tau, FAR, latency, macro-F1).
- All historical (2026-12-14); nothing re-run at this checkpoint.

## Working state at checkpoint

- Repo `MicroHack_3`, branch `main`, HEAD 7ca2fe1. All of this session's work uncommitted (see `git status`);
  `scratches/DTM_Test.ipynb` change predates the session (user's).
- `environment.yml` gained `cryptography`; env updated on PC 1 only.
- External: `../HackathonNSF_ext/auburn/tipdeg.zip` and extracted `src/` on PC 1 only. Blind-test package not downloaded.
- No running processes.

## Handoff

Next: team picks the topic using the decision guide (Tuesday checkpoints: email Nanosurf for 1.12 silicon data, ~2 h quick tests).
PC 2 before using the emulator: `conda env update -n microhack -f environment.yml --prune`, extract the zip to
`../HackathonNSF_ext/auburn/src` (or set `AUBURN_ROOT`). Ask the organisers before publishing `auburn_fast.py` (mirrors their code; no code license in the zip).
