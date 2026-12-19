# Outputs of the earlier method

The files in this folder were made with the method as it was before 2026-12-17. They are kept for the record. They
are not results of the current method, and their numbers must not be quoted as current.

The earlier method:

- Evidence: `[filters] compare = "restored"` or `"per_pair"`. A free 11 x 11 filter was fitted per frame (or per
  pair of frames), plus a separate smear-only fit, so `free` and `smear` were two different lists.
- Fringe-strength check: smear tried along the simulator's drift direction (0.6 rad).
- Rules: seven, in the order defect, fringe_step, fringe_offset, drift, step, beam, faint.
- Model: one model tuned on the 600 synthetic tuning recordings (no cross-validated ensemble).

The current method (`config/config.toml`, `config/cv/`): `[filters] compare = "parametric"` (one named
transformation per pair of frames, `src/origin/parametric.py`; one list stored as both `free` and `smear`), 12 smear
directions in the fringe-strength check, six rules (no "faint"), and the 5-model cross-validated ensemble.

| File | What it is | Why it is here |
|---|---|---|
| `filter_moments.csv`, `filter_moments.png` | Contrast, shift, size and stretch of the fitted free 11 x 11 filters, focus vs astigmatism steps (`scripts/experiments/filter_moments.py`) | Reads the free 11 x 11 filter of the earlier method (`origin/restore.py`). The current method fits no such filter, so the question does not apply to it. The script now writes here. |
| `joint_fit.md` | A comparison of a "joint fit" variant of the 5 restoration filters with the per-frame fit | Compares two variants of the earlier restoration method; neither is the current method. No script for it is in this repository (it was made in a separate experiment copy). |
| `hidden_drift_cases.png` | Frames of 4 unlabelled challenge recordings that the earlier method called "hidden drift" | No script in this repository makes it, and its choice of 4 recordings cannot be reproduced. The current method calls 11 challenge recordings "drift missing from the stage log" (see `reports/verdicts.csv`). |
| `error_analysis.md`, `errors_*.png` | The earlier error analysis, with hand-written explanations of each failure mode | The explanations (for example "the measurement breaks" in graphene at 80 kV, and the faint rule) describe the earlier method. `scripts/experiments/error_analysis.py` was re-run with the current method and wrote a new `reports/error_analysis.md` and new `reports/errors_*.png`, with mechanical groups only. |
