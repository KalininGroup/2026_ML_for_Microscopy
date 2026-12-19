# Attribution — task 1.17 reproduction

**Provenance.** The files in `evidence/` come from the saved task 1.17 evidence (mini run of 2026-12-17, sources in the project's 1.17
`v4` working folder). Each is a byte-for-byte copy of its saved file, with SHA-256 equal to the saved `SHA256SUMS`, except
`boundary_survival.csv`, which is a reduction (below).

| Staged file | Role |
|---|---|
| `evidence/synthetic_trials.jsonl` | 240 recorded trials of the originally frozen counter (no images) |
| `evidence/positive_control_trials.jsonl` | 240 recorded trials of the supplemental counter (no images) |
| `evidence/synthetic_summary.csv`, `evidence/positive_control_summary.csv` | recorded per-cell rates |
| `evidence/measured_fields.csv` | recorded candidate counts and p / q for 6 held-out fields (candidate counts, not physical counts) |
| `evidence/boundary_survival.csv` | 251 rows: material, position, recorded p and q for both surrogate families, survival flag |
| `evidence/freeze.json`, `evidence/positive_control_freeze.json` | frozen manifests (hashes of unstaged code, settings, seeds) |

`boundary_survival.csv` was derived from the saved `final_boundaries.csv` (SHA-256
`c290fade6b0d695af7503d2859ba7e1edd0ac0b2001444e79441d41ed6406d83`) by dropping the candidate id, area and boundary-contrast columns and
keeping the remaining seven columns unchanged. The 251 rows are in source order.

**Method credit.** Surrogate-data falsification follows Theiler, Eubank, Longtin, Galdrikian and Farmer (1992), "Testing for nonlinearity
in time series: the method of surrogate data", Physica D 58, 77–94. IAAFT surrogates follow Schreiber and Schmitz (1996, Physical Review
Letters 77, 635). Benjamini–Hochberg and Benjamini–Yekutieli multiplicity corrections are used as named in the saved plan. The
counters and analysis code are the project's own and are not redistributed here.

**Not included, by design.** The original AFM acquisition folder, height maps, boundary geometry, label pages, photographs, restricted
files and personal metadata. No machine paths, user names or credentials are staged.

**Replay code.** `replay.py` was written for this package using only the Python standard library.
