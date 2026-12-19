# Attribution — task 1.23 reproduction

**Provenance.** Every file in `evidence/` is a byte-for-byte copy of a file from the saved task 1.23 evidence (finished run of
2026-12-17), whose originals came from the 1.23 working folder of the same project under `out/` and `tables/`. SHA-256 of
each copy equals the digest recorded in that evidence's own `SHA256SUMS`.

| Staged file | Role |
|---|---|
| `evidence/simulation_pairs.csv` | 60 per-pair numeric rows from the saved final run (no images) |
| `evidence/simulation_intervals.csv` | recorded estimates and NumPy pair-bootstrap intervals |
| `evidence/limits.csv` | six recorded preset-limit flags |
| `evidence/headline_check.txt` | the saved independent headline recomputation |
| `evidence/interruption_timing.json` | before/after-interruption timing summary |
| `evidence/baseline3.json` | pure-shift DIC bias rows |
| `evidence/development.csv` | real-frame development diagnostics (no truth), recorded values only |
| `evidence/outside3.json` | single simulated outside-pair check, recorded values only |

**Third-party material.** The outside check used the CC0-1.0 dataset "dic-benchmark-dataset" (data #1), published by the
repository owner ZHAOJH-BUAA on GitHub: https://github.com/ZHAOJH-BUAA/dic-benchmark-dataset. Only two summary numbers derived from
it are carried here; no files from it are included.

**Not included, by design.** The organiser's reference image frames (from which the synthetic pairs were generated), real
TIFF/BMP frames, photographs, the large per-pair result file with crop positions, restricted files and personal metadata.
No machine paths, user names or credentials are staged. The per-pair `load1` column is a machine load average.

**Method credit.** Compiled cubic B-spline IC-GN DIC (31 px subsets, 8 px grid) and the hybrid flow/DIC method are the project's
own code, not redistributed here.

**Replay code.** `replay.py` was written for this package using only the Python standard library.
