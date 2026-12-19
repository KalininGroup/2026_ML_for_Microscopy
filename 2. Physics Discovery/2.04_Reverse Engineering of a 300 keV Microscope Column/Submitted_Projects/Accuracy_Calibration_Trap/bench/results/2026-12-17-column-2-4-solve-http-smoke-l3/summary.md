# Challenge 2.4 (`L3 / design_dev Seed 210`) — Live Loopback HTTP `solve.py --url` Smoke Summary

> Digital-twin disclosure (`B-8`): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / `emtwin` `ColumnOracle` simulator (`82263a15a1d7be477c970e7fa24680b154ec2aea`) (`FakeSentinelColumnOracle` in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Tested Commit:** `360ce3063ba0c8b7dce84e6a56c1778a963f0e08`
- **Default L3 Arm:** `l3_rk4_fixed_sweep` (`c_L3 = 1.0067391996880706`)
- **Frozen `column_l3.py` SHA-256:** `af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653` (unchanged)

| Check (`L3 design_dev Seed 210`) | CLI Overrides | Startup Fallback | Images | Weighted Full Acq (`% of 3,000`) | Client Wall (`s`) | File Mode | Total | Accuracy | Interval | Ident (`W/C/N`) | Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Live HTTP `solve.py --url` | `none` | `0.054 s` (`52` `not`) | `150` | `53.033` (`1.77%`) | `280.152` | `0o644` | `0.8244` | `0.8287` | `0.8181` | `22 / 17 / 13` | `0` |
| Short-Deadline Fallback | `--time-limit 60` | `0.053 s` (`52` `not`) | `0` | `0.000` (`0.00%`) | `0.957` | `0o644` | `0.4023` | `0.3459` | `0.4869` | `0 / 0 / 52` | `0` |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
