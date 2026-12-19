# 3.15 · Recorded-result replay (WaveMode lag diagnostic and failed model gate)

**Scope:** Paired forward/backward scan diagnostics across `11` real maps (`3` fixed development, `8` held out) and an exploratory `7`-map filename-angle comparison (`4` at `>=100°` vs `3` at `<100°`, `18` exact size-stratified permutations).

**Key results and preserved negatives:**
- **No faster WaveMode setting is validated.**
- **Lag vs following-error trade-off (model gate FAIL):** On the `8` held-out scans, the first-order integral-feedback model (`tau = 2.116 ms`, line-bootstrap 95% CI `1.847–2.387 ms`) reduces normalized **lag** MAE (`0.730` vs `1.435` for the `slope_speed` baseline and `1.707` for `constant`), **but worsens following-error MAE** (`1.149` vs `0.269` for `slope_speed` and `0.309` for `constant`) and **combined normalized MAE** (`0.940` vs `0.852` for `slope_speed`). It fails both the predeclared `>=20%` combined improvement rule and the both-target rule.
- **Confounded exploratory angle association:** Across `7` angle-named maps, aligned forward/backward RMS is `5.686` vs `2.074 nm` (`2.74x`, size-stratified effect `3.537 nm`, exact `p = 0.111`), absolute lag is `55.922` vs `32.965 nm` (`1.70x`, `p = 0.056`), and slope-matched absolute difference is `6.125` vs `2.963 nm` (`2.07x`, `p = 0.056`). Filename `deg` semantics are unconfirmed, settings/sites co-vary, and `7` maps do not establish cause.
- **Recorded-scan checks and measurement limits:** Stored orientation beats mirrored correlation on `11/11` scans (correcting an earlier reversed backward-channel bug). Aligned RMS is `<=10 nm` (`max 7.497 nm`) and high-frequency noise is `<=2 nm` (`max 0.377 nm`) on `11/11` recorded scans, while Z drift cannot be isolated from a single scan and no controlled multi-speed series exists.

## Offline check (no external data or third-party packages)

Requires Python 3.10+ (standard library only). Works from any working directory, including under `python3 -O`:

```sh
python3 -B replay.py
python3 -OB replay.py
```

`replay.py` verifies the SHA-256 digests of `heldout_predictions.csv` (8 rows), `angle_scans.csv` (7 rows), and `scan_diagnostics.csv` (11 rows), recalculates all predictor and baseline normalized MAEs, re-evaluates the model gate (`FAIL`), enumerates all `18` exact size-stratified permutations for all four angle outcomes, checks the `11/11` orientation and recorded-scan limits, and prints `PASS 3.15 ...`.

## Deeper rerun with authorized Nanosurf scans

The raw Nanosurf `.npz`/`.json` polymer maps are restricted and stay outside this package (permission required before redistribution). With authorized local copies placed in `../pack/` inside an isolated `work2` copy outside Git, using Python 3.12+, `numpy`, `scipy`, `matplotlib`, and `pytest`:

```sh
bash run_all.sh
python3 fit_model.py
python3 angle_analysis.py
```

For the repo's separate synthetic smoke model (arbitrary units only, distinct from the local `work2` real-scan diagnostics), run from the repository root:

```sh
python3 -B shared/nanosurf/t315_317_smoke.py
```

## Immutable original sources and SHA-256 digests

Compact public-safe CSV files use anonymized scan IDs (`scan_01`–`scan_11`, LF endings) derived from the immutable `work2` analysis outputs (earlier accidentally edited `work` folder excluded):

| File | Role | SHA-256 |
|---|---|---|
| `315/work2/model_predictions.csv` | Immutable per-scan held-out predictions (8 rows) | `d0bbe9721fa417db6ca3585447ceb0b561582476d407bab082777eeb99533c78` |
| `315/work2/model_summary.json` | Immutable fitted model & gate summary | `dd66c7a1b4d754a90d8da7c5837969f056589e97e22d89fc17b73ccbfe5c7ff7` |
| `315/work2/angle_scans.csv` | Immutable 7-map angle subset table | `8f580475fa862ce4e442d0eea414c4f8d360884205e5100532a7f14d8f70a9f7` |
| `315/work2/angle_effects.json` | Immutable exact-permutation summary | `6b6532cba8eed9315c5268df9c542119ede7f03fa3e2df5da3cef203cf66d481` |
| `315/work2/real_metrics.csv` | Immutable 11-scan diagnostic table | `17937cc9721ee0936547a769fbf7a2a7bc7dd7eec86bfdbf56c718e8fd6c42b5` |
| `315/work2/fit_model.py` | Existing held-out fitting & scoring script | `c5630c25dfe35467c89cb11f7cbbd8c0abb36f3f397bb79d55ce0fe73ea17144` |
| `315/work2/angle_analysis.py` | Existing exact-permutation script | `d71e07d323d4c5ef8fd6d9fc35e246e1cd449666e1d09dfa0b9315635c368140` |
| `heldout_predictions.csv` | Compact anonymized held-out rows (8 rows, LF) | `c4c64d4b52538ef7dfe6039162ba6f081d7327cdb6235715e5b098b7b8b28c94` |
| `angle_scans.csv` | Compact anonymized angle rows (7 rows, LF) | `fac969c993d8e5c28aa8cfe8c0e106760790d320d222e680a7381ed145b54ccd` |
| `scan_diagnostics.csv` | Compact anonymized 11-scan diagnostics (11 rows, LF) | `6561695d5de1e7035888b149aa0cf04e42d54f83ba492b64bdfeae4ccc7c67ec` |

No raw scans, scan filenames, figures derived from raw scans, control code, or local paths are included.
