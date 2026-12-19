# Digital twin of thermal drift in AFM (task 2.10, simulation only)

**Everything here is simulation. Nothing was tested on a real instrument.**

## One entry command

```sh
uv run reproduce.py            # about 15 s (10 s measured on a laptop)
```

It verifies `FREEZE.txt`, runs the 7 physics checks, regenerates the programme sweep tables and all figures, prints the stored frozen final summary, and rebuilds the stress-test tables and figure from their saved summary (replays the original setting in 4 s, repeats the simulator checks in 1 s). It writes `figs/*.png`, `results/checks.txt`, `results/programme_effect.*`, `results/pillars_run1.*` (same values as the saved files), `stress/results/tables.md`, `stress/fig_stress.png`, `stress/out/repro_rerun.json`. Add `--movie` (needs ffmpeg) for `figs/scan_bending.mp4`. Without `uv`: `pip install -r requirements.txt`, then `python3 reproduce.py`.

Optional: `uv run --with numpy --with scipy python3 diagnose.py` (why the old two-lag method failed, old simulator, a few seconds). Notebook with saved outputs: [notebooks/01_thermal_drift_twin.ipynb](notebooks/01_thermal_drift_twin.ipynb) (temperatures, four sensors, X/Y/Z drift, reference next to distorted maps, a second temperature programme, the saved final and stress results; needs jupyter, about 3 s). `run_all.py` is the step that `reproduce.py` calls; run `reproduce.py`, not `run_all.py`.

The frozen final estimator test (`final.py`, 40 random simulated instruments) was run once after hashing `PLAN.md`, `twin.py`, `worlds.py`, `estimators.py`, `evaluate.py`, and `final.py` into `FREEZE.txt`. It is **not** rerun by `reproduce.py`; its stored summary and verdicts live in `results/final_summary.json` and `results/final_verdicts.json`. Do not run `final.py` or `stress/stress.py final`.

## Headline results (simulation only)

- **Default twin, Run 1 (5 K/min to +15 K, hold 40 min):** the stage stays within 0.02 K after 2 min, yet the sample still drifts **87 / 50 / 182 nm (X / Y / Z)** relative to the tip in the first 10 minutes of the hold (86 / 50 / 182 nm during the 512 s scan).
- **40 random simulated instruments, 4 new programmes per mode (160 cases, temperature hold from plateau start, 3D drift error over a 512 s scan, mean [95% bootstrap CI]):**

| Method | Temp hold, start (nm) | Temp hold, +15 min (nm) | Power hold, start (nm) |
|---|---:|---:|---:|
| No correction | 108 [96, 122] | 15.1 [11.2, 19.4] | 376 [340, 413] |
| Uncalibrated nominal twin (Kalman) | 207 [166, 250] | 16.5 [12.3, 21.2] | 237 [203, 273] |
| Constant rate just before scan | 825 [718, 935] | 5.4 [4.8, 6.0] | 198 [177, 221] |
| Instant sensor map | 48 [30, 71] | 14.6 [11.1, 18.4] | 32 [24, 42] |
| Old two-lag (1 power run) | 24.2 [17.2, 32.9] | 7.7 [5.9, 9.7] | 29.8 [21.6, 39.7] |
| **This work: sensors only (slow-lag bank)** | **6.3 [5.3, 7.5]** | **1.7 [1.5, 1.9]** | **13.8 [11.4, 16.3]** |
| Re-visits only, live (every 64 s) | 29.5 [25.5, 33.6] | 1.39 [1.34, 1.44] | 8.2 [7.3, 9.1] |
| **This work: sensors + re-visits, live** (see note) | **1.9 [1.7, 2.2]** | **1.2 [1.1, 1.3]** | **2.0 [1.8, 2.2]** |
| Re-visits only, after scan | 1.8 [1.6, 2.0] | 1.02 [0.97, 1.07] | 1.03 [0.99, 1.06] |
| Sensors + re-visits, after scan | 1.25 [1.16, 1.34] | 0.98 [0.88, 1.09] | 1.14 [1.03, 1.26] |

Note on the two "live" rows with re-visits (1.9 nm and 29.5 nm for early holds): they assume that a re-visit costs **no scan time**, and the live estimate may look **up to 1 s ahead** (it interpolates the 1 s sensor readings linearly). With a real time cost per re-visit the picture changes, see the stress test below (re-visits cost an assumed 20 s each). The headline of this package is the sensors-only result, 108 to 6.3 nm, which needs neither assumption.

## Extra stress test after the final result (simulation only)

Folder [stress/](stress/README.md), made after the headline was frozen; the correction was not changed. 22 planned cases (40 instruments x 4 programmes each, calibration on the changed instrument): 17 hold, 4 degrade, 1 breaks, with decision words written before the run. The headline replays exactly (108.0 to 6.31 nm).

| What was changed in the simulated instrument | Drift left, nm | Verdict |
|---|---:|---|
| Nothing (new control, no correction 124.6) | 6.0 | holds |
| Heat links and expansion depend on temperature (up to 13.5 % per link) | 8.0 | holds |
| Radiation and convection to the room (three times the area) | 4.9 | holds |
| Drifting room (+-1.5 K, 2 K/h) | 11.2 | holds |
| Warm start (30 min rest) | 9.9 | holds |
| All physics together | 10.0 | degrades |
| Main sensor lag appearing **after** calibration, 5 s / 10 s / 20 s | 15.8 / 31 / 61 | degrades |
| Main sensor lag 40 s after calibration | 111 | **breaks** (no correction 125) |
| All four sensors lag 60 s after calibration | 157 | **breaks**, worse than no correction |

- **It holds for realistic physics changes and breaks when the sensors themselves change after calibration.** A constant offset on two of the four sensors (+2 K and -1 K, appearing after calibration, simulation) changed nothing (6.0 nm), because the correction is relative to the scan start; offsets that change in time are not covered (heater pick-up on all four sensors, up to 1.5 K after calibration: 10.7 nm) and neither is sensor lag.
- **It loses on accuracy to re-visits that cost extra time per scan and need no calibration:** 2.05 nm for re-visits every 64 s interpolated after the scan (+180 s per scan) and 1.22 nm for waiting 10 min then two re-visits (+640 s), against 6.0 nm at +0 s. It beats waiting 10 min alone (16.7 nm), two re-visits with a straight line (45.6) and live re-visits (35.3). Calibration costs 3.15 h of instrument time once.

## Assumed values and sensitivity

Part sizes (effective lengths), heat capacities, heat links, sensor positions and noise, the cantilever bending (-15 nm/K) and the geometry are **assumed round values**, not identified on an instrument; only the linear expansion coefficients are handbook values. Absolute nm values depend on them. What the saved results say (not a full sweep): the 40 instruments vary capacities, heat links and lever arms by about 30 % (one standard deviation, `worlds.py`) and the corrected error stays 6.3 [5.3, 7.5] nm; links and expansion changing with temperature by 4.5 / 13.5 / 27 % give 6.2 / 8.0 / 11.2 nm in the stress test. A one-at-a-time sweep of part sizes or of the bending constant was not run.

## Losses and limits (simulation only)

- **Uncalibrated twin fails:** a Kalman filter on the nominal twin is worse than doing nothing (207 vs 108 nm); calibrated it reaches 18 nm. Needs three ~1 h calibration runs on the same instrument.
- **15 min into a hold:** 10 of 160 cases got worse than no correction with sensors only (median 14.7% remaining); a straight line between end re-visits (0.88 nm) beats sensors only (1.68 nm) in 144 of 160 cases.
- **Failed pre-registered claims:** H2 (mixed calibration vs 3 power runs for the slow-lag bank: -0.11 [-0.43, +0.21] nm, 79/81) and H6 (pre-scan feature tracking: +3.05 [-0.23, +7.75] nm, 100/60).
- **Power holds:** re-visits alone beat sensors alone live (8.2 vs 13.8 nm), and after the scan beat the combination by 0.12 [0.01, 0.23] nm.
- **Assumed parameters:** expansion coefficients come from handbook tables; heat capacities, links, lengths, sensor positions, controller, noise (0.02 K), and cantilever bending (-15 nm/K) are assumed round numbers. No piezo creep, slipping contacts, humidity, or tip wear.
- **Why the old two-lag method failed on holds (old simulator, `diagnose.py`):** calibrated on one constant-power run it gave 3.664 / 4.270 nm on holds C1 / C2; adding one temperature run to calibration cut that to 0.286 / 0.378 nm.

## Files

`twin.py`, `worlds.py`, `estimators.py`, `evaluate.py`, `final.py`, `PLAN.md`, `FREEZE.txt` (frozen) · `programmes.json` · `reproduce.py` (entry) · `run_all.py` (called by it) · `diagnose.py` · `explore.py` · `old_baseline/t210_thermal_drift.py` · `notebooks/` · `stress/` (extra test after the final result, own README) · `test_package.py` · `results/` (all frozen tables and verdicts; no file > 2 MB).
