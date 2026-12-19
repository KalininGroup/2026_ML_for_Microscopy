[🏠 AFM TRIAD home](../../../README.md) · [Challenge 2.10 page](../README.md)

# Challenge 2.10 — Scientific Contribution

All numbers below are copied from [`submission/PROJECT_SUMMARY.md`](../submission/PROJECT_SUMMARY.md) and [`04_validation_report.md`](04_validation_report.md). Scope: **synthetic only**, illustrative uncalibrated parameters.

## 1. Scientific problem
A flat programmed stage temperature is not thermal equilibrium. Stage, holder, scanner environment and enclosure respond at different rates, so tip–sample displacement keeps changing during a hold and distorts a timed raster scan. The question: can a lightweight, interpretable coupled thermal–mechanical model reproduce drift that continues on a temperature plateau, and show how it distorts an AFM image?

## 2. What the method contributes
A four-node thermal RC digital twin (exact piecewise-linear matrix-exponential propagation) linked by a linear thermomechanical map to x/y/z tip–sample displacement, four virtual holder sensors with AR(1) readout noise, and a pixel-timestamped 256×256 raster that turns drift into a distorted height map. The contribution is an interpretable, reproducible simulation tool, not a calibrated instrument model.

## 3. What was evaluated
- Nominal programme (25→37 °C at 3 °C/min, 300 s hold, cool) and a separate held-out programme (25→40 °C at 5 °C/min, 360 s hold) with unchanged parameters.
- Heating-rate sweep (1.5/3.0/6.0 °C/min) and hold-duration sweep (60/180/300/600 s).
- Numerical/imaging validation: expm vs DOP853, output-step invariance, zero excitation, long-time equilibrium, known shift/offset injection; 27 automated tests.

## 4. What the results demonstrate (within the synthetic model)
- **Drift continues on the plateau:** during the 300 s nominal hold, dz rises 110.15 → 166.96 nm (**+56.81 nm**); 20 s into the hold the stage is at 92.2% of its step but dz/dt is still **+0.455 nm/s**.
- **Lateral drift can reverse while vertical drift keeps rising** (dx/dt +0.893 → −0.093 nm/s inside the hold), so constant-velocity correction would fail.
- **Image impact:** nominal distorted scan RMSE **74.68 nm**, mean bias **+70.89 nm**; held-out RMSE **138.67 nm**, mean bias +135.53 nm.
- **Forcing dependence:** faster heating raises hold drift rate (0.284 → 0.771 nm/s at hold+10 s) and hold Δdz (31.60 → 85.33 nm).
- **Numerical correctness:** expm vs DOP853 max |ΔT| 1.84e-9 °C; injected (+3.50, −2.00) px / +18.00 nm recovered as (+3.709, −2.039) px / +18.000 nm.

## 5. What the results do NOT demonstrate
- Any accuracy against a real AFM: no measured data, no experimental calibration.
- That the chosen parameters are physically correct for a specific instrument.
- Drift correction, sensor placement or repeat-cycle behaviour (out of scope; NOT TESTED).

## 6. Limitations
Linear lumped RC nodes with constant parameters; instantaneous linear thermomechanical map; no FEM/spatial gradients, tip–sample physics, feedback loop, scanner dynamics or retrace; stationary AR(1) sensor noise; deterministic synthetic reference surface; phase-correlation shift differs from mean applied drift because drift evolves within the scan (reported, not hidden).

## 7. Evidence
| Claim | Evidence |
|---|---|
| Hold drift, rates, scan RMSE | [`PROJECT_SUMMARY.md` §Results](../submission/PROJECT_SUMMARY.md), [`results/`](../results/) |
| Numerical validation, 27 tests | [`04_validation_report.md`](04_validation_report.md) |
| Figures | [`figures/`](../figures/) |

## 8. Needed for experimental validation
Measured AFM drift during controlled heat–hold–cool programmes with logged holder/scanner temperatures; parameter identification on calibration runs and evaluation on separate held-out runs; comparison of predicted vs measured feature displacement and height bias; then repeat-cycle and correction studies.
