# CoPc fixed-sampling replay · P0 / P1

**English** | [中文](README_CN.md)

The per-layer classic baseline is kept. The isotropic GP improves the near-surface frequency shift at all three budgets, but the potential gain is not stable. Only one sample was tested and no active point selection was done, so no inference can be made about how much scan time is saved.

## P0 routes

Each run is initialised once from the top layer. The 8×8×16 positions are fixed, with a single-point dwell of 12.5, 25 or 50 ms. Coordinates and cumulative time are checked point by point. The table gives the potential reference RMSE (meV) on the test domain.

| Route | Total Z travel Å | 12.8 s | 25.6 s | 51.2 s |
|---|---:|---:|---:|---:|
| Layer-by-layer serpentine | 30 | 7.375 | 5.570 | 5.323 |
| Column-by-column descent | 3810 | 1526.58 | 312.05 | 17.064 |
| Alternating adjacent columns | 1920 | 124.34 | 28.84 | 8.055 |

The layer-by-layer result reproduces classic commit 3dc38eb. Column-by-column descent returns to the top each time, and at 25.6 s the error of the first point after a column change reaches 1.377 Hz. Alternating directions reduces the return trips but still does not catch up with layer-by-layer. [Route details](routes.csv)

## P1 reconstruction

![Test-domain error curves](comparison.png)

Layer readings are fixed. The classic anchor does PCHIP along Z first and then XY bilinear interpolation. The other methods do XY reconstruction first and then PCHIP, including bilinear, triangle-linear, and per-layer Matérn 3/2 GP (isotropic, anisotropic, robust boundary plane plus anisotropic). The GP uses only measured positions and frequency-shift fitting. Sader–Jarvis inversion is used throughout, with zero at 30 Å. The potential reference comes from inverting the dense data with the same method and cannot be regarded as independent physical ground truth.

The spatial split of the joint evaluation is retained, excluding sampled points and their neighbourhoods; validation, calibration and test have 528, 465 and 451 XY positions respectively. The table below gives the test-domain RMSE, with near surface taken as Z ≤ 5 Å.

| Budget | Classic potential meV | Isotropic GP potential meV | Classic frequency shift Hz | Isotropic GP frequency shift Hz |
|---|---:|---:|---:|---:|
| 12.8 s | 7.375 | 7.187 | 0.361 | 0.341 |
| 25.6 s | 5.570 | 5.594 | 0.275 | 0.243 |
| 51.2 s | 5.323 | 5.304 | 0.238 | 0.203 |

The **25.6 s full-field check** covers a 200×200×3001 grid, including the sampled positions. The full-field frequency shift errors of the classic method and the isotropic GP are 0.1109 and 0.0988 Hz, near-surface 0.2703 and 0.2405 Hz, and potential 5.349 and 5.359 meV. The bilinear potential in the same order is 5.362 meV. The interpolation order is enough to affect the direction of these small differences. [Full-field results](full25.csv)

**Uncertainty**. The test coverage of the raw 95% frequency-shift interval of the isotropic GP at the three budgets is 57.3%, 68.3% and 77.1%. At 25.6 s, the median Spearman correlation between per-layer predictive standard deviation and absolute error is only 0.016. Selecting points directly by variance is not recommended for now. Separately, the whole-curve coverage of the potential obtained from the calibration set is 92.5% (25.6 s); the two intervals measure different things.

[All methods and calibration results](replay.csv) · [Per-layer kernel parameters](kernels.csv) · [Per-layer uncertainty](uncertainty.csv)

## Reproduction

Run from the repository root using the existing data and virtual environment. The replay automatically generates or reuses the route cache.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
.venv/Scripts/python.exe -m unittest discover
.venv/Scripts/python.exe src/gp_replay.py
.venv/Scripts/python.exe src/gp_audit.py
~~~

46 tests pass. Replaying from cache twice gives the same replay.csv hash. At the 25.6 s budget, a single reconstruction and scoring takes about 0.56 s (classic) and 0.59 s (isotropic GP) on this machine, excluding acquisition and the full-field check. The simulated budget counts only dwell time.
