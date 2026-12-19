# 3.5 AFM Classic Baseline Development Log

**English** | [中文](DEVELOPMENT_CN.md)

## 2026-12-18 · P19 Robust self-calibrated confidence band

[Report](../reports/holdout/README.md). The 0% coverage without noise came entirely from 15–30 Å (the Z-interpolation error was missing). The new band has three parts: a GP with length lower bound ≥ z, the P14 cross-layer-correlated Monte Carlo, and the PCHIP-minus-linear interpolation difference as the Z-interpolation term, added in quadrature, with no ground truth used anywhere. On 10 CoPc scans (0, 0.01, 0.05 Hz) and 4 synthetic-sample cases, whole-curve coverage was 100% throughout, with half-width 3–5 meV (3–7× the actual error). Calibrating on held-out measured columns was too conservative and was abandoned. Added robust_band_test to the pipeline evaluation. An adaptive length lower bound did not help (the same layers degenerated under both noise levels).

## 2026-12-18 · P18 Height-dependent length lower bound (optional, not default)

[Report](../reports/footprint/README.md). Cause of the overly wide confidence band at high noise: the far-field GP fit degenerated (noise ratio hit the cap of 100, length fell to 1.1 Å). LOO scaling did not help (LOO z ≈ 1). Switched to a physical constraint: length ≥ c·z. With c = 1, at 0.05 Hz the band width dropped from about 6 to about 3 meV with coverage still 92–100%; but at 0.01 Hz coverage dropped to 33–87%. This is a trade-off, so the default stays at c = 0; the next step is to enable it only on layers where the fit degenerates.

## 2026-12-18 · P17 Correcting the SJ inversion bias

[Report](../reports/inversion/README.md). Fixed-point iteration F ← F + SJ(Δf − forward(F)) with the exact forward model, converged in 5 rounds. On an analytic exponential force, the SJ bias fell from 4.54% to 0.0008%. For the synthetic sample, Δf was generated with an independent Gauss–Legendre forward model; relative to the analytic truth: SJ with zero tail 10.82 meV → with tail 4.42 → with tail plus iterative correction 0.0003 meV. The absolute CoPc potential at Z = 0 should be about 35 meV (about 4%) deeper. `--absolute` is enabled; default scoring is unchanged. New module inversion.py; physics.py was left untouched to keep cache keys unchanged.

## 2026-12-17 · P13 Synthetic sample with known ground truth

[Report](../reports/synthetic/README.md). Built a structurally different synthetic sample (a rotated, shrunk four-fold-symmetric molecule plus an adatom, with a tilted exponential background), generated Δf with physics.forward, and ran the full pipeline as usual. At 25.6 s without noise it differed from the dense inversion by only 0.12 meV, and by 0.4–0.6 meV with 0.01 Hz noise; whole-curve coverage of the self-calibrated band was 96.7% and 99.6%; tip-apex component error 1.2–1.7 meV (about 5%). New finding: there was still a 10.8 meV difference from the analytic truth, caused by SJ's zero-tail assumption; extrapolating with an exponential tail reduced it to 4.4 meV. The same correction would make CoPc about 17 meV deeper at Z = 0.

## 2026-12-17 · P16 Physical model of the bulk-tip background

[Report](../reports/bulk_model/README.md). Fitted five forms to the bulk background B(z) separated in P9: sphere, Hamaker sphere, sphere + cone, exponential and power law. The macroscopic van der Waals 1/d form fitted poorly (24 meV); the exponential form was best, B ≈ −847 meV·exp(−z/5.05 Å), error 4 meV, with parameters stable across background choices. From this, about 2.2 meV remains beyond the 30 Å cutoff. Extrapolation towards the surface is unreliable (25 meV), so the near-surface background still relies on lateral separation.

## 2026-12-17 · P15 Precision stopping (prototype)

[Report](../reports/precision/README.md). Given a target confidence-band half-width, ran multiple rounds of nested refinement scans (9×9 → 17×17 → 33×33 → remeasure); each round used the P14 self-calibrated band plus a "refinement floor" to decide whether to stop, without reference data. At 0.01 Hz noise and a 4 meV target, it stopped at 4–13 s, with actual error 0.9–1.2 meV and coverage 96–99%; with a 3 meV target the two seeds stopped at 4 s and 40 s (the latter with 80% coverage); the actual error plateaued at about 0.8–1.1 meV, and for targets ≤1.5 meV the loop reports them as unreachable; at a 2 meV target coverage was still insufficient (72–80%); at 0.05 Hz noise the confidence band was too conservative.

## 2026-12-17 · P14 Self-calibrated confidence without ground truth

[Report](../reports/selfcal/README.md). Diagnosis: the per-layer GP standard deviation is basically accurate; the error bars were too narrow because errors of adjacent far-field layers are highly correlated (0.84–1.00), while the Monte Carlo assumed independent layers. Switched to estimating a cross-layer correlation matrix from per-layer leave-one-out residuals and sampling with that correlation, with no reference data used anywhere. At 0.01 Hz read noise, pointwise coverage in the test region was 95–99% and whole-curve coverage 86–99%; at 0.05 Hz it was conservative, with band width about 4–8× the actual error; without noise it was still too narrow (65% pointwise). Real instruments always have read noise, so this can serve as the confidence scheme when no reference region is available. 78 tests passed.

## 2026-12-17 · P12 Coarse scan + per-layer allocation (not adopted)

[Report](../reports/allocation/README.md). First spent about 1.2 s on a coarse scan at 4 heights to estimate each layer's signal, texture, read noise and length scale; then, combining SJ sensitivity and the GP posterior variance (including layer-mean variance), greedily allocated points and dwell time per layer. In 10 paired comparisons against the uniform scheme it won only 3: slightly better at 25.6 s with noise (0.96 vs 1.06 meV), worse at 12.8 s with noise (1.26 vs 0.89 meV). The reasons were an unreliable error predictor and the coarse scan eating into main-scan time. The default pipeline is unchanged; the next step is self-calibrated confidence first.

## 2026-12-17 · P11 End-to-end pipeline and confidence

[Report](../reports/pipeline/README.md). `pipeline.py` does everything in one command: prescan, drift calibration, stable scan plus transient inversion, drift correction, wide GP, SJ inversion, tip apex / background separation, Monte Carlo confidence band. 0.576 meV at 25.6 s, 16×32 (smoothed reference); 0.756 meV with 0.01 Å/s drift and 0.01 Hz noise added; 0.849 meV at 12.8 s, 16×16. The confidence-band scaling factor was fitted on the validation region; pointwise coverage in the test region was 94–95%, whole-curve coverage 93–95%, and the mean half-width of the whole-curve band 1.4–2.2 meV. 72 tests passed.

## 2026-12-17 · P10 Correcting Z drift with the current

[Report](../reports/drift/README.md). Enabled the simulator's constant-rate Z drift. After the prescan, built a per-position ln I(z) calibration curve at 64 positions and 7 heights; at the end of the scan, re-read the current at the same positions and inverted it to get the accumulated drift. Estimated velocity error within 2%. Within the measured height range, error at 0.01 and 0.03 Å/s drift fell from 4.79 and 13.94 meV to 0.49 and 0.55 meV respectively, matching correction with the true drift and the no-drift case. Real drift varies in speed, so checkpoints mid-scan and feed-forward compensation are needed.

## 2026-12-17 · P9 Separating tip apex and bulk tip

[Report](../reports/apex_bulk/README.md). Used the 15% of pixels with the lowest current in the current prescan as off-molecule background positions; the background model was chosen between a plane and a quadric by cross-validation, and averaged over several background quantiles to estimate the uncertainty. On synthetic data, with tilt, molecule near a corner, curved background and noise, the apex-component error was within about 1 meV (1.02 with 1 meV noise); the four-corner method gave 37–87 meV. On CoPc, the bulk tip accounts for about 97% of the potential at Z = 0 (−868 meV); the apex component has a lateral RMS of 26 meV and a decay length of about 1.0–1.2 Å. The apex component recovered from a 25.6 s scan differed from the dense data by 1.69 meV.

## 2026-12-17 · P8 Robustness to read noise

[Report](../reports/noise/README.md). Added white noise to the public readings, with standard deviation ∝ 1/√dwell time, at two levels, 0.01 and 0.05 Hz (1 kHz bandwidth). Transient inversion and the wide GP both stayed effective at both noise levels, with errors of 0.68 to 1.96 meV (smoothed reference); the original GP degraded markedly under noise. At high noise, a medium density around 16×16 was most stable, and very short dwells no longer paid off.

## 2026-12-17 · P6 Error floor and height-dependent GP, P7 Current prescan

[P6 Report](../reports/floor/README.md) · [P7 Report](../reports/prescan/README.md) · [Paired results](../reports/prescan/paired.csv)

Three branches were merged into main. The original score had an unpredictable floor of about 4.7 meV: the reference data carry pixel-level texture correlated along Z, and just 0.2 Å of XY smoothing produced a 4.717 meV difference. With exact XY, 16 Z layers give only 0.375 meV. A smoothed reference was therefore added and reported alongside the original metric. On this basis, the best P5 result was 0.627 meV and the classic baseline 2.872 meV. The far-field planes are mostly texture, so the GP was allowed to choose longer length scales and larger noise ratios (`wide`), bringing the error down to 0.576 (16×32, 25.6 s) and 0.849 (16×16, 12.8 s) without extra measurements, with a consistent direction on 2048 additional positions. The current prescan took 0.719 s; blurred by height and used as a regression prior, it changed the potential by within ±2%, and is disabled by default. 62 tests passed.

## 2026-12-17 · P5 Layer-change wait and fixed-budget XY refinement

[Report and reproduction steps](../reports/density/README.md) · [36-row paired results](../reports/density/paired.csv) · [Additional-position check](../reports/density/secondary.csv)

18 continuous simulated trajectories, 54 tests passed. Scheduled 15 waits from a Z-axis response model, 1.647 s in total, counted in the budget. A 25.6 s 16×32×16 regular grid with inversion and 2D GP went from 5.594 for the 1024-point raw baseline down to 4.842 meV on the original held-out region. The 12.8 s 4096-point scheme reached 5.003 meV. Single-sample simulation only; the original default strategy was kept. Next: test how read noise and call overhead affect the gains from short dwells.

## 2026-12-17 · P4 Transient inversion and 3D GP

[Report, paired data and reproduction commands](../reports/transient/README.md)

Used phase, amplitude and drive frequency shift from three equal-time readings to estimate the mean frequency shift along the path. For active scanning, held-out potential RMSE went from 7.970 down to 6.505 meV at 12.8 s, and from 5.009 up to 5.147 at 51.2 s. Neither 3D GP reconstruction nor assisted point selection won consistently. The original default configuration was kept. The 5 related tests passed. Next: handle the layer-change response separately, then give the saved time to more XY points.

## 2026-12-17 · P2 Active point selection and P3 joint validation complete

[Experiment report, figures and reproduction commands](../reports/active/README.md) · [Per-point log](../reports/active/actions.csv) · [Paired results](../reports/active/paired.csv)

- P2 selected points on the native grid using frequency-shift gradient, background residual and near-surface current change, and separately tested cross-layer reuse. Completed 30 continuous dynamic scans. 16 anchor points per layer and 6 batches of added points.
- P3 compared the two reconstructors pairwise over 33 trajectories. The 51.2 s cross-layer scheme with GP reached 5.009 meV on the held-out region, versus 5.304 meV for the regular GP. The full-field check at the long budget agreed in direction. At the two short budgets the regular GP was more stable, so the original default baseline was kept.
- 49 tests passed. The lateral path of the cross-layer scheme is about 3.24× that of the regular grid, and coverage did not reach 95%. No conclusion yet on real-instrument speed-up. No new models added for now.

## 2026-12-17 · P0 / P1 Fixed-path replay complete (historical record)

The classic comparison is frozen at `3dc38eb`. [Experiment report and reproduction steps](../reports/gp_replay/README.md) · [Original plan](GP_PLAN.md)

| Order | Work | Status |
|---|---|---|
| P0 | Freeze the classic comparison, check time accounting and scan path | Reproduced at three budgets, best layer by layer |
| P1 | Fixed sampling records, validate GP reconstruction and uncertainty | Done, potential gain varies with budget |
| P2 | Fixed reconstructor, validate layered XY active point selection | Done |
| P3 | Joint dynamic experiments, spatial calibration and ablation | Done |

On the same 1,024 readings, the isotropic GP reduced test-domain potential RMSE at 12.8 s from 7.375 to 7.187 meV. A 25.6 s full-field check showed about 11% improvement in near-surface frequency shift, while potential error rose from 5.349 to 5.359 meV. The raw GP standard deviation ranks within-layer errors poorly. The classic-stage records are kept below.

## 2026-12-16 · Classic baseline kick-off

| Module | Owner | Current task |
|---|---|---|
| Integration | Main agent | Git, metadata checks, reference data, experiment entry points and reports |
| Physics | A | Finite-amplitude inversion, synthetic validation, background separation and error propagation |
| Acquisition | B | Dynamic and static measurement, sampling path and budget |
| Reconstruction | C | Interpolation and evaluation metrics |

Checked the official HDF5: axis order y,x,z, stiffness 2080 N/m, resonance frequency 28520 Hz, amplitude 40 pm. Raw data and generated results are not committed. See SETUP.md for environment reproduction.

## First integration · 2026-12-16

**The classic path runs end to end; currently in the accuracy-validation stage.** The root repository main tracks source, tests, docs, environment lock and the TipVoxel submodule. No remote publishing is configured. After every change, the tests, data and limitations on this page are updated.

| Module | Done | Known limits |
|---|---|---|
| acquisition.py | Serpentine XY scan, layer by layer from high to low. Supports random and stratified sampling, time-budget checks | Dynamic mode defaults to zero drift, reset is not charged. Plans over budget are rejected entirely |
| reconstruction.py | Linear, nearest-neighbour, cubic and local RBF, computed in batches | Cubic only for regular grids. Scattered linear falls back to nearest-neighbour outside the convex hull |
| physics.py | Sader–Jarvis approximation, integration, forward check, four-corner background subtraction | See [Physics assumptions and tests](PHYSICS.md) |
| run_experiment.py | Measurement, interpolation, inversion, reference scoring, curve plots and 3D results | Evaluation samples 17×17 native XY curves by default, each with the full 3001 Z points. The full 40,000 curves were not run |

## Reproducing experiments

~~~powershell
.venv/Scripts/python.exe -m unittest discover
.venv/Scripts/python.exe src/run_experiment.py --mode equilibrium
.venv/Scripts/python.exe src/run_experiment.py --mode equilibrium --grid 6 6 48
.venv/Scripts/python.exe src/run_experiment.py --mode dynamic --budget 25.6
~~~

Grid order is Y X Z. Options: --strategy grid/random/stratified, --method linear/nearest/cubic/rbf, --seed 42, --dwell 0.05 s, --eval-xy 2 to 40. Only one strategy and one method per run. Equilibrium mode queries the official noise-free interpolation directly; dynamic mode uses only the values returned by stateful measurements. Algorithms exchange data in Å, Hz and nA; inversion converts to SI internally.

Each run creates a results/timestamp/ directory. measurements.csv stores commanded coordinates and readings, metrics.json stores the configuration and errors, summary.png shows the lowest height and the centre curve, and fields.h5 stores the 3D fields, the shared background curve and the reference data. The default linear grid additionally saves grid_noise_sd_N and grid_noise_sd_J. algorithm_wall_s covers acquisition through separation, excluding subsequent reference scoring and plotting.

## Comparison results

14 tests passed. Against an independent forward solution of a synthetic exponential potential, the relative L2 errors of force and potential were both about 4.54%. The real CoPc comparison is based on a dense Z inversion of the same equilibrium data, including coincident sample points, so it cannot be treated as independent experimental ground truth or a blind test.

| Mode | Grid | Samples | Cumulative dwell s | Δf RMSE (Hz) | Potential reference RMSE (meV) |
|---|---|---:|---:|---:|---:|
| Equilibrium | 4×4×32 | 512 | 25.6 | 0.1651 | 6.862 |
| Equilibrium | 6×6×48 | 1728 | 86.4 | 0.0899 | 5.428 |
| Dynamic | 4×4×32 | 512 | 25.6 | 0.1657 | 6.560 |

In dynamic mode the frequency-shift RMSE at Z ≤ 5 Å was 0.4044 Hz, clearly higher than over the whole domain. The coarse grid misses local structure, and agreement of the centre potential curve is not enough to show that the surface reconstruction is accurate. The equilibrium-mode time is a nominal dwell cost estimated from the number of points.

## To be verified

1. Relative Z is interpreted as the closest approach, with zero force and zero potential at 30 Å. The height convention needs confirming and the far-field truncation bias checking.
2. The four-corner median is used as the main background, and the local residual as a proxy for the tip apex. The two real parts have no independent labels; different background assumptions need testing.
3. Sampling noise is assumed independent based on the height-dependent standard deviation in the HDF5, and errors are propagated using the combined weights of linear interpolation and inversion. This sensitivity estimate does not cover systematic bias, drift or undersampling. Real confidence intervals are not yet calibrated.
4. Next, first compare the XY versus Z point allocation at fixed budget, then introduce AI sampling and reconstruction separately, keeping the same reference coordinates and inversion parameters. No AI has been trained yet.

<a id="budget"></a>
## 2026-12-16 · Classic sampling budget curve

[Curve plot](../reports/baseline/curves.png) · [Summary CSV](../reports/baseline/metrics.csv) · [Experiment entry point](../src/budget_sweep.py)

The goal was to compare the same classic method across measurement budgets. No AI was introduced. Each run reset from the highest Z, then did a layer-by-layer serpentine scan, trilinear interpolation and Sader–Jarvis inversion. Each budget started independently and is not a prefix of a single scan path. n from 2 to 7, grid n × n × 8n. All experiments fixed 50 ms per point, with budgets from 3.2 to 137.2 s. XY and Z resolution change together, and the grids are not nested.

- Each budget ran one dynamic simulation and one equilibrium query. Zero drift by default, no extra random noise. The lines connect discrete measured results and do not represent predictions in between. No confidence intervals from repeated trials.
- Time means sampling dwell time. Equilibrium mode charges number of points × dwell time; dynamic mode checks the simulator's cumulative reading. Program wall-clock time, resets and unmodelled mechanical overhead are excluded.
- The common evaluation region is 17 × 17 × 3001. Near-surface frequency shift is computed only for relative heights 0–5 Å. Evaluation includes coincident positions; force and potential are scored against a reference field produced by the same inversion algorithm. forward_Hz_rmse measures consistency between the forward-recomputed frequency shift after inversion and the reconstructed frequency shift.
- Rerun command: `.venv/Scripts/python.exe src/budget_sweep.py --workers 2`. With the complete 12 experiment directories present, `--from-runs` followed by the directory list regenerates the plots. The aggregator checks configuration, budget, mode pairing and metrics, and rejects missing, duplicate and non-finite results.

### Dynamic scan results

| Grid | Points | Dwell s | Whole-domain Δf (Hz) | Near-surface Δf (Hz) | Force (pN) | Potential (meV) |
|---|---:|---:|---:|---:|---:|---:|
| 2×2×16 | 64 | 3.2 | 0.3018 | 0.7380 | 7.067 | 7.865 |
| 3×3×24 | 216 | 10.8 | 0.2059 | 0.5033 | 3.570 | 5.700 |
| 4×4×32 | 512 | 25.6 | 0.1657 | 0.4044 | 2.636 | 6.560 |
| 5×5×40 | 1000 | 50 | 0.1527 | 0.3729 | 2.124 | 4.871 |
| 6×6×48 | 1728 | 86.4 | 0.0909 | 0.2211 | 1.804 | 5.371 |
| 7×7×56 | 2744 | 137.2 | 0.1030 | 0.2507 | 1.796 | 5.498 |

The last four columns are all RMSE. In both modes the lowest potential error was at 1000 points, and the lowest whole-domain and near-surface frequency-shift errors at 1728 points. 2744 points only reduced the dynamic force error from 1.804 to 1.796 pN. The rebound in potential error from 216 to 512 points appears in both modes and cannot be attributed to instrument dynamics alone. Recommended for the next round: vary the XY and Z allocation separately at fixed budget, and check the effects of grid position and far-field error.

![Budget comparison](../reports/baseline/curves.png)

This round completed 12 paired checks and 16 unit tests. Git holds only reproducible experiment code, docs, summary CSVs and curves; raw run directories stay on the local machine.

## 2026-12-16 · Full-resolution classic baseline at fixed 1024 points

[Dynamic comparison plot](../reports/classic1024/comparison.png) · [Whole-domain and held-out data](../reports/classic1024/rmse.csv) · [Physics bias](../reports/classic1024/physics_bias.csv)

**Current recommendation** For this batch of 51.2 s experiments, use 8×8×16, quadratic spacing, PCHIP along Z and bilinear interpolation in XY. 50 ms per point, serpentine path, no extra noise or drift. No AI trained. The previous inversion and far-end boundary were reused; background separation was not included in this ranking.

| Dynamic 8×8×16 | Δf RMSE (Hz) | Force reference RMSE (pN) | Potential reference RMSE (meV) |
|---|---:|---:|---:|
| Uniform + linear | 0.2832 | 4.160 | 6.381 |
| Uniform + PCHIP | 0.2490 | 3.379 | 5.317 |
| Quadratic + linear | 0.1035 | 2.046 | 6.899 |
| Quadratic + PCHIP | 0.0986 | 1.667 | 5.144 |

Changing only the spacing actually increased the potential error. Combined, the three metrics fell by 65.2%, 59.9% and 19.4% relative to the first row. 16×16×4 has only four points per Z curve, and every configuration had potential error above 42 meV. The three layouts do not represent all possible optimal allocations. One round per mode, with a rerun to check determinism; cross-sample generalisation was not estimated.

![Dynamic comparison](../reports/classic1024/comparison.png)

### Evaluation and reproduction

1. full_reference.py distinguishes caches by source data, physics code and builder hashes, and generates four float32 files used via read-only memory mapping, about 1.92 GB in total. Each inversion processes four Y rows. The cache lives in .cache and is not committed to Git.
2. classic1024.py measures 4×4×64, 8×8×16 and 16×16×4, each with two Z layouts and two instrument modes. t is evenly spaced from 0 to 1, with Z = 30 t or 30 t² Å. Each measurement-record cache is keyed by the acquisition code and the official version. It calls the private reader of TipVoxel 1.1 to replace repeated decompression with read-only arrays, keeping the original point and dynamic solvers; this must be revalidated on upgrade. A local 32-point check showed all dynamic / equilibrium readings identical to the uncached interface. Dynamic time went from about 4.07 → 0.15 s, excluding cache building, without changing the simulated budget.
3. score1024.py reuses each set of records on the fixed native 200×200×3001 grid. It interpolates along Z first and then inverts, using the linearity of the fixed inversion operator to defer XY interpolation, and accumulates errors in blocks. A small-volume comparison test verified agreement with direct computation. The held column removes the four corners shared by all layouts, leaving 39996 XY curves that were not directly sampled. Non-native sampling also mixes neighbouring pixels, so this metric only shows that positions do not coincide and does not constitute an independent dataset. Reference force and potential come from the same approximate formula. The old 17×17 metric cannot be compared directly with this table.
4. The SHA256 of the CSVs from two full reruns matched. 19 tests passed. Both static and dynamic modes are kept; near field in the CSV means Z ≤ 5 Å. The new entry point can output the fields and plots of the recommended scheme separately; confidence intervals are not yet propagated through PCHIP.
5. audit_inversion.py uses an exponential force model and analytic frequency shift to verify that the error converges with step size. See PHYSICS.md for details. Next priority: check the far-field boundary and a more independent inversion reference, then retest across budgets.

~~~powershell
.venv/Scripts/python.exe src/score1024.py
.venv/Scripts/python.exe src/plot1024.py
.venv/Scripts/python.exe src/audit_inversion.py
.venv/Scripts/python.exe -m unittest discover
~~~

## 2026-12-16 · Four classic-algorithm research lines

| Role | Deliverables and measured findings | Decision |
|---|---|---|
| A · Physics | [Matrix method and regularisation, 36 runs](../reports/inverse/README.md). For the exponential potential without noise, matrix force error was about 0.000784%, rising to 106.41% with 0.04 Hz white noise, and 2.69% after regularisation | Keep SJ as reference, matrix method as independent comparison |
| B · Sampling | [Shared height-adaptive, 9 runs](../reports/sampling/README.md). In equilibrium mode it lowered frequency-shift error at all three budgets, but potential error was higher than with quadratic spacing | Keep quadratic spacing |
| C · Interpolation | [Six Z interpolations, 12 runs](../reports/interpolation/README.md). 1024-point dynamic scan, quadratic-spacing Akima potential error 5.127 meV, about 0.33% lower than PCHIP | Small improvement, not yet reproduced across budgets |
| Main line · Time and integration | [Dynamic time allocation, 9 runs](../reports/dwell/rmse.csv). Rechecked that the 51.2 s / 16-layer result matches the previous version's four metrics to six decimal places | At 25.6 s prefer 16 layers; at 51.2 s choose by objective |

![Fixed-time dynamic comparison](../reports/dwell/comparison.png)

Fixed 8×8 XY, quadratic Z, PCHIP, XY bilinear and SJ. Each combination was reset independently; simulated time counts only dwell, and the number of measurement points is 64 × number of layers. Below is the native all-voxel potential reference RMSE, in meV.

| Total dwell | 8 layers | 16 layers | 32 layers |
|---|---:|---:|---:|
| 12.8 s | 6.469 | 6.786 | 6.962 |
| 25.6 s | 5.561 | 5.349 | 5.614 |
| 51.2 s | 5.527 | 5.144 | 5.115 |

16 layers had the best near-field frequency shift at all three budgets. Switching to 32 layers at 51.2 s lowered the potential reference error by about 0.56%, but doubled the number of points and raised the near-field error. Cutting 16 layers from 50 ms to 25 ms per point halved the dwell budget and increased potential error by about 4%. Dynamic mode defaults to zero drift; velocity-dependent noise was not simulated. One deterministic scan per cell, not independent potential ground truth. The best items from each research line were not jointly validated. No AI trained.

Reproduction commands (run score1024.py first to build the cache). The full test suite has 30 tests. Next priority: verify far-field boundary sensitivity and background separation.

~~~powershell
.venv/Scripts/python.exe src/score1024.py
.venv/Scripts/python.exe src/matrix_inverse.py
.venv/Scripts/python.exe src/adaptive_z.py
.venv/Scripts/python.exe src/compare_interp.py
.venv/Scripts/python.exe src/score_dwell.py
.venv/Scripts/python.exe -m unittest discover
~~~

## 2026-12-16 · Three parallel topics and joint validation complete

| Owner | Implementation and report | Main conclusion |
|---|---|---|
| A | [Separation](../reports/separation/README.md) | Twelve peripheral planes reduced local RMSE from 4.833 to 0.604 meV on a synthetic tilted background. Curved surfaces and contamination still cause bias |
| B | [Far field](../reports/tail/README.md) | Extrapolation beyond 30 Å significantly affects the absolute potential; common-cutoff scoring is kept |
| C | [Confidence](../reports/confidence/README.md) | The 95% prediction band covered 94.53% in independent synthetic tests; on the real sample only empirical validation against the reference field was done |
| Main line | [Combination and reproduction](../reports/joint/README.md) | 18 dynamic trajectories, 36 configuration selections, 9 test rows, 48 diagnostic rows; dynamic adaptive scanning does not reset midway. Reruns gave matching hashes for all three tables; 43 tests passed |

Continue to keep the quadratic-spacing, 16-layer PCHIP, SJ-with-cutoff baseline. For short budgets, 8-layer Akima can be considered to lower the potential reference error, at the cost of lower near-field accuracy and prediction-band coverage. Priority: fix insufficient coverage at short budgets and the far-field systematic bias. No AI introduced.
