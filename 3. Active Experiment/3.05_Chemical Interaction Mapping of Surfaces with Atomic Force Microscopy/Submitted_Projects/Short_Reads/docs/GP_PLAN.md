# CoPc AFM · Physics-guided Gaussian process and active learning

**English** | [中文](GP_PLAN_CN.md)

Updated 2026-12-17. P0 to P3 are done, see [fixed replay](../reports/gp_replay/README.md), [active sampling and joint validation](../reports/active/README.md) and the [development log](DEVELOPMENT.md). The original plan is kept below. The final main strategy uses the frequency-shift gradient, the background residual and the near-surface current; variance is used only as a control.

## Research goal

At the same simulated dwell time, determine whether an online Gaussian process (GP) can lower the reference RMSE of the total 3D potential through better XY point selection or spatial reconstruction. The second question is whether the time can be shortened at the same error. The goal is to recover the whole field, not to sample only around extrema.

The classic reference is the [joint experiment at 3dc38eb](../reports/joint/README.md). Keep for now 16 quadratically spaced layers, top-down scanning, PCHIP in Z, Sader–Jarvis inversion and the 30 Å far cut-off. The main score uses the total potential. The local residual is reported separately with the same peripheral-plane method, to avoid incomparable gains from a changed background definition.

## P0 · Reproduce the control and check the dynamic cost

- First round at 25.6 s: 16 layers × 64 points per layer × 25 ms. Then keep the number of points and re-measure 12.8 and 51.2 s with 12.5 and 50 ms. Initialise once from the highest position, and record commands, observations, cumulative dwell, fitting and decision wall-clock time. The initial point and repeated measurements are paid for; resets midway are not allowed.
- Recheck the classic results for the three budgets with the original acquisition and scoring pipeline. The original joint test-domain potential RMSEs are about 7.375, 5.570 and 5.323 meV. When reusing the original positions, paths and metrics, the precision of the existing report must be matched; any deviation must be located first. Different evaluation domains cannot be subtracted directly.
- **Layers first, whole columns later.** For the same regular XY points, compare layer-by-layer serpentine, column-by-column descent and alternating direction between neighbouring columns. The latter two introduce return travel or direction differences respectively. Record height jumps, first-point bias after a column change and potential error. Only after the fixed-path control is acceptable, try measuring 4×4 full columns first and adding columns in batches. Already measured full columns must not be treated as known information during layer-wise point selection.

## P1 · Fixed observations, validate reconstruction first

1. Replay the same batch of classic dynamic observations. The first version uses only commanded coordinates, frequency shift and history time. Current is kept as a log for now. Reading simulator diagnostics, unmeasured heights, full-field background or the scoring reference is forbidden.
2. At each height, estimate a shared background from the measured boundary points of that layer and fit an anisotropic Matérn GP to the residual. First compare a constant mean with a robust boundary plane; keep the noise term and a numerical-stability term. Parameters depend only on data measured in this round; record fitting failures and fallbacks. The length scale of the previous completed layer can be reused as the initial value.
3. Restore each layer onto the same XY coordinates first, then PCHIP along Z, then invert once. For regular positions keep the baseline's original "Z first, then XY" result as an independent anchor. PCHIP is nonlinear, so add a classic "XY first, then Z" control to quantify the effect of order.
4. First validate coordinates, units, prediction and masking on a small synthetic field, then replay on the single sample. Acceptance requires finite predictions, reproducibility for fixed input and effective reference isolation; report errors and run cost. If GP gives no gain, its value for point selection can still be tested independently.

## P2 · Active XY selection within a layer

- Fix 64 measurements per layer. First measure a 4×4 anchor set including the corners and boundary; split the remaining 48 points into 6 batches of 8. On the native XY candidate grid, exclude measured points and the scoring hold-out region, so that all schemes use the same selectable region. The selector receives only the observation history and a mask of available positions.
- Controls include the regular grid, random fill after the same anchors, maximum posterior variance, and a mix of variance and predicted gradient. The gradient is computed only from the predicted mean, with each component normalised within the layer. Add a minimum in-batch spacing or a conditional variance update so that one batch does not cluster. Record the score and reason for each selection.
- With fixed kernel parameters, a variance ranking may only reflect geometric coverage. Check with random fill, pure variance and gradient ablations whether the actual signal is used. A second stage can test variance reduction weighted by the sensitivity of the potential integral, first checked with synthetic perturbations. Multiplying a whole layer by the same height weight does not change the XY ranking.
- Equilibrium mode is for debugging the algorithm; formal comparisons must run TipVoxel's dynamic mode continuously. The first version does not optimise Z order, number of layers or dwell time. XY path length is reported separately; the current simulator does not model the full cost of lateral motion.

## P3 · Joint validation and decision

| Group | XY positions | XY reconstruction | Purpose |
|---|---|---|---|
| A | Regular | Piecewise linear | Common control |
| B | Active | Piecewise linear | Change sampling only |
| C | Regular | GP | Change reconstruction only |
| D | Active | GP | Joint gain |

All four groups use XY first, then Z. A and B use the same triangulation interpolation and keep corner coverage. A/C and B/D share exactly the same measurement records respectively. B's internal GP is used only to choose actions. The original 8×8 bilinear baseline is also reported, to separate the effects of reconstruction order and interpolator change.

**Evaluation and leakage prevention**

- Keep the selection, calibration and test roles of the [spatial blocks](../src/joint_validation.py). Freeze the common scoring positions before the experiment, so that the interpolation support of candidates and fixed measurements does not cover held-out points. If a new mask changes the original scoring positions, re-score all controls. Tune parameters only in the selection region; calibrate after freezing, then report the test once. The old CoPc sample has been studied many times, so results are in-sample comparisons. An independent synthetic sample is kept to test transfer.
- The main metric is the full-Z potential reference RMSE at test positions (meV). Also report full-field error, 0–5 Å frequency-shift RMSE, force error, local residual, acquisition time and compute cost. Keep the GP signal uncertainty separate from the post-inversion potential prediction band, calibrate on whole potential curves, and report the measured coverage and width for the 95 % target. Dense SJ results serve only as reference.
- Random schemes preset at least 5 paired seeds and report each run and the spread. Deterministic repeats only check reproducibility. If the joint scheme gains only at some budgets, keep per-budget candidates. Replace the default only if, in independent validation, the potential improves, near field and coverage do not clearly degrade and cost is acceptable. Speed-up at equal error is reported only where comparable points exist.

## Tools and deliverables

[GPax](https://github.com/ziatdinovmax/gpax), [gpCAM](https://github.com/lbl-camera/gpCAM) and [multitask-spm](https://github.com/adityaraghavan98/multitask-spm), mentioned in the materials, are listed as candidates first. Before implementation, check Windows/Python 3.12 compatibility, licence, batch selection and CPU time. With only 64 points per layer, the existing exact NumPy/SciPy GP can serve as the reference. SLADS, deep networks and offline training are not introduced for now.

Each stage delivers a reproducible experiment configuration, step-by-step measurement logs, tests, error and budget curves, and a development log entry.
