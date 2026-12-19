# Joint validation of classic algorithms · 2026-12-16

**English** | [中文](README_CN.md)

[Selection, 36 groups](selection.csv) · [Test, 9 rows](test.csv) · [Boundary and separation diagnostics, 48 rows](sensitivity.csv)

## Problem and design

Fixed CoPc, 8×8 lateral grid, default zero drift, no extra noise. Each tier has a total dwell of 12.8, 25.6 or 51.2 s, with 64 × (number of heights) points. We compare the trade-off between adding layers and waiting for stability within the same time. Quadratic spacing reuses the fixed-budget dynamic records. The adaptive scheme starts from five heights and inserts heights according to the curvature of the measured planes, always using the same simulator state and an alternating serpentine path. Adaptive jumps have no free reset. The 12.8 s eight-layer quadratic scan agrees column by column with the original pipeline.

- baseline: fixed 16 layers, quadratic spacing, PCHIP, four-corner background.
- prior_modules: the layer count with the lower whole-field potential error in the previous round (8, 16, 32 respectively) combined with the Akima from the 1024-point interpolation comparison, quadratic spacing, twelve-patch peripheral plane. The combination is a retrospective comparison; the earlier whole-field experiments already included this sample's test positions.
- selected: for each tier, chosen among 8/16/32 layers × quadratic/adaptive × PCHIP/Akima by the smallest total potential reference RMSE on the selection region, using the peripheral plane. Selection was not redone using the test error. Background separation does not change the total potential.

The native XY indices 2,7,...,197 are used to form a 40×40 grid, each curve containing 3001 heights. Rows and columns within ≤1 pixel of any sampled axis position are excluded. Grouped in 25×25-pixel blocks, seed 42 splits the 64 blocks into 24 selection, 20 calibration and 20 test blocks (528, 465, 451 curves). All budgets share the same split. Within a single sample the data are spatially correlated, so this is not an external blind test. The component references and reconstructions each fit a shared background within the 40×40 field, so spatial coupling exists.

## Results

| s | Baseline | Prior-round combination | Validation-selected | Prior-round combination near-field Δf | Prior-round combination whole-curve coverage / full width |
|---:|---:|---:|---:|---:|---:|
|12.8|7.375|6.369|7.375|0.405 Hz|90.02% / 58.41 meV|
|25.6|5.570|5.574|5.570|0.268 Hz|92.46% / 62.64 meV|
|51.2|5.323|5.261|5.335|0.263 Hz|94.46% / 63.99 meV|

The three potential columns are test RMSE (meV), against the dense SJ inversion with the same closest-approach assumption and 30 Å truncation. At the short budget, the prior-round combination improves the potential but the near-field frequency shift rises from 0.361 to 0.405 Hz. At 25.6 s the two are close; at 51.2 s the combination reduces the energy error by about 1.2% but doubles the number of points. Curvature-adaptive sampling can give very high errors with frequent jumps at short dwell, for example the 12.8 s 32-layer PCHIP selection error of 92.45 meV. There is not enough evidence to switch the global default.

In the test table, width is the full width of the nominal 95% simultaneous prediction band (meV), and the score is the maximum absolute error of a curve. profile_coverage and point_coverage count per whole curve and per point respectively. The local column recalibrates on the background-subtracted residual and is meaningful only for reference residuals with the same separation rule. The separate confidence study uses different blocks, so coverages must not be mixed. It has not been shown that the true potential or the components reach 95%.

The sensitivity table fixes the selected frequency shifts of each group, inverts curve by curve at the 64 planar positions, and then applies XY bilinear interpolation. Truncated SJ, exponential and power-law extrapolation, and the regularised matrix (ridge=0.001) are each paired with two backgrounds. shift_meV is the RMS change of the test total potential relative to the truncated SJ of the same group, independent of the background. The residual comparison uses the background of the dense truncated SJ under the same rule. The extrapolation and matrix branches are for diagnosis only, and the same truncated reference cannot be used to judge absolute physical truth. For selected at 51.2 s, the exponential and power-law changes are 8.58 and 14.93 meV, exceeding the differences between interpolation methods.

## Reproduction

Run the commands below in the root directory. The official data must be placed according to SETUP.md. The joint entry point automatically builds the reference and measurement caches, and results/joint generates, per budget and role, NPZ files containing the background, residual, total energy, prediction-band half-width and region masks. Re-running updates the reports and NPZ files of the same names.

~~~powershell
.venv/Scripts/python.exe src/score1024.py
.venv/Scripts/python.exe src/separation_study.py
.venv/Scripts/python.exe src/tail_study.py
.venv/Scripts/python.exe src/confidence_study.py
.venv/Scripts/python.exe src/joint_validation.py
.venv/Scripts/python.exe -m unittest discover
~~~
