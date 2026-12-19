# P11 · End-to-end pipeline and statistical confidence

**English** | [中文](README_CN.md)

[pipeline.py](../../src/pipeline.py) chains P4–P10 into one complete simulated experiment. A single command runs from the scan to the potential, tip apex/bulk tip separation and confidence intervals.

~~~powershell
.venv/Scripts/python.exe src/pipeline.py --budget 25.6 --grid 16 32
.venv/Scripts/python.exe src/pipeline.py --budget 25.6 --grid 16 32 --drift 0.01 --noise 0.01
.venv/Scripts/python.exe src/pipeline.py --budget 12.8 --grid 16 16
~~~

Each run writes three files under `results/pipeline-timestamp/`: `fields.npz` (U, the tip component, the background component and the tip-component uncertainty on a 40×40 lateral grid, with one Z layer every 0.1 Å, plus the current map and all readings), `metrics.json` and `summary.png`.

## Pipeline

| Step | Content | Source |
|---|---|---|
| 1 | After initialisation, descend to Z = 0 and take a 64×64 current prescan (0.1 ms/point) | P7 |
| 2 | Build the ln I(z) calibration curve at 64 positions and 7 heights | P10 |
| 3 | Scan from top to bottom with 16 layers at quadratic spacing; at each layer change wait according to the Z response model, with error below 0.001 Å; take three short readings at each position and use transient inversion to obtain the equilibrium frequency shift | P4/P5 |
| 4 | Re-read the current at the same 64 positions to get the drift rate, then correct the height of each layer | P10 |
| 5 | Per-height GP, using a wide prior adjusted with height | P6 |
| 6 | PCHIP along Z, SJ inversion to get U; 64 Monte Carlo runs to estimate the pointwise standard deviation | P11 |
| 7 | Use the current map to choose background positions and separate the tip apex from the bulk tip | P9 |

Steps 1–7 use only the public readings of the instrument. `evaluate` reads the reference data for scoring only after everything is finished.

## Results

| Configuration | Calls | Dwell per point | Original reference | Smoothed reference | Smoothed reference, Z ≤ 5 Å |
|---|---:|---:|---:|---:|---:|
| 25.6 s, 16×32 | 29207 | 2.77 ms | 4.843 | **0.576** | 1.290 |
| 25.6 s, 16×32, drift 0.01 Å/s, noise 0.01 Hz | 29207 | 2.77 ms | 4.865 | **0.756** | 1.563 |
| 12.8 s, 16×16 | 16919 | 2.42 ms | 4.897 | **0.849** | 1.866 |
| Control: classic 25.6 s, 8×8 raw readings | 1024 | 25 ms | 5.594 | 2.872 | 6.327 |

Potential RMSE is in meV, computed over 451 test columns and all 3001 heights. The budget is used up exactly in all three runs, with layer-change waits totalling 1.65 s. The estimated drift is 0.00982 Å/s, against a true value of 0.01. Across the three runs, the RMS of the tip component at Z = 0 is 25.5–26.4 meV, and the decay length is 1.03–1.10 Å.

## Statistical confidence

The task asks for "high statistical confidence". Our approach has three steps:

1. The GP gives the posterior standard deviation at each position in each layer.
2. Each layer is sampled independently 64 times; passing these through PCHIP and SJ gives samples of U, and their standard deviation is taken as the pointwise uncertainty of U.
3. On the **validation region** (528 columns, spatially blocked and non-overlapping with the test region), fit a scale factor, then check the coverage on the **test region**. Two fits are made:
   - pointwise 95%;
   - whole-curve 95%, meaning the entire 0–30 Å curve lies within the band.

| Configuration | Coverage of raw GP band | Pointwise scale factor | Test-region pointwise coverage | Whole-curve scale factor | Test-region whole-curve coverage | Mean half-width of whole-curve band |
|---|---:|---:|---:|---:|---:|---:|
| 25.6 s, 16×32 | 41.5% | 4.08 | **94.8%** | 6.69 | **93.1%** | 1.69 meV |
| 25.6 s, drift + noise | 95.5% | 0.93 | **94.1%** | 1.61 | **93.1%** | 1.44 meV |
| 12.8 s, 16×16 | 42.6% | 3.57 | **95.2%** | 5.63 | **94.9%** | 2.21 meV |

- Without noise, the raw GP band is overconfident and covers only about 42%. The reason is that the GP considers only the interpolation uncertainty within each layer, not the errors correlated along Z or the systematic bias from the finite grid. After multiplying by a factor fitted on the validation region, the test-region coverage returns to 94–95%.
- With read noise, the GP noise term starts to take effect and the raw band is already close to calibrated (95.5%).
- The mean half-width of the whole-curve confidence band is 1.4–2.2 meV, which is narrow enough relative to the potential of about 900 meV at Z = 0 and the tip component of about 26 meV.
- The tip component has a further independent uncertainty: the spread from using different quantiles for the background positions, about 1.5 meV for Z ≤ 3 Å, see [P9](../apex_bulk/README.md).

## Limitations

- There is only one sample, and the validation and test regions come from the same CoPc field. The scale factors have not been tested on other samples.
- The confidence band is for the smoothed reference and does not include the pixel-level texture (about 4.7 meV, see [P6](../floor/README.md)).
- Wall-clock time: acquisition simulation about 19 s, reconstruction about 10 s. This excludes the Monte Carlo in the evaluation, which takes about 10 s per region.
