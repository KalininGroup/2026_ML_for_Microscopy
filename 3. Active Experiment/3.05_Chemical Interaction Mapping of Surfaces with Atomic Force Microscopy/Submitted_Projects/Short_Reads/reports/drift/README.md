# P10 · Correcting Z drift using tunnelling current as a rangefinder

**English** | [中文](README_CN.md)

A real microscope drifts: the actual tip height and the commanded height slowly diverge, so the "distance" is no longer known. TipVoxel supports constant-velocity drift: actual position = commanded position + v·t (t counted from initialisation). The scan program sees only the commanded coordinates, not the actual height.

## Method ([drift_study.py](../../src/drift_study.py))

1. After initialisation, descend to Z = 0 and take a 64×64 current prescan (shared with P7 and P9).
2. **Build calibration curves.** At 8×8 positions and seven heights Z = 0, 0.2, …, 1.2 Å, read the current to obtain each position's own ln I(z). A single decay constant κ is not assumed: the first version estimated κ from only the two heights 0 and 0.4 Å, and overestimated the drift by 20% at 0.03 Å/s, because ln I is not strictly linear over a 0.8 Å range.
3. Run the stable layer-change scan from P5. The scan goes from top to bottom and ends at commanded Z = 0.
4. **Measure the drift.** At the same 64 positions, read the current once more at commanded Z = 0 and substitute it into each position's calibration curve to look up the height difference Δzᵢ, giving v̂ = median(Δzᵢ)/(t_end − t_start).
5. Change the height of every reading to commanded Z + v̂·t. For each layer, take the corrected mean height; the height spread within a layer does not exceed v × single-layer duration.

All the readings and waits above count towards the 25.6 s budget. Compared with P5, the extra overhead is about 1.2 s, and the dwell per point drops from 2.92 ms to 2.77 ms.

## Results ([drift.csv](drift.csv))

All methods use the same 16×32 grid and 16 height layers (top layer 29 Å), and reconstruction uses the wide GP. The drift direction is positive, i.e. the tip gradually moves away from the sample, which ensures the tip never leaves the data volume. The table below gives the potential RMSE (meV) against the smoothed reference.

| Drift speed | Cumulative drift | Estimated speed | Uncorrected | **Current-rangefinder correction** | Corrected with true drift |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.515 | 0.515 | 0.515 |
| 0.01 Å/s | 0.26 Å | 0.00982 | 4.790 | **0.494** | 0.501 |
| 0.03 Å/s | 0.77 Å | 0.02952 | 13.935 | **0.551** | 0.505 |

Only the range Z ≥ 0.8 Å is counted here, i.e. the heights actually measured in all three runs. Over the full 0–30 Å, the three rows are:

- 0: 0.587 / 0.587 / 0.587
- 0.01 Å/s: 6.169 / **0.554** / 0.565
- 0.03 Å/s: 18.087 / 3.666 / 4.053

At 0.03 Å/s, even correcting with the true drift leaves a full-range error of 4 meV. The reason is that late in the scan the tip has left the region Z < 0.77 Å, where there is no data at all and the result relies on PCHIP extrapolation. Correction cannot conjure up heights that were never measured.

## Conclusions

- Without drift correction, a cumulative drift of 0.26 Å enlarges the error about 10-fold.
- The error of the drift speed estimated with the current rangefinder is within 2% (the spread over 64 positions is 0.001–0.003 Å). Within the measured height range (Z ≥ 0.8 Å), the error after correction is almost the same as with the true drift correction, and also matches the no-drift case; over the full 0–30 Å it is still 3.67 meV at 0.03 Å/s, because there is no data at the bottom.
- This is where the property that tunnelling current "reflects distance" really matters in this problem: when the height is no longer known, current is the only ranging signal that is nearly zero cost, zero lag, and exponentially sensitive to distance.

## Limitations and next steps

- The simulator drift is constant-velocity, so two measurements at the start and end suffice. Real drift varies in speed, and a few checks need to be inserted mid-scan, each a brief probe down to Z = 0 with about 0.3 s of waiting; then apply a piecewise-linear correction and correct the subsequent commanded heights in real time (feed-forward compensation).
- Lateral drift was not tested. Lateral drift shifts the whole current map, and can be estimated by cross-correlating current maps, on the same principle.
- In the simulator the current has no noise; the current noise and amplifier bandwidth of a real STM will increase the error of the Δz estimate.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/drift_study.py
.venv/Scripts/python.exe -m unittest test_drift
~~~
