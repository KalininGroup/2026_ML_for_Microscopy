# CoPc Active Sampling and Paired Validation

**English** | [中文](README_CN.md)

**Decision**　Keep the classic default configuration. At 51.2 s, cross-layer fusion + isotropic GP is preferred. Under short budgets, the regular GP has lower test potential error. All results below are single-sample simulations, and the potential reference is obtained by inverting the dense frequency shift with the same method.

![Held-out error under the same GP reconstruction](comparison.png)

## P2 Point selection rules

Each TipVoxel dynamic scan is initialised once at the highest layer and measures the 16 layers of P1 from high to low. Each layer first measures 4×4 anchors (axis indices 0, 65, 134, 199), followed by 6 batches of 8 points each. Candidates come from the 200×200 native grid, with all scored points and their eight neighbours removed. Each batch reads only the history of the current layer and, optionally, features from the previous layer. An isotropic GP mean is fitted on a 51×51 grid, its gradient is computed and interpolated to the candidate positions. Each term is scaled by its 95th percentile and clipped to [0,1].

- signal uses 65% frequency-shift gradient magnitude and 35% absolute deviation from the median of the measured boundary. The latter is a background residual and must not be treated as the true prediction error.
- fusion, when Z ≤ 5 Å and the range of measured absolute current exceeds 1e-15 nA, takes 65% signal and 35% gradient of the log-current prediction map. The logarithm is taken of the absolute value with a floor of 1e-15 nA. Only the lowest five layers, up to 2.13 Å, actually have a current-gradient contribution.
- transfer, on top of fusion, replaces 25% of the frequency-shift feature with the feature from the fully observed previous layer. The first layer has no prior.
- These three groups are all ranked by (0.25 + 0.75 × signal score) × min(nearest distance / grid pitch, 1.5). The distance is updated after each point is selected, and the minimum spacing is half the regular pitch. The weights are preset for this round and not tuned. Controls with pure standard deviation, half standard deviation and half gradient, and random fill-in are also included, sharing the same minimum spacing. Random seeds 0–4 are paired across budgets.

![Bottom-layer sampling positions at 51.2 s; squares are anchors, purple to yellow is the batch](surface.png)

The [point-by-point record](actions.csv) is stored in measurement order. batch 0 denotes anchors, and 1–6 are the fill-in batches. score is the score at selection, distance_pitch is the nearest distance at that time, and sd is the normalised standard deviation. The random group records only the random score and distance. The raw double-precision trajectory is kept in the local cache; the CSV shows 10 significant digits.

## P3 Held-out region results

With the XY-then-Z order kept, the same scan is processed with both triangulated interpolation and isotropic GP, followed by PCHIP and SJ inversion. The 528 validation, 465 calibration and 451 test positions from P1 are reused. The weights were not modified based on test results. Values in the table are the full-Z potential RMSE at test positions, in meV.

| Selection and reconstruction | 12.8 s | 25.6 s | 51.2 s |
|---|---:|---:|---:|
| [Historical bilinear, Z first](../gp_replay/replay.csv) | 7.375 | 5.570 | 5.323 |
| A rule + triangulation | 7.555 | 5.699 | 5.414 |
| B fusion + triangulation | 7.815 | 6.207 | 5.299 |
| C rule + GP | 7.187 | 5.594 | 5.304 |
| D fusion + GP | 7.574 | 5.844 | 5.193 |
| Cross-layer fusion + triangulation | 9.013 | 6.093 | 5.122 |
| Cross-layer fusion + GP | 7.970 | 5.852 | 5.009 |
| Frequency shift only + GP | 7.528 | 5.821 | 5.183 |
| Pure standard deviation + GP | 8.276 | 6.521 | 5.250 |
| Standard deviation and gradient + GP | 7.936 | 6.057 | 5.084 |
| Random + GP, mean ± sample standard deviation | 10.108 ± 0.777 | 6.735 ± 0.316 | 5.063 ± 0.054 |

**Current contribution**　Under the same GP, adding current reduces the near-surface frequency-shift RMSE from 0.401 / 0.280 / 0.208 to 0.361 / 0.253 / 0.172 Hz, while the potential error rises slightly at all three budgets. The cross-layer combination without current was not tested separately, so the advantage of the cross-layer group cannot be attributed to current.

**51.2 s**　Compared with the regular GP, the cross-layer GP reduces the near-field frequency shift from 0.203 to 0.167 Hz, the force from 1.597 to 1.462 pN, and the local potential after subtracting the surrounding background from 5.330 to 5.202 meV. After the calibration set determines a single prediction band for the whole potential curve, test coverage rises from 92.9% to 93.8% and the band width falls from 59.50 to 54.99 meV, still below the 95% target. The potential is only about one random-group standard deviation below the random mean, so a stable win cannot be concluded.

**Evaluation region**　For the [25.6 s full field](full25.csv), the fusion GP drops from 5.359 meV for the regular GP to 5.163 meV, while the held-out region actually rises. The gains are uneven across regions, so the held-out results take priority. In the [51.2 s additional check](full51.csv), the cross-layer GP full-field error drops from 5.072 to 4.758 meV. The full field includes measured positions and covers 200×200×3001, so it is not treated as an independent test.

**Cost and transfer**　Each group uses 1024 points, and the budget counts dwell only. The point-selection computation of the 51.2 s cross-layer group takes about 3.0 s, with an XY path of 9287 Å versus 2866 Å for the regular group. The simulator does not fully account for lateral movement. Wall-clock times of parallel runs are for reference only, and the acquisition time of runs reusing the regular cache is left blank. The [independent synthetic rings and blobs](synthetic.csv) use hysteresis-free equilibrium readings; the cross-layer GP gives 2.977 meV and the regular GP gives 4.798 meV. This check does not cover a second real sample.

[All 66 group results](paired.csv) · [Random group statistics](random.csv)

## Reproduction

Run in order from the project root with the TipVoxel data and the virtual environment in place. Running the test script alone generates the synthetic report.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
.venv/Scripts/python.exe src/active_xy.py
.venv/Scripts/python.exe src/active_eval.py
.venv/Scripts/python.exe src/active_audit.py
.venv/Scripts/python.exe test_active.py
.venv/Scripts/python.exe src/active_plot.py
.venv/Scripts/python.exe -m unittest discover
~~~
