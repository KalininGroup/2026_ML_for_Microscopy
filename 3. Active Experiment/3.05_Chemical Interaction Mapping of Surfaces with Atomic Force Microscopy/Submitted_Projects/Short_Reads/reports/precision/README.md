# P15 · Stopping by precision: state how accurate the output must be, and scan until it is

**English** | [中文](README_CN.md)

This idea came from you. The input is no longer a fixed budget (scan for 25.6 s) but a **target precision**: "the mean half-width of the 95% confidence band of the whole potential curve ≤ X meV". The program refines the scan round by round; after each round it uses the self-calibrated confidence band to judge whether the target is met, and stops if so. The stopping decision uses no reference data.

## Method ([precision_stop.py](../../src/precision_stop.py))

All rounds are carried out in the same simulated experiment, and each later round reuses all earlier readings:

| Round | Grid per layer | New readings | Cumulative simulated time |
|---|---|---:|---:|
| 1 | 9×9 | 1296 | 4.24 s |
| 2 | 17×17 (only new positions measured, nested grid) | 3328 | 12.70 s |
| 3 | 33×33 (only new positions measured) | 12800 | 40.10 s |
| 4 | 33×33 all re-measured once, readings at the same position averaged | 17424 | 76.75 s |

Each round is a 16-layer top-to-bottom scan; layer changes wait according to the Z response model; dwell is 2 ms per point, with three-segment readings and transient inversion. Read noise is 0.01 Hz (two seeds) and 0.05 Hz.

The confidence band of each round is the larger of two parts:

1. **P14 self-calibrated band**: wide GP, cross-layer correlation estimated by leave-one-out, correlated Monte Carlo. It reflects the statistical error from read noise and interpolation.
2. **Refinement floor**: the maximum difference on each curve between this round's reconstruction and that from the previous refinement. It roughly reflects the systematic error that leave-one-out cannot see. The repeat-measurement round is compared with the 17×17 result.

## Results

![time vs precision](time_vs_precision.png)

[Per-round data](rounds.csv). The actual error and coverage are computed afterwards on the test region with the smoothed reference.

| Noise | Seed | Round | Time | Predicted half-width | Actual RMSE | Coverage with P14 only | Coverage with floor |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0.01 | 0 | 9×9 | 4.2 s | 2.17 | 0.94 | 98.7% | 98.7% |
| 0.01 | 0 | 17×17 | 12.7 s | 3.18 | 0.98 | 96.7% | 97.1% |
| 0.01 | 0 | 33×33 | 40.1 s | 2.11 | 0.78 | 88.9% | 90.0% |
| 0.01 | 0 | Re-measure | 76.7 s | 1.79 | 0.77 | **8.2%** | **71.8%** |
| 0.01 | 1 | 9×9 | 4.2 s | 4.34 | 2.30 | 90.2% | 90.2% |
| 0.01 | 1 | 17×17 | 12.7 s | 3.65 | 1.18 | 94.7% | 95.8% |
| 0.01 | 1 | 33×33 | 40.1 s | 1.88 | 1.09 | 80.3% | 80.3% |
| 0.01 | 1 | Re-measure | 76.7 s | 1.66 | 0.92 | 73.6% | 74.9% |
| 0.05 | 0 | 9×9 | 4.2 s | 7.19 | 0.92 | 100% | 100% |
| 0.05 | 0 | 17×17 | 12.7 s | 8.89 | 2.23 | 100% | 100% |
| 0.05 | 0 | 33×33 | 40.1 s | 7.50 | 1.40 | 99.8% | 100% |
| 0.05 | 0 | Re-measure | 76.7 s | 4.52 | 1.29 | 98.0% | 99.3% |

[Stopping results](stops.csv):

| Target half-width | 0.01 Hz seed 0 | 0.01 Hz seed 1 | 0.05 Hz |
|---:|---|---|---|
| 4 meV | **4.2 s**, actual 0.94, coverage 99% | **12.7 s**, actual 1.18, coverage 96% | Not reached |
| 3 meV | **4.2 s**, actual 0.94, coverage 99% | 40.1 s, actual 1.09, coverage 80% | Not reached |
| 2 meV | 76.7 s, actual 0.77, coverage 72% | 40.1 s, actual 1.09, coverage 80% | Not reached |
| ≤1.5 meV | Not reached | Not reached | Not reached |

## Conclusions

- **Loose targets are achievable under realistic noise**: the 4 meV target stops at 4.2 s (seed 0) and 12.7 s (seed 1), with actual errors of 0.94 and 1.18 meV and coverage of 99% and 96%. For the 3 meV target the two seeds differ greatly: seed 0 stops at 4.2 s; seed 1 does not stop until 40.1 s, and its coverage is only 80%.
- **The actual error reaches a plateau at about 0.8–1.1 meV**, and further refinement or repeated measurement hardly improves it. With P14 only, the predicted half-width keeps shrinking and coverage collapses to 8%. After adding the refinement floor, the loop answers "cannot be reached" for targets ≤1.5 meV, which is the honest answer; but a 2 meV target is still declared met too early, with coverage of only 72–80%.
- **With larger noise (0.05 Hz) the confidence band is too conservative** and no target is reached; yet in fact the error is already 0.92 meV at 4 s.
- The two seeds differ clearly: at 9×9 the predicted half-widths are 2.17 and 4.34 meV respectively.

**Positioning**: this is a usable prototype. With loose targets it saves a lot of time (4 s versus the fixed 25.6 s); with strict targets it correctly rejects unreachable precision. The confidence band is too conservative at large noise and too optimistic near the systematic-error plateau; these two points are the focus of future work.

## Directions for improvement

1. At large noise the GP overestimates the uncertainty of the smooth far-field part. Repeated readings could be used to measure the read noise directly and fix the GP noise term, instead of letting it be fitted freely.
2. The action in each round could be either "refine" or "repeat measurement in the far field", choosing the one that reduces the predicted error most per second. The far field relies mainly on averaging to suppress noise, and repeated measurement is cheaper.
3. Evaluate the coverage at stopping with more seeds and noise levels.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/precision_stop.py
~~~
