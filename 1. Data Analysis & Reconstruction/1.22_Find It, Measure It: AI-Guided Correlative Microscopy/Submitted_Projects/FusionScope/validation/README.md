# Sensitivity checks

The published figures retain the original analysis. These checks vary one assumption at a time on the same data.

## Registration and target selection

For the brass replay, change the EDS shift used to construct the candidate Cu map in [run_brass.py](../run_brass.py) to (2.6, 3.4) µm immediately before computing `fcu_sem_raw`. Recompute the fold thresholds and replay the same 20 noise seeds per fold. The intervals quantify simulation variability on this field.

| Alignment | GP targets in 1 h | SE targets | Grid targets | GP minus SE normalized AUC and 95% interval |
|---|---:|---:|---:|---|
| [Original](original.json) | 6.20 | 5.33 | 3.25 | +0.115 [−0.100, 0.320] |
| [Pit excluded](pitfree.json) | 5.70 | 4.97 | 3.00 | +0.064 [−0.102, 0.230] |

## EDS step size and counting noise

In [run_recommendations.py](../run_recommendations.py), R01 uses a spacing-dependent noise factor of `0.444 / pix`. This is consistent with reducing dwell to keep total map time fixed at constant count rate. The displayed time estimates assume 0.5 seconds per pixel and apply to the fixed-dwell comparison. For that comparison, use `noise = noise0 * nf` with the same seed and other assumptions. The proxy map has 55.8 nm spacing after downsampling.

| Nominal step | Original simulated accuracy at 15 kV | Fixed dwell |
|---|---:|---:|
| 0.444 µm | 76.1% | 76.1% |
| 0.200 µm | 66.8% | 77.8% |
| 0.100 µm | 59.8% | 78.6% |
| 0.050 µm | 55.1% | 78.7% |

[Simulation output](noise.txt). These are comparisons to a BSD-derived phase proxy near boundaries. Independent phase identification requires additional measurements.
