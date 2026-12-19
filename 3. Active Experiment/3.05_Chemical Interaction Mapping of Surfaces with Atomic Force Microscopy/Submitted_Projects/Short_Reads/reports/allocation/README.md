# P12 · Coarse Scan + Per-Layer Allocation of Points and Dwell Time

**English** | [中文](README_CN.md)

Question: is the fixed "16 layers × 512 points per layer" reasonable? Can we do one coarse scan first, then decide how many points per layer and how long to dwell at each point?

## Method ([allocate.py](../../src/allocate.py), [alloc_study.py](../../src/alloc_study.py))

Done online within a single simulated experiment, with all time counted in the budget:

1. **Coarse scan**: from top to bottom, measure 8×8 points at each of four layer heights, 16.1, 6.5, 2.1 and 0.53 Å, 3 ms per point; 16 of the points are measured a second time to estimate read noise. Total about 1.2 s.
2. **Estimate per-layer properties**: fit each coarse-scan height with a wide GP to get the signal variance, texture variance, read-noise variance (∝ 1/dwell time) and length scale, then interpolate logarithmically to all 16 layer heights.
3. **Planning**: the objective is E = mean_z Σ_k W[z,k]² · v_k(n_k, t_k).
   - W[z,k] is "how much U at height z changes if Δf at layer k has a 1 Hz error", determined only by the physical inversion.
   - v_k is the GP posterior variance of that layer for an n×n grid and dwell t, including the GLS variance of the layer mean. Without this term, the planner squeezes the far field to 4×4, and an oracle test shows this raises the error from 0.83 to 5.2 meV.
   - Solver: within the budget, greedily choose the upgrade with the largest error reduction per second.
4. Run the main scan according to the plan, where the grid and dwell time may differ per layer; drift measurement is then done as usual.

## Results ([allocation.csv](allocation.csv))

The control is the uniform scheme at the same budget, identical to pipeline.py (16×32 for 25.6 s, 16×16 for 12.8 s). The table shows the potential RMSE against the smoothed reference in the test region, in meV.

| Budget | Noise (Hz) | Seed | Uniform | Coarse scan + allocation |
|---:|---:|---:|---:|---:|
| 25.6 | 0 | – | **0.576** | 0.657 |
| 25.6 | 0.01 | 0 | **0.773** | 0.802 |
| 25.6 | 0.01 | 1 | 0.892 | **0.830** |
| 25.6 | 0.05 | 0 | **0.975** | 1.087 |
| 25.6 | 0.05 | 1 | 1.609 | **1.123** |
| 12.8 | 0 | – | 0.849 | **0.752** |
| 12.8 | 0.01 | 0 | **0.732** | 0.788 |
| 12.8 | 0.01 | 1 | **0.688** | 0.843 |
| 12.8 | 0.05 | 0 | **1.296** | 2.264 |
| 12.8 | 0.05 | 1 | **0.855** | 1.127 |

**Conclusion: no stable winner; the default pipeline is unchanged.**

- It wins only 3 of 10 cases. With noise at 25.6 s the mean is 0.96 vs 1.06 meV, slightly better; with noise at 12.8 s it is 1.26 vs 0.89 meV, clearly worse.
- The planner's allocation agrees with the P6 diagnosis: more points in the far field, fewer below 0.53 Å. But the near-surface error gets worse in 7 of 10 cases, which the error model (GP posterior variance) did not anticipate. With only 4 coarse-scan heights and 64 points each, the estimates of per-layer properties are themselves noisy; spending 1.2 s on the coarse scan also takes time away from the main scan.
- The two seeds differ greatly (for the uniform scheme at 25.6 s and 0.05 Hz, the two seeds give 0.97 and 1.61), so a single-case comparison says little.

## Implications for next steps

- Planning needs a reliable "error predictor". The current GP posterior variance is optimistic by about 4× in the noise-free case (see P11). So the next step is to build a **self-calibrated confidence that does not rely on ground truth**, and then use it for the "stop by accuracy" idea you proposed.
- The grid shape itself also matters: at 25.6 s noise-free, 16×32 gives 0.576 and 32×32 gives 0.657 (the same holds in P6). The planner currently considers only square grids.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/alloc_study.py
~~~
