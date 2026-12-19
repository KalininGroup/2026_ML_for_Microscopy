# P5 · Layer-change time and lateral sampling density

**English** | [中文](README_CN.md)

Fixed settings: CoPc, 16-layer quadratic Z, regular serpentine scan, per-layer isotropic GP, PCHIP, and SJ inversion with the same boundaries. Each trajectory is initialised only once. The evaluation target is the potential from inverting the dense frequency shift with the same method, in meV. Current handling, active point selection and the project default configuration are unchanged.

## Results

Each row compares the same total budget. Grids are written as Y × X. The first three error columns use the original P3 451 XY positions and the full height range. The last column is an extra-position check after waiting and inversion.

| s | Grid per layer | Total positions | Last reading, no wait | Inversion, no wait | Inversion after wait | Extra 2048 points |
|---:|---:|---:|---:|---:|---:|---:|
|12.8|8×8|1024|7.187|5.960|5.466|5.185|
|12.8|16×16|4096|7.867|6.363|5.003|4.803|
|25.6|8×8|1024|5.594|5.429|5.466|5.185|
|25.6|8×16|2048|5.992|5.323|5.126|4.986|
|25.6|16×8|2048|6.186|5.259|5.048|5.012|
|25.6|16×16|4096|6.534|5.616|5.003|4.803|
|25.6|16×32|8192|6.761|5.716|4.842|4.662|
|25.6|32×16|8192|6.822|5.667|4.958|4.760|
|25.6|32×32|16384|6.954|5.624|4.862|4.671|

At 25.6 s, densifying only to 8192 points and then inverting still falls behind the 1024-point raw baseline. After adding the layer-change wait, the frequency shift RMSE of the first four points after a layer change drops from 0.317 to 0.00050 Hz, and the held-out potential RMSE drops to 4.842. For the sparse 8×8 grid at the same budget, adding the wait alone is slightly worse. The 16384-point scheme has a smaller near-field frequency shift error, but the potential does not improve further. The two high-density schemes differ by only 0.009 meV on the extra positions, so there is not enough evidence to name a single best grid.

## Cost and error definitions

- Each layer change waits τ log(1 + |ΔZ|/ε), where τ is the simulator Z time constant of 15 ms and ε is the preset residual bound of 0.001 Å. If the residual of the previous layer does not exceed ε, the exponential response guarantees that the bound still holds when the wait for this layer ends. With zero drift, the 15 waits total 1.64658 s. The reading at the end of the wait is used as the starting point of the next integration segment. No internal ground-truth diagnostics were used, and the instantaneous height during motion was not back-inferred.
- The remaining time is divided equally among spatial positions, with three readings per point. The 25.6 s, 8192-point scheme gives 2.924 ms per point and 24591 calls in total. The 12.8 s, 4096-point scheme gives 2.723 ms per point and 12303 calls in total. The no-wait control also uses three segments, and raw takes only the last reading. Call latency and computation time are not counted, and no extra read noise is added. A real-instrument speedup cannot be claimed from this.
- In [paired data](paired.csv), point_Hz and first4_Hz are relative to the static reference at the commanded coordinates; the latter takes the four points after each of the 15 layer changes. near_Hz evaluates Z ≤ 5 Å. common_meV excludes, in the original held-out region, positions within one native spacing (Chebyshev distance) of any test grid, leaving 351 points; it is 4.894 for the 8192-point scheme and 5.647 for the 1024-point raw baseline.
- The [extra check](secondary.csv) draws without replacement with seed 217, excluding the P3 evaluation grid and the neighbourhoods of all the sampling grids above. It is still an exploratory check on the same sample.

## Reproduction

Run in order from the project root where CoPc is configured. Scans are cached by code and data fingerprint, and scoring reads the reference field separately.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
.venv/Scripts/python.exe src/density_scan.py
.venv/Scripts/python.exe src/density_eval.py
.venv/Scripts/python.exe src/density_check.py
.venv/Scripts/python.exe -m unittest discover
~~~
