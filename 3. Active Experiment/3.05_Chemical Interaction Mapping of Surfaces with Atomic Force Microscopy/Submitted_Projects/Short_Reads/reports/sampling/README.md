# Shared-Height Curvature Sampling

**English** | [中文](README_CN.md)

Fix an 8×8 lateral grid, reconstruct the frequency shift along Z with PCHIP, interpolate XY bilinearly, and invert with the existing Sader–Jarvis method. Each scheme is charged 50 ms per point and uses the CoPc equilibrium readings of TipVoxel. Each budget starts from scratch; the records are in [rmse.csv](rmse.csv). The column ordered_z_A lists the relative height of each plane in order.

The adaptive strategy first uses a 5-layer quadratic grid, with t decreasing uniformly from 1 to 0 and Z = 30 t² Å. After that, the second derivative is estimated from the difference of adjacent secant slopes of the measured frequency shift, taking the root mean square over XY. The priority of each interval is the mean of the curvatures at its two ends multiplied by the square of the interval length, with boundaries using the curvature of the nearest interior point. The midpoint of the highest-scoring interval is chosen as the next layer to measure. The full cost of 64 points is paid each time, and the decision receives only the measured heights and frequency shifts. Tests verify that every step can be replayed from the history prefix alone.

| Points | Nominal seconds | Δf RMSE uniform / quadratic / adaptive (Hz) | Potential RMSE uniform / quadratic / adaptive (meV) |
|---:|---:|---|---|
|512|25.6|0.4191 / 0.1410 / 0.1030|8.170 / 5.516 / 6.808|
|1024|51.2|0.2481 / 0.0979 / 0.0939|5.358 / 5.177 / 5.404|
|2048|102.4|0.1003 / 0.0940 / 0.0938|5.213 / 5.220 / 5.257|

At all three budgets, curvature sampling achieves the lowest frequency-shift error, but its potential error against the reference is higher than that of quadratic sampling in every case. For the 1024-point potential task, we recommend keeping quadratic sampling. The errors cover the whole 200×200×3001 grid, including the measured points. The potential reference is the result of processing the full equilibrium data with the same inversion algorithm. This experiment evaluates equilibrium sampling only; the dynamic delay, extra drift or noise caused by adaptive jumps are not simulated. Each scheme is run once per budget, so performance on other samples cannot be inferred.

Run from the root directory. The first line can be omitted if the reference cache already exists.

~~~powershell
.venv/Scripts/python.exe src/full_reference.py
.venv/Scripts/python.exe src/adaptive_z.py
.venv/Scripts/python.exe -m unittest test_adaptive_z
~~~
