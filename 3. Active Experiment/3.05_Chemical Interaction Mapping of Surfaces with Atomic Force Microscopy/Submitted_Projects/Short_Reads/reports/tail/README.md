# Finite far end and extrapolation sensitivity

**English** | [中文](README_CN.md)

The baseline sets the force and potential to zero at the maximum relative height. Here the Sader–Jarvis algorithm is fixed, and keeping the truncation, exponential extrapolation and power-law extrapolation are compared. Extrapolation is used only for boundary sensitivity analysis; all added points are assumed values and must not be counted in the number of observations.

## Method

On the last 20% of equally spaced frequency shift samples (at least 3 points), log|Δf| is fitted linearly against z, and the negative of the slope is denoted s. For a relative distance d from the end, the exponential model multiplies the final value by exp(−sd), and the power-law model by (1+sd/3)⁻³. Both models extend continuously from the final value by two original window widths, then truncate at the new far end; after inversion only the original interval is returned. If the tail changes sign or contains zeros, if the final value does not exceed 10⁻¹² of the whole-curve peak, or if the fitted decay rate does not exceed the inverse of the window width, it falls back to the original truncation. With noise or baseline offset, the extrapolation may still be distorted even if the checks pass. It is recommended to process in batches, since extrapolation increases the curve length to about three times.

## Synthetic ground truth

The [27 comparisons](synthetic.csv) use z in Å and force in pN. The short-range force is −100 exp(−z), the mixed force adds −20 exp(−z/6), and the algebraic tail force is −100/(1+z/4)². The true potential is obtained by integrating the force to infinity. The noise-free frequency shift is generated independently from the first harmonic at 256 phase midpoints, with amplitude 40 pm, stiffness 2080 N/m, resonance frequency 28520 Hz and Z step 0.01 Å. Only the 0–5 Å near-field potential RMSE is reported below, in meV.

| Model | Cutoff Å | Original truncation | Exponential | Power law |
|---|---:|---:|---:|---:|
| Short-range | 30 | 0.899 | 0.899 | 0.899 |
| Mixed | 20 | 11.437 | 1.545 | 4.321 |
| Mixed | 30 | 4.073 | 1.516 | 0.932 |
| Algebraic tail | 30 | 54.762 | 35.073 | 25.197 |

Extrapolation reduces the long-range truncation error, but the residual still contains the effects of the inversion approximation, tail model mismatch and the finite extension length. The ranking of the models may also change because of error cancellation.

## CoPc boundary sensitivity

The [9 comparisons](copc.csv) use 25 equilibrium profiles at native XY indices 0, 50, 100, 149, 199. Relative to the original 30 Å truncation, the 30 Å exponential and power-law extrapolations change the near-field potential with RMS of 13.008 and 21.554 meV respectively. After subtracting the XY mean at each height, only 0.174 and 0.286 meV remain. The main change is a laterally shared background that also varies with height. Truncations at 10 and 20 Å are used to simulate missing high-Z data. The mean_U0_meV in the CSV is the mean of the 25 curves at z=0.

These values measure the dependence on the boundary and do not provide the absolute potential truth. It is recommended to keep comparing sampling strategies under the same truncation model, and to list the extrapolation sensitivity separately. Do not mix extrapolated predictions with an unextrapolated reference in precision rankings.

Run from the root directory

~~~powershell
.venv/Scripts/python.exe src/tail_study.py
.venv/Scripts/python.exe -m unittest test_tail_study
~~~
