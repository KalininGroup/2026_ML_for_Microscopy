# Emission law (WP2)

Generated 2026-12-15T22:14:54Z by `scripts/py scripts/fit_emission.py --boot 200 --jobs 20 --write-constants` (code b06039f+uncommitted). In-sample: the three `examples_bonds` movies with their true bond counts. Model: `bondkin.emission` (docstring).

## Movies

| movie | condition | particle | tracks | steps used | steps with abs(dk) >= 2 (left out) | sigma2 um2 (lag-1) | sigma2 se |
|---|---|---|---|---|---|---|---|
| 8PXAOX | C09 | 9NA | 529 | 347801 | 725 | 0.0006888 | 0.0005273 |
| BWPU3Z | C12 | 9NA | 220 | 398708 | 52 | 0.0007647 | 0.0003066 |
| 9HV39E | C06 | P22 | 663 | 360958 | 343 | 0.001059 | 0.0007089 |

## 1. Ladder laws per movie (lognormal mobility-scale prior)

`params` counts the scale, the shape and τ_D. Higher logL is better; AIC = 2·params − 2·logL.

| movie | particle | law | params | logL - best | AIC - best | scale um2/s | D(1) um2/s | shape | tau_D | converged |
|---|---|---|---|---|---|---|---|---|---|---|
| 8PXAOX | 9NA | k_plus_delta | 3 | -1.747 | 0 | 0.5786 | 0.4594 | delta=0.259 | 0.134 | True |
| 8PXAOX | 9NA | one_over_k | 2 | -317.4 | 629.3 | 0.5203 | 0.5203 | - | 0.1365 | True |
| 8PXAOX | 9NA | power | 3 | -26.21 | 48.93 | 0.4716 | 0.4716 | alpha=0.898 | 0.1339 | True |
| 8PXAOX | 9NA | log | 3 | -1726 | 3449 | 0.5152 | 0.5152 | gamma=1.865 | 0.1362 | True |
| 8PXAOX | 9NA | free | 7 | 0 | 4.506 | 0.4589 | 0.4589 | rho2=-0.584, rho3=-0.945, rho4=-1.222, rho5=-1.427, rho6=-1.602 | 0.134 | True |
| BWPU3Z | 9NA | k_plus_delta | 3 | -0.3575 | 0 | 0.4886 | 0.3855 | delta=0.268 | 0.1322 | True |
| BWPU3Z | 9NA | one_over_k | 2 | -192.6 | 382.5 | 0.4523 | 0.4523 | - | 0.1338 | True |
| BWPU3Z | 9NA | power | 3 | -16.26 | 31.81 | 0.402 | 0.402 | alpha=0.910 | 0.1322 | True |
| BWPU3Z | 9NA | log | 3 | -1800 | 3599 | 0.4782 | 0.4782 | gamma=2.374 | 0.1383 | True |
| BWPU3Z | 9NA | free | 7 | 0 | 7.285 | 0.3864 | 0.3864 | rho2=-0.588, rho3=-0.948, rho4=-1.216, rho5=-1.427, rho6=-1.601 | 0.1322 | True |
| 9HV39E | P22 | k_plus_delta | 3 | -1.817 | 0 | 0.6726 | 0.5678 | delta=0.184 | 0.1333 | True |
| 9HV39E | P22 | one_over_k | 2 | -234.7 | 463.8 | 0.6163 | 0.6163 | - | 0.1348 | True |
| 9HV39E | P22 | power | 3 | -19.62 | 35.61 | 0.5763 | 0.5763 | alpha=0.919 | 0.1332 | True |
| 9HV39E | P22 | log | 3 | -1751 | 3498 | 0.6113 | 0.6113 | gamma=1.791 | 0.1369 | True |
| 9HV39E | P22 | free | 7 | 0 | 4.366 | 0.5665 | 0.5665 | rho2=-0.606, rho3=-0.987, rho4=-1.263, rho5=-1.469, rho6=-1.663 | 0.1333 | True |

Free levels (one D per k), ratios D(1)/D(k); under k + δ, D(1)/D(k) = (k + δ)/(1 + δ):

| movie | D1/D2 | D1/D3 | D1/D4 | D1/D5 | D1/D6 | k+delta predicts D1/D6 |
|---|---|---|---|---|---|---|
| 8PXAOX | 1.793 | 2.574 | 3.393 | 4.168 | 4.963 | 4.970 |
| BWPU3Z | 1.801 | 2.580 | 3.373 | 4.167 | 4.958 | 4.945 |
| 9HV39E | 1.834 | 2.684 | 3.536 | 4.344 | 5.275 | 5.221 |

## 3a. Shape of the mobility-scale prior (law k + δ)

| movie | prior | logL - best | tau_D | delta | D_anchor um2/s |
|---|---|---|---|---|---|
| 8PXAOX | none | -3000 | nan | 0.2589 | 0.5741 |
| 8PXAOX | lognormal | -1.253 | 0.134 | 0.2593 | 0.5786 |
| 8PXAOX | gamma | 0 | 0.1324 | 0.2596 | 0.5786 |
| 8PXAOX | uniform | -42.22 | 0.1571 | 0.2575 | 0.5694 |
| BWPU3Z | none | -3132 | nan | 0.2265 | 0.4842 |
| BWPU3Z | lognormal | 0 | 0.1322 | 0.2675 | 0.4886 |
| BWPU3Z | gamma | -1.531 | 0.1323 | 0.2676 | 0.4887 |
| BWPU3Z | uniform | -63.03 | 0.1776 | 0.266 | 0.5224 |
| 9HV39E | none | -2425 | nan | 0.1842 | 0.6706 |
| 9HV39E | lognormal | 0 | 0.1333 | 0.1844 | 0.6726 |
| 9HV39E | gamma | -0.6822 | 0.1323 | 0.1845 | 0.6726 |
| 9HV39E | uniform | -57.37 | 0.1489 | 0.1865 | 0.6793 |

## 1b. Law k + δ per movie, with the track bootstrap (200 resamples, seed 2611)

| movie | particle | delta | D_anchor um2/s | D(1) um2/s | D(1)/D_anchor | tau_D | delta se | delta 95% CI | D_anchor se | tau_D se | logL(k+d) - logL(power), median [2.5%] | share k+d beats power | logL(k+d) - logL(1/k), median [2.5%] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8PXAOX | 9NA | 0.2593 | 0.5786 | 0.4594 | 0.7941 | 0.134 | 0.01102 | 0.237-0.282 | 0.004646 | 0.004899 | 24.0 [12.5] | 1 | 317.3 [261.6] |
| BWPU3Z | 9NA | 0.2675 | 0.4886 | 0.3855 | 0.7889 | 0.1322 | 0.01539 | 0.238-0.296 | 0.005513 | 0.006813 | 16.0 [5.4] | 1 | 191.1 [152.7] |
| 9HV39E | P22 | 0.1844 | 0.6726 | 0.5678 | 0.8443 | 0.1333 | 0.00964 | 0.167-0.204 | 0.005257 | 0.004846 | 17.9 [8.6] | 1 | 232.9 [191.3] |

## 1c. Pooled δ (shared within a group; D_anchor per movie) and likelihood-ratio tests (gate G1)

| group | movies | delta | tau_D | delta se | delta 95% CI | tau_D se |
|---|---|---|---|---|---|---|
| all | 8PXAOX, BWPU3Z, 9HV39E | 0.2261 | 0.1334 | 0.006474 | 0.215-0.239 | 0.003036 |
| 9NA | 8PXAOX, BWPU3Z | 0.2624 | 0.1334 | 0.008665 | 0.244-0.276 | 0.004117 |
| P22 | 9HV39E | 0.1844 | 0.1333 | 0.00964 | 0.167-0.204 | 0.004846 |

| test | delta logL | df | p (chi2) |
|---|---|---|---|
| per-movie vs shared | 17.46 | 2 | 2.602e-08 |
| per-particle vs shared | 17.35 | 1 | 3.842e-09 |
| per-movie vs per-particle | 0.1135 | 1 | 0.6338 |

## 2. Leave one movie out

| held-out movie | particle | delta from the others | own delta | logL(own) - logL(LOMO delta) | D_anchor at LOMO delta | D_anchor at own delta |
|---|---|---|---|---|---|---|
| 8PXAOX | 9NA | 0.2092 | 0.2593 | 9.664 | 0.5673 | 0.5786 |
| BWPU3Z | 9NA | 0.2158 | 0.2675 | 6.023 | 0.4816 | 0.4886 |
| 9HV39E | P22 | 0.2624 | 0.1844 | 31.89 | 0.6963 | 0.6726 |

## 1d. Linear drift of the mobility over the movie (D × (1 + β·(t − T/2)), β per movie, 300-s bins)

| movie | particle | drift beta per h | logL(drift) - logL(none) | delta with drift | delta without | D_anchor mid-movie (drift) | D_anchor at t=0 (drift) | D_anchor (no drift) | tau_D with drift |
|---|---|---|---|---|---|---|---|---|---|
| 8PXAOX | 9NA | 0.07578 | 25.26 | 0.2592 | 0.2593 | 0.5741 | 0.5524 | 0.5786 | 0.1324 |
| BWPU3Z | 9NA | 0.008177 | 0.5747 | 0.2645 | 0.2675 | 0.4874 | 0.4854 | 0.4886 | 0.1323 |
| 9HV39E | P22 | 0.03601 | 4.839 | 0.1836 | 0.1844 | 0.6701 | 0.658 | 0.6726 | 0.132 |

δ per particle type with the drift term: 9NA 0.261, P22 0.184

## 3b. Mobility scale per track (MLE s = B/C is unbiased at any length; Spearman ρ on tracks with ≥ 100 steps)

| movie | tracks >= 100 steps | tau_D (fit) | sd of MLE s, deconvolved | rho(s, log steps) | p | rho(s, landing frame) | p  | rho(s, mean k) | p   | s quantiles 5/50/95% (posterior means) |
|---|---|---|---|---|---|---|---|---|---|---|
| 8PXAOX | 402 | 0.134 | 0.131 | -0.0248 | 0.621 | 0.148 | 0.00288 | 0.0331 | 0.508 | 0.82/1.00/1.21 |
| BWPU3Z | 204 | 0.132 | 0.136 | -0.00174 | 0.98 | 9.54e-05 | 0.999 | 0.0247 | 0.725 | 0.81/0.99/1.22 |
| 9HV39E | 477 | 0.133 | 0.131 | -0.0118 | 0.798 | 0.141 | 0.00209 | 0.0079 | 0.863 | 0.82/1.00/1.21 |

## 4. Particle spread of the rates (true path; kon pooled per 600-s bin, kloss per movie)

| movie | rate | prior | tau | multiplier m | logL - Poisson | tracks | events | tau se |
|---|---|---|---|---|---|---|---|---|
| 8PXAOX | up | gamma | 0.1838 | 0.9576 | 111.6 | 529 | 1.652e+04 | nan |
| 8PXAOX | up | uniform | 0.1851 | 0.965 | 104.4 | 529 | 1.652e+04 | nan |
| 8PXAOX | loss | gamma | 0.1461 | 1.053 | 56.44 | 529 | 1.67e+04 | nan |
| 8PXAOX | loss | uniform | 0.1425 | 1.054 | 53.96 | 529 | 1.67e+04 | nan |
| BWPU3Z | up | gamma | 0.1777 | 1.018 | 25.49 | 220 | 5215 | nan |
| BWPU3Z | up | uniform | 0.1727 | 1.022 | 24.86 | 220 | 5215 | nan |
| BWPU3Z | loss | gamma | 0.2057 | 1.014 | 30.65 | 220 | 4580 | nan |
| BWPU3Z | loss | uniform | 0.1991 | 1.016 | 30.34 | 220 | 4580 | nan |
| 9HV39E | up | gamma | 0.1858 | 0.9763 | 71.46 | 663 | 1.15e+04 | nan |
| 9HV39E | up | uniform | 0.1852 | 0.982 | 68.49 | 663 | 1.15e+04 | nan |
| 9HV39E | loss | gamma | 0.1172 | 1.031 | 15.82 | 663 | 1.174e+04 | nan |
| 9HV39E | loss | uniform | 0.1163 | 1.03 | 15.3 | 663 | 1.174e+04 | nan |
| pooled | up | gamma | 0.182 | 0.976 | 204.9 | 1412 | 3.324e+04 | 0.008772 |
| pooled | up | uniform | 0.1806 | 0.982 | 194.5 | 1412 | 3.324e+04 | 0.008822 |
| pooled | loss | gamma | 0.1453 | 1.041 | 95.15 | 1412 | 3.302e+04 | 0.008668 |
| pooled | loss | uniform | 0.1412 | 1.041 | 91.49 | 1412 | 3.302e+04 | 0.008477 |

Correlations of the per-track multipliers (gamma posterior means) with each other and with the mobility scale (tracks with ≥ 5 expected events of each kind and ≥ 100 steps):

| movie | tracks | rho(u, v) | p | rho(u, s) | p  | rho(v, s) | p   |
|---|---|---|---|---|---|---|---|
| 8PXAOX | 377 | -0.0484 | 0.349 | 0.00595 | 0.908 | -0.026 | 0.615 |
| BWPU3Z | 185 | 0.0342 | 0.644 | 0.0455 | 0.538 | 0.0702 | 0.342 |
| 9HV39E | 395 | 0.198 | 7.66e-05 | 0.0144 | 0.775 | -0.00689 | 0.891 |

## 5. Positional noise by bond level (lag-1 covariance, µm² per axis; one-frame step pairs at constant k)

| movie | sigma2(k=1) | sigma2(k=2) | sigma2(k=3) | sigma2(k=4) | sigma2(k=5) | sigma2(k=6) | slope per bond | slope se |
|---|---|---|---|---|---|---|---|---|
| 8PXAOX | 8.97e-03 | -2.17e-03 | -2.99e-04 | 5.29e-04 | 2.59e-03 | -1.09e-03 | 4.63e-04 | 3.87e-04 |
| BWPU3Z | -2.70e-03 | 2.35e-03 | 4.82e-04 | 6.32e-04 | 6.36e-04 | 7.88e-04 | 2.34e-05 | 2.54e-04 |
| 9HV39E | 9.27e-03 | 1.80e-03 | -4.32e-05 | -2.96e-04 | 1.01e-03 | 1.47e-03 | -2.82e-04 | 4.81e-04 |
| pooled (inverse-variance) | 6.58e-03 | 4.37e-04 | 6.45e-05 | 4.50e-04 | 9.94e-04 | 6.14e-04 | nan | nan |
| pooled se | 2.75e-03 | 9.96e-04 | 5.33e-04 | 3.71e-04 | 3.40e-04 | 4.50e-04 | nan | nan |

## 6. Is D_anchor the ladder constant? First-step D of examples_kinetics against the prediction from the true rates and the fitted δ

Prediction: `generator.expected_first_step_d` (landing uniform in the frame before the first position, second bonds during the first step, mean mobility scale 1). Measured: noise-corrected mean first-step D over the true D_anchor (`nuisance.first_step_d`).

| movie | condition | particle | measured D_first/D_anchor | se | predicted, delta of its particle | z | predicted, pooled delta | 1/(1+delta) (no second bond) | delta implied by the measurement | implied delta, +-1 se |
|---|---|---|---|---|---|---|---|---|---|---|
| SAUJ7P | C09 | 9NA | 0.790 | 0.025 | 0.762 | 1.119 | 0.784 | 0.792 | 0.217 | 0.180..0.257 |
| FZKVZK | C12 | 9NA | 0.760 | 0.050 | 0.781 | -0.403 | 0.803 | 0.792 | 0.296 | 0.216..0.388 |
| X6BIQ3 | C06 | P22 | 0.871 | 0.032 | 0.828 | 1.337 | 0.800 | 0.844 | 0.125 | 0.084..0.169 |

Total run time 486 s.
