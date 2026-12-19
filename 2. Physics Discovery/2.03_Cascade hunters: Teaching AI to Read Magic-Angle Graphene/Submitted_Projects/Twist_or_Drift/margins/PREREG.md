# Prespecification: does a small relative angle margin mark a twist-angle call that should not be trusted?

Written 2026-12-17 between 22:23Z and 22:40Z (lab clock), before any test condition was fitted. Locked by `LOCK.json`
(digests of this file, `mcommon.py`, `run_test.py`, `analyze.py`). `run_test.py` refuses to run without a matching lock.

## 1. Origin and question

Exploratory observation (review of 17 December, Section 4, item 4; one noiseless run, 16 touching or nested windows):
with the frozen Task 2 fitter, the relative chi-square gap to the best member with *another angle* was 0.004 to 0.096
for a CT-QMC map and at least 0.118 for three IPT controls (library 1.04 and 1.06 degrees, off-grid 1.05 degrees).
Proposed rule: a gap below 0.10 flags a spectrum the library cannot describe and an angle that should not be trusted.

Question: does that rule survive fresh materials, pixel-disjoint windows and task-like noise, and what does a small
margin diagnose: the solver (CT-QMC against IPT), a missing library point, or a wrong angle?

## 2. Estimator, statistic, units

- Estimator: the frozen CPU fitter `chid.fit.Fitter("hard")` of the public package (86 library members, 4 profiles,
  1,000 gate maps, shifts, cubic background). No GPU, no paired profiler, no retraining, no tuning.
- chi2[k] = minimum over the 4 profiles of the weighted residual sum of squares of member k (dimensionless: the map is
  divided by its median |dI/dV|, weights are normalised to mean 1).
- Angle call theta_hat = angle of the member with the smallest chi2 (degrees).
- Margin m = (chi2_other - chi2_best) / chi2_best, where chi2_other is the smallest chi2 among members whose angle
  differs from theta_hat. Dimensionless. It is not a likelihood ratio and no calibration of it is assumed.
- Rule R1 (locked, uncalibrated): trust the call if m >= 0.10, flag it if m < 0.10.
- Outcome: a call is wrong if |theta_hat - theta_true| > 0.02 degrees (challenge tolerance; coded as > 0.021).
  For CT-QMC, theta_true is the nominal 1.05 degrees of the table. This assignment is conditional; CT-QMC rows are never
  pooled with the IPT rows in a wrong-angle analysis.

## 3. Materials (the unit of inference) and observations

23 spectra. Groups (independent materials in brackets):
- L [8] library members, truth in the library: (1.00, 6, .8) (1.02, 6, .8) (1.02, 7, .8) (1.04, 6, .9) (1.08, 5, .8)
  (1.08, 6, .8) (1.10, 6, .8) (1.10, 8, .8). Chosen by rule: the grid neighbour of each U material on the side away
  from 1.05 (for the U material (1.05, 6, .85): (1.04, 6, .9)).
- M [the same 8 spectra and maps] with the true member removed from the library before fitting (missing point, angle on the grid).
- U [8] IPT runs never used with this statistic, angle between grid nodes: 1.01, 1.03, 1.07, 1.09 (eps 6, ratio 0.8),
  (1.03, 7, .8), (1.07, 5, .8), (1.09, 8, .8), (1.05, 6, .85).
- O [4] IPT runs outside the grid range: 0.96, 0.98, 1.12, 1.14 (eps 6, ratio 0.8). For 0.96 and 1.14 every call is wrong by construction.
- Q [1 matched + 2 auxiliary] CT-QMC, rows sorted by (occupation, energy): `cascade_plot_2` (11.6 K, no strain; the
  material of the exploratory run), `cascade_plot_3` (0.15 % strain) and `cascade_plot_6` (46.4 K). The auxiliary maps add
  strain or temperature mismatch to the solver difference; they are reported separately and count as one solver family.
Excluded as already seen: off-grid IPT (1.05, 6, .8), library (1.04, 6, .8) and (1.06, 6, .8) (pilot only).

Every truth carries the total local weight (f + c), as the CT-QMC table does. The fitter allows at most 0.3 of the c
weight, so the projection is misspecified for all truths alike.

Blocks (run in this order; only complete blocks are analysed):
1. `clean` rep 0: the noiseless settings of the exploratory run (11.6 K, 1 mV modulation, nominal gate).
2. `task` rep 0, 1, 2: the official hard / mixed recipe (`params_for(PROFILES["mixed"], LEVELS["hard"], rng, jitter=(0.7, 1.3))`,
   `make_pseudo(..., max_nu_gap=0.151)`, all noise and distortion families on) with `r_cf := 1`.
   Seed of a map: `SeedSequence([20261717, material_index, rep])`; L and M share maps.
Windows: official bias axis restricted to |V| <= 40 mV (100 samples) times gate 0..15 V (`w1`) and 16..31 V (`w2`),
16 columns each, pixel-disjoint. Positive gate only: the IPT library is particle-hole mirrored, so a negative-gate
window would repeat the same spectrum. 31 material-library combinations x 2 windows x 4 blocks = 248 fits.

## 4. Comparators (intentionally strong)

- Calibrated per-pixel loss: loss = chi2_best / n_pixels; flag if loss > tau, tau = the largest loss of the L group in the
  same condition and window, leaving out the observation's own material. Score for ranking: loss / tau. This comparator
  is given the exact noise and instrument regime through matched in-library fits; R1 gets no calibration.
- Calibrated margin RM (same calibration, smallest L margin) and the entry's posterior near-hit probability (ranking only).
- R2 (secondary): trust if m >= 0.10 and theta_hat is not a library edge angle (1.00 or 1.10).

## 5. Analyses and verdicts (per condition; `task` is primary, `clean` is the replication of the exploratory setting)

Material-cluster bootstrap, 2,000 draws, seed 20261718. A material is "flagged" if at least half of its observations in
the condition have m < 0.10.
- K1 wrong-angle flag (primary set: IPT truths absent from the library, M + U + O; also M + U, U + O and all IPT).
  SUPPORTED if AUC(m; wrong against right) >= 0.75, its 95 % lower bound > 0.5 and the wrong rate among trusted calls is at
  most half the base rate. REFUTED if AUC <= 0.5 or the wrong rate among trusted calls is at least the base rate.
  NOT ESTIMABLE with fewer than 5 wrong or 5 right observations. Otherwise INCONCLUSIVE.
- K2 solver flag. SUPPORTED in a condition if `cascade_plot_2` is flagged and at most 1 of the 8 U materials is flagged;
  REFUTED if 3 or more U materials are flagged or `cascade_plot_2` is not; otherwise INCONCLUSIVE. Overall: supported only
  if supported in both conditions. One CT-QMC parameter point: support would be a necessary condition, not a general result.
- K3 missing-point flag: met if at least 6 of 8 materials are flagged in U and in M and at most 1 in L.
- K4 out-of-range blind spot: present if more than half of the observations of 0.96 and 1.14 degrees are trusted by R1.
- Selective error: for each set and rule, trusted and flagged counts, wrong calls in each, coverage and selective risk;
  wrong calls among the same number of most-trusted observations ranked by margin, calibrated loss and p_near.
- Head to head: AUC(margin) - AUC(calibrated loss) with its bootstrap interval.

Forecasts recorded before the run (author's): K2 holds in `clean` and weakens in `task` (pilot margins of an in-library
map were 0.20 and 0.43 under task noise); K4 blind spot present; K1 on M + U + O not supported, because the certain errors
(0.96, 1.14) are expected at the edge with large margins; the calibrated loss is at least as good as the margin for the solver.

## 6. Pilot (no test condition fitted)

`pilot.py`: 92 maps (23 spectra x 4 blocks) rendered, all finite, no column beyond the theory range, windows disjoint,
16 x 100 samples; true filling range of the task maps: w1 -0.15 to 1.85, w2 1.42 to 3.81. Parity with the exploratory
control (library 1.04, gate 0..16 V): loss 0.024148207287860556, margin 1.2433871999010246, both identical.
Timing 1.6 to 1.8 s per fit. Mechanics checked on library (1.06, 6, .8) with a pilot-only seed, with and without removal.

## 7. Limits fixed in advance

One CT-QMC parameter point; 8 + 4 off-library IPT materials, 7 of 12 in the (eps 6, ratio 0.8) family; one estimator;
synthetic instrument; closed IPT library. Repeated renderings measure stability of a material's verdict, not new
materials. Any departure from this file is recorded in `ACCOUNT.md` with its reason and the digest of the changed file.
