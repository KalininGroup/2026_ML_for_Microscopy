# Pre-registration of the blind real-data analysis (Tasks 1 and 3)

Recorded 2026-12-17 ~14:15 UTC, before any real panel was fitted to the theory grid and before the measured twist
angles were released (the local data view omits them; only quick-look images of the four maps had been inspected).
Code: `src/chreal/` (`realfit.CONFIG` is the frozen configuration).

## Question
Can theta, eps and w0/w1 be read from an STM cascade map alone, and when does a calibration (gate map, bias offset,
tip gating, resolution) or a transfer of calibration between scans create apparent physics?

## Data (spectra and instrument calibration only)
Wong 2020 Device A: Fig. 1c low-res and high-res. Oh 2021 Device A: Fig. 1c and Fig. 1d. The two devices are analysed
separately and never pooled. `chreal.panels.load_panel` whitelists `bias`, `gate`, `didv` and the fields
gate_to_filling, temperature_K, lockin, setpoint, site, field_T. No angle enters any fit.

## Primary estimator (per panel)
1. Field of view: |bias| <= 60 mV (or the panel range), columns with |nominal filling| <= 3.5.
2. Misfit of a cascade under one instrument configuration: mean over gate columns of 1 - max(0, rho)^2, rho being the
   correlation between measured and theory spectra after projecting an offset + slope out of both (free scale and
   smooth background per column).
3. Exhaustive nuisance search per cascade: extra broadening sigma_E in {0, 1, 2, 4} meV on top of the panel's thermal
   and lock-in kernels, r_cf in {0, 0.15, 0.3}, bias offset -3..3 meV (0.5), tip gating -1..1 meV per nu (0.25),
   V_cnp within +-2 V of the published value (0.25), lever arm within +-8 % (1 %). Candidates: the 86 IPT grid cascades.
4. Block bootstrap over filling (blocks of 0.25 in nu, 2000 resamples, seed 20261217); in each resample every
   cascade re-selects among its 32 best nuisance configurations. Selection frequencies f_c over the grid.
5. Reported point: theta = sum f_c theta_c, eps = sum f_c eps_c, w0w1 = sum f_c w0w1_c (grid values not required
   by the challenge). The single best-matching grid cascade is reported next to it.
6. Sigma (per parameter): quadrature sum of (a) the bootstrap standard deviation, (b) the leave-one-cascade-out
   (LOCO) RMS error of the same estimator on synthetic maps rendered in the same field of view with the public
   forward model (truth removed from the library: an off-library floor), and (c) for eps only, the absolute shift of
   the estimate when the CT-QMC reference (rendered in the same field of view) is fitted with the IPT library relative
   to a matched IPT run. Sigma is a lower bound under model misspecification and is described as such.
   An estimate on the edge of the theta grid (1.00 or 1.10) is flagged as a bound.

## Secondary analyses (reported whatever the outcome)
- Controls: published calibration held fixed (no nuisance search); the official Baseline matcher on the same panels.
- Feature ablations with the same estimator: low-energy window |V| <= 8 mV (pinning and resets), side-branch window
  8 < |V| <= 60 mV (branch energies), fillings within 0.25 of an integer (resets) versus mid-fillings (pinned
  windows), hole side versus electron side.
- Scan consistency: each pair fitted separately, and again on the common field of view; model-free registration of the
  two scans (gate offset, lever arm, bias offset) as a calibration-transfer test.
- Solver bias: the same feature definitions and the same fit applied to CT-QMC (cascade_plot_2, THF, no strain, 11.6 K,
  symmetric) and to IPT at the same point; off-grid IPT runs are compared with their grid neighbours and with
  interpolation (interpolation is never called a solver run).
- Model-free features (ridge, pinned windows, resets, branch energies) with tolerances 3/4/5 meV and smoothing
  1/1.5/2 meV as robustness checks.

## Blind protocol
`real_predictions.csv` (dataset, panel, theta, eps, w0w1, theta_sigma, eps_sigma, w0w1_sigma) is written by
`scripts/real_fit.py`, sealed once with the lab tool, and only then compared with the released angles. Nothing is
changed after unsealing; any later analysis is labelled post hoc.

## Disclosure
The analysis was coded with substantial AI assistance. The AI may hold background knowledge of the published papers;
the estimator above is algorithmic and was fixed before the fits, and no published angle is an input.
