# Robustness check of the best single-feature wins (overnight 16-17 Dec)

**Verdict: two wins hold up and two do not.** Each test adds ONE thing to its model's kV+dose baseline (nothing stacked).

| Win being checked | Holds up? | Key evidence |
|---|---|---|
| **phase_resid in LR-A** (23 → 28/30, 78.7 → 92.4) | **Yes, strongly** | Bootstrap gain CI [+3, +31], P(gain>0) = 0.996. Shuffled-feature placebo: best of 200 = 85.4, and the real feature (92.4) beats all 200. Same 28/30 for every L2 from 0.01 to 3. On sim, helps Au, Si and bio when that specimen is held out |
| **ratio_osc in GRU** (crystal form) | **Yes** | Over 10 ensembles of 5 seeds: 84.7 vs 79.3 (wins 9/10). Same-settings control: +5.5, P = 0.96. Beats all 20 placebos (placebo mean 79.2). Neutral when a specimen is held out on sim |
| **shift_kick in GRU** (crystal form) | **No** | About half the gain comes from the training settings it picked, not from the feature. The baseline with the same settings averages 82.4 (feature 84.2), and that gap is not significant (P = 0.77). The shuffled-feature placebo scores just as well (85.3). In the **rule list** it is still a clean, explainable rule that flips only SrTiO3 021 |
| **Flat LR on the 40 step numbers, timing-fixed sim** (85.8) | **Not yet, too fragile** | The real score swings from 44 to 92 depending on the regularization strength C. Sim CV is lower than on the old sim (0.72 vs 0.76). 8 real cases change (6 better, 2 worse). Bootstrap vs old sim: CI [−2, +36] |

## Details
**phase_resid (LR-A + kV + dose, per-material scaling, L2 = 1)**
- Real 95% CI: baseline 58.5-92.7, with the feature 74.7-100.
- Per specimen on real (right/total): Au 2→4/4, Si 2→4/4, SrTiO3 3/4, bio 5→6/7, graphene and MOF unchanged.
- Held-out specimen on sim (macro-F1): Au 0.47→0.55, Si 0.49→0.58, SrTiO3 0.38→0.40, bio 0.39→0.45, graphene 0.71→0.64.
- **Caveat:** it relies on a per-material reference (the median of simulated sample cases). If a held-out crystal is scaled
  by the other crystals' reference instead (a "new material" test), the gain disappears (Au 0.43, SrTiO3 0.24). That's fine
  for the challenge, where the test uses the same 6 materials, but the jury should hear it.

**GRU (fixed settings from each thread; 50 single models per configuration)**
- Baseline: 79.3 (78.7-80.7), 23.3/30. + ratio_osc: 84.7 (76.6-90.7), 26.1/30. + shift_kick: 84.2 (76.6-92.4), 26.2/30.
- ratio_osc consistently flips Si 020 and Au 045 to instrument and Au 014 to sample, with no new errors in the 50-seed average.
- Held-out specimen on sim: neither feature helps an unseen specimen (SrTiO3 0.31-0.34 vs 0.25-0.32 for baseline at the same settings; the rest are equal within 0.05).

## What to use
- **Adopt:** phase_resid in LR-A, and ratio_osc (crystal form) in the GRU.
- **Optional:** shift_kick as one rule in the rule list (flips only 021, with a 2x margin). Not in the GRU.
- **Don't claim yet:** the flat-LR 85.8 on the timing-fixed sim.

Scripts and raw output: `overnight/robustness/` (`robust_lr_pr.py`, `robust_gru.py`, `robust_gru_ctrl.py`,
`robust_flat_lr.py`, `*.txt`).
