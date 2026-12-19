---
title: "Cascade hunters (MIC Hackathon 3, task 2.3): parameter inference for magic-angle graphene cascades"
author: "Maximal Intelligence"
---

**Abstract.** Recover the theory parameters behind simulated STM maps of magic-angle graphene cascades, then find the best match for real samples and where the theory fails. A CNN trained on 120,000 maps from the organisers' simulator picks one of the 86 theory grid points. It scores 1.000 on the 60 public dev items against the organisers' baseline of 0.833; the test score is hidden. No real sample is matched to a single grid point: the fits need maximal smearing.


**Challenge** by Andrey Ustyuzhanin (Constructor), <https://github.com/omniscale-ai/cascade-hunters>. Recover the theory parameters (θ, ε, w0/w1; 86 grid points) behind simulated STM dI/dV maps (60 dev items with public answers, 240 test items with hidden answers) and beat the organisers' baseline; then give the best match for each real sample and say where the theory fails. The starter also asks for a cascade-feature comparison and, as an unscored stretch goal, new solver runs between grid points.

**Approach.** A CNN classifier over the 86 grid cascades, trained on 120,000 maps simulated with the organisers' public forward model. Input: one dI/dV map. Output: the most probable grid point, with σ taken from the posterior. For real samples, a learning-free fit of the same 86 templates with broadening, calibration and tip-gating nuisances ranks the grid points.

![Dev scores](figures/dev_scores.png){width=48%} ![Real-data identifiability](figures/model_real_identifiability.png){width=50%}

| Asked for | Delivered | Status |
|---|---|---|
| Parameters of each pseudo-experiment, dev (synthetic, public answers, n = 60) | official score **1.000** (20/20 per tier); organisers' baseline 0.833 | beats baseline |
| Parameters of each pseudo-experiment, test (n = 240) | 240 predictions in the organisers' format | score hidden |
| Best match for each real sample (published measurements) | 12 of 20 panels fitted | partly met |
| Where the theory fails | three findings, below | met |

**How the score is calculated.** Each item is one simulated dI/dV map (188 bias × 70 gate values) made from one of the 86 grid points. A prediction is a near hit if θ is within 0.02°, ε within 1 and w0/w1 identical. The official score is the near-hit rate per difficulty tier, weighted easy 1, medium 2, hard 3. Ours: (1·20/20 + 2·20/20 + 3·20/20)/6 = 1.000; all 60 are also exact hits. Organisers' baseline: (1·19/20 + 2·15/20 + 3·17/20)/6 = 0.833.

| Input map (tier) | True θ, ε, w0/w1 | Ours (±σ on θ, ε) | Baseline |
|---|---|---|---|
| pe_0667 (easy) | 1.10°, 8, 0.8 | 1.10°, 8, 0.8 | 1.10°, 8, 0.8 |
| pe_0498 (medium) | 1.00°, 7, 0.8 | 1.00° ± 0.009, 7 ± 0.3, 0.8 | 1.04°, 8, 0.8: miss |
| pe_0896 (hard) | 1.10°, 7, 0.8 | 1.10° ± 0.010, 7 ± 0.3, 0.8 | 1.06°, 6, 0.7: miss |
| pe_2730 (hard) | 1.10°, 10, 0.8 | 1.10° ± 0.011, 10 ± 0.6, 0.8 | 1.04°, 10, 0.7: miss |

**Real samples.** The best-matching grid points scatter between twist angles 1.02° and 1.10° and dielectric constants 4 to 10, with no consistent answer across samples (full list in the README). The fitted twist angle does not track the twist angle the authors measured.

**Where the theory fails.**

- **No grid point is identified.** The best and second-best fits are almost equally good, and panels from the same device pick different winners.
- **The theory reaches the data only by smearing.** In every STM panel the fit pushes broadening and tip gating to their limits.
- **The chemical-potential curves all pick the weakest-interaction corner of the grid,** again pointing to physics the grid does not contain.

**Not met.**

- **8 of 20 real panels are not fitted.** One is an optical measurement that needs its own pipeline; for the other seven the reason is unknown.
- **The cascade-feature comparison and the stretch-goal solver runs were not attempted.**

**Limits.**

- 1.000 is a dev score on grid points the model was trained on; the test score and accuracy between grid points are unknown.
- The CNN has never seen a real spectrum, so the real-sample matches are rankings, not identifications.

*Code* under the MIT licence; data under the licences of their sources (xiao2026 and yu2022 are not openly licensed; no figure here shows them). Developed with AI coding agents (Claude and GPT models) under human direction.
