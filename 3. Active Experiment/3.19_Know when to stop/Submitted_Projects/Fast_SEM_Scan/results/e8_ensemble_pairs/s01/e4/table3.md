# Table 3 (E4): accept / request / abstain, leave one specimen out

E8, post hoc extension, see logs/e8_choices_before_run.md. Seed 901 below (outer and inner) is the ensemble of training seeds [0, 1] (mean of their cached maps); tta_spread is the mean over the members of the per-member value. Seed features (seed_frac_spread, seed_pair_dice): on, last in the fixed order.

Outer seed 901; arm bse_low -> se_low -> bse_high; 12 held-out regions; tolerance 5 pp.

| Policy | Coverage | MAE all regions, forced answer (pp) | MAE accepted (pp) | Wrong stops of all | Wrong stops of accepted | Cost charged, low-view units (raw) | Cost SE free, low-view units (raw) |
|---|---|---|---|---|---|---|---|
| A. starter fitted: training_mean | 1.00 | 14.26 | 14.26 | 1.00 | 1.00 | n/a (419,430) | n/a (419,430) |
| A. starter fitted: always_low | 1.00 | 20.06 | 20.06 | 0.75 | 0.75 | n/a (419,430) | n/a (419,430) |
| A. starter fitted: always_high | 1.00 | 20.97 | 20.97 | 0.83 | 0.83 | n/a (10,905,190) | n/a (10,905,190) |
| A. starter fitted: random_upgrade | 1.00 | 19.48 | 19.48 | 0.67 | 0.67 | n/a (5,662,310) | n/a (5,662,310) |
| A. starter fitted: quality_gate | 1.00 | 22.35 | 22.35 | 0.92 | 0.92 | n/a (5,662,310) | n/a (5,662,310) |
| A. starter otsu: training_mean | 1.00 | 14.26 | 14.26 | 1.00 | 1.00 | n/a (419,430) | n/a (419,430) |
| A. starter otsu: always_low | 1.00 | 15.67 | 15.67 | 0.75 | 0.75 | n/a (419,430) | n/a (419,430) |
| A. starter otsu: always_high | 1.00 | 14.41 | 14.41 | 0.67 | 0.67 | n/a (10,905,190) | n/a (10,905,190) |
| A. starter otsu: random_upgrade | 1.00 | 14.43 | 14.43 | 0.58 | 0.58 | n/a (5,662,310) | n/a (5,662,310) |
| A. starter otsu: quality_gate | 1.00 | 15.09 | 15.09 | 0.75 | 0.75 | n/a (5,662,310) | n/a (5,662,310) |
| B. always_low | 1.00 (12/12) | 2.63 | 2.63 | 0.08 | 0.08 | 1.00 (419,430) | 1.00 (419,430) |
| B. always_bse_se_low | 1.00 (12/12) | 2.12 | 2.12 | 0.17 | 0.17 | 2.00 (838,861) | 1.00 (419,430) |
| B. always_high | 1.00 (12/12) | 1.54 | 1.54 | 0.00 | 0.00 | 27.67 (10,905,190) | 27.67 (10,905,190) |
| B. always_all | 1.00 (12/12) | 1.25 | 1.25 | 0.00 | 0.00 | 28.67 (11,324,621) | 27.67 (10,905,190) |
| B. always_se_low | 1.00 (12/12) | 4.81 | 4.81 | 0.33 | 0.33 | 2.00 (838,861); view alone 1.00 (419,430) | 1.00 (419,430); view alone 1.00 (419,430) |
| B. training_mean | 1.00 (12/12) | 14.26 | 14.26 | 1.00 | 1.00 | 1.00 (419,430) | 1.00 (419,430) |
| B. ours@B0 | 0.92 (11/12) | 2.63 | 2.52 | 0.08 | 0.08 | 1.00 (419,430) | 1.00 (419,430) |
| B. ours@B1 | 1.00 (12/12) | 2.37 | 2.37 | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. ours@B25 | 1.00 (12/12) | 2.37 | 2.37 | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. ours@B50 | 1.00 (12/12) | 2.37 | 2.37 | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. ours@B100 | 1.00 (12/12) | 2.37 | 2.37 | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. equal_cost_random@B0, charged cost matched | 1.00 (forced) | 2.63 (2.63-2.63) | 2.63 (2.63-2.63) | 0.08 | 0.08 | 1.00 (419,430) | 1.00 (419,430) |
| B. equal_cost_random@B0, SE free cost matched | 1.00 (forced) | 2.38 (1.53-3.23) | 2.38 (1.53-3.23) | 0.12 | 0.12 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B1, charged cost matched | 1.00 (forced) | 2.47 (2.37-2.57) | 2.47 (2.37-2.57) | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. equal_cost_random@B1, SE free cost matched | 1.00 (forced) | 2.38 (1.53-3.23) | 2.38 (1.53-3.23) | 0.12 | 0.12 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B25, charged cost matched | 1.00 (forced) | 2.47 (2.37-2.57) | 2.47 (2.37-2.57) | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. equal_cost_random@B25, SE free cost matched | 1.00 (forced) | 2.38 (1.53-3.23) | 2.38 (1.53-3.23) | 0.12 | 0.12 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B50, charged cost matched | 1.00 (forced) | 2.47 (2.37-2.57) | 2.47 (2.37-2.57) | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. equal_cost_random@B50, SE free cost matched | 1.00 (forced) | 2.38 (1.53-3.23) | 2.38 (1.53-3.23) | 0.12 | 0.12 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B100, charged cost matched | 1.00 (forced) | 2.47 (2.37-2.57) | 2.47 (2.37-2.57) | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. equal_cost_random@B100, SE free cost matched | 1.00 (forced) | 2.38 (1.53-3.23) | 2.38 (1.53-3.23) | 0.12 | 0.12 | 1.50 (629,146) | 1.00 (419,430) |

Equal-cost random rows: exact mean (min-max) over the equal-cost assignments; coverage 1 (forced answer), so MAE accepted = MAE all and both wrong-stop shares are equal.

## Decisions of ours@, outer seed 901, 12 regions

| Level | Accepted at stage 1 | Accepted at stage 2 | Accepted at stage 3 | Abstained | Wrong accepts | Unneeded requests | Abstained although within 5 pp | High-dwell views |
|---|---|---|---|---|---|---|---|---|
| ours@B0 | 11 | 0 | 0 | 1 | 1 | 0 | 1 | 0 |
| ours@B1 | 11 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |
| ours@B25 | 11 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |
| ours@B50 | 11 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |
| ours@B100 | 11 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |

## Random abstention at equal coverage, outer seed 901

- ours@B0: abstains 1 of 12 (per fold 0, 0, 1); 4 combinations. Accepted MAE ours 2.52 pp, random 2.63 (2.49-2.96) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 0.50.
- ours@B1: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.37 pp, random 2.37 (2.37-2.37) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.
- ours@B25: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.37 pp, random 2.37 (2.37-2.37) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.
- ours@B50: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.37 pp, random 2.37 (2.37-2.37) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.
- ours@B100: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.37 pp, random 2.37 (2.37-2.37) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.

## Equal-cost random arm, outer seed 901

- equal_cost_random@B0, charged cost matched: 20 draws (seeds 0-19) MAE all 2.63 (2.63-2.63) pp; exact 2.63 (2.63-2.63) pp; equal-cost set size per fold 1, 1, 1; share with fold MAE <= ours per fold 1.00, 1.00, 1.00.
- equal_cost_random@B0, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.42 (1.69-3.16) pp; exact 2.38 (1.53-3.23) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.50, 1.00, 1.00.
- equal_cost_random@B1, charged cost matched: 20 draws (seeds 0-19) MAE all 2.42 (2.37-2.57) pp; exact 2.47 (2.37-2.57) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B1, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.42 (1.69-3.16) pp; exact 2.38 (1.53-3.23) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.50, 1.00, 0.50.
- equal_cost_random@B25, charged cost matched: 20 draws (seeds 0-19) MAE all 2.42 (2.37-2.57) pp; exact 2.47 (2.37-2.57) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B25, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.42 (1.69-3.16) pp; exact 2.38 (1.53-3.23) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.50, 1.00, 0.50.
- equal_cost_random@B50, charged cost matched: 20 draws (seeds 0-19) MAE all 2.42 (2.37-2.57) pp; exact 2.47 (2.37-2.57) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B50, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.42 (1.69-3.16) pp; exact 2.38 (1.53-3.23) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.50, 1.00, 0.50.
- equal_cost_random@B100, charged cost matched: 20 draws (seeds 0-19) MAE all 2.42 (2.37-2.57) pp; exact 2.47 (2.37-2.57) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B100, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.42 (1.69-3.16) pp; exact 2.38 (1.53-3.23) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.50, 1.00, 0.50.

## Spread over outer seeds [901]

The same frozen risk models (fitted on inner seed 901) for every outer seed; min-max over the outer seeds.

Only outer seed 901 was evaluated.

## Order sensitivity, outer seed 901

- ours@B0, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 0.92 (0.92-0.92); MAE all 2.63 (2.63-2.63) pp; MAE accepted 2.52 (2.52-2.52) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 1.00 (1.00-1.00), SE free 1.00 (1.00-1.00) low-view units.
- ours@B1, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.37 (2.37-2.37) pp; MAE accepted 2.37 (2.37-2.37) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 1.08 (1.08-1.08), SE free 1.00 (1.00-1.00) low-view units.
- ours@B25, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.37 (2.37-2.37) pp; MAE accepted 2.37 (2.37-2.37) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 1.08 (1.08-1.08), SE free 1.00 (1.00-1.00) low-view units.
- ours@B50, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.37 (2.37-2.37) pp; MAE accepted 2.37 (2.37-2.37) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 1.08 (1.08-1.08), SE free 1.00 (1.00-1.00) low-view units.
- ours@B100, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.37 (2.37-2.37) pp; MAE accepted 2.37 (2.37-2.37) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 1.08 (1.08-1.08), SE free 1.00 (1.00-1.00) low-view units.

## The rule per fold

outer_AsCast (held-out AsCast):
- stage 1, bse_low: predicted error = max(0, 1.989 - 1.94 x (sdc - 0.957) / 0.02785 - 1.541 x (seed_frac_spread - 0.00324) / 0.004397) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 1.296 + 0.4412 x (thr_sens - 0.02112) / 0.02055 - 0.5334 x (sdc - 0.9337) / 0.05592) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 1.317 - 1.172 x (sdc - 0.9433) / 0.04825) pp; accept if at most 5 pp, otherwise abstain

outer_Q980_0h_WC (held-out Q980_0h_WC):
- stage 1, bse_low: predicted error = max(0, 7.596 + 2.315 x (thr_sens - 0.03637) / 0.03477 - 5.18 x (sdc - 0.813) / 0.2477) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 7.134 + 2.991 x (seed_frac_spread - 0.01641) / 0.01362 - 5.797 x (seed_pair_dice - 0.7986) / 0.2314) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 5.641 - 5.095 x (seed_pair_dice - 0.8538) / 0.1507) pp; accept if at most 5 pp, otherwise abstain

outer_Q980_9h_AC (held-out Q980_9h_AC):
- stage 1, bse_low: predicted error = max(0, 4.442 - 3.318 x (sdc - 0.9125) / 0.08515) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 4.838 - 1.438 x (tta_spread - 0.02167) / 0.01226 - 3.373 x (seed_pair_dice - 0.8188) / 0.1468) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 3.019 + 2.148 x (thr_sens - 0.04147) / 0.02645) pp; accept if at most 5 pp, otherwise abstain

Budget levels are caps per fold (the held-out regions of one specimen): B0 no extra view; B1 low-dwell extra views for every region, no high-dwell view; B25, B50, B100 low-dwell extras for every region and a high-dwell view (name ending in _high) for at most 25, 50, 100 % of the fold's regions, rounded down (1, 2, 4 of 4). Regions are processed in the starter Dataset's region order; a region that reaches the high-dwell stage gets the view while the fold's cap is not used up, otherwise it abstains.
Access: each region is a starter Replay built from its index entry, as the starter benchmark builds it. A policy obtains a view only through Replay.request; the view's cached probability map and meta.json entry are handed to it only after that (cache through Replay). Charged cost is Replay.cost. No policy receives a Dataset, a label or another region's data; training_mean reads its fold's training labels only. Every decision was made and decision_log.csv written before any held-out label was opened.
Block A: the starter's published controls (its threshold predictor, from its own summary.json files). Its policies acquire only bse_low and bse_high, so both cost conventions coincide; low-view units are not available from its summary. Block B: every policy on our segmenter (outer models). Claims about the stop rule come only from block B.
Risk models: the frozen per-fold, per-state models of E3 (results/e8_ensemble_pairs/s01/e3/risk_models.json, sha256 bbd31316a05175ebaea272777466b67c37750d48682f001c442a23c4c944188d), fitted on inner seed 901; outer seeds other than 901 reuse them (spread over outer seeds, risk models fitted on inner seed 901).
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so inner errors are probably larger and limits fitted on them are cautious.
Costs, two conventions: charged = every view pays its own Replay charge; SE free = an SE view costs nothing when the BSE view of the same dwell was acquired (as if recorded in the same scan). Low-view units = cost / the region's bse_low cost; costs are means over the regions of a specimen, then over specimens; raw cost in parentheses, in dwell microseconds x registered crop pixels (the starter's Replay proxy; not time or dose).
Metrics: the starter's summarize() (regions within a specimen, then specimens). MAE all regions uses the estimate at the final acquired state of every region, abstained regions included (forced answer); MAE accepted uses accepted regions only. Wrong stop: accepted with error > 5 pp, as a share of all regions and of accepted regions. Estimates: the preregistered fusion (section 5) of the state's views, p > 0.5. always_se_low: the se_low map alone; the Replay acquires bse_low first, so its cost includes bse_low, and the view alone is given beside it. training_mean: the mean reference fraction of the fold's training regions, at the cost of bse_low.
Equal-cost random: each region of a fold gets one prefix of the arm, answer forced there; the equal-cost set holds the assignments whose total fold cost equals that of ours@ at the level under the named convention (np.isclose, rtol 1e-12, atol 1e-6, as the starter's budget_matched_random). Exact: mean (min-max) over each fold's equal-cost set, then the mean over folds. Draws: seeds 0-19, numpy default_rng, folds in fixed order, one uniform pick per fold.
Random abstention: ours@'s final states and estimates are kept and every way to abstain the same number of regions per fold as ours did is enumerated. Unneeded request: an upgrade requested although the previous state's error was already at most 5 pp (counted per request).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:47:03-05:00 (2026-12-15T07:47:03+00:00 UTC).
