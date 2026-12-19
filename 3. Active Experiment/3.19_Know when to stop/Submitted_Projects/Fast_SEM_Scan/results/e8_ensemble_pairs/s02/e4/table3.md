# Table 3 (E4): accept / request / abstain, leave one specimen out

E8, post hoc extension, see logs/e8_choices_before_run.md. Seed 902 below (outer and inner) is the ensemble of training seeds [0, 2] (mean of their cached maps); tta_spread is the mean over the members of the per-member value. Seed features (seed_frac_spread, seed_pair_dice): on, last in the fixed order.

Outer seed 902; arm bse_low -> se_low -> bse_high; 12 held-out regions; tolerance 5 pp.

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
| B. always_low | 1.00 (12/12) | 2.87 | 2.87 | 0.17 | 0.17 | 1.00 (419,430) | 1.00 (419,430) |
| B. always_bse_se_low | 1.00 (12/12) | 2.39 | 2.39 | 0.17 | 0.17 | 2.00 (838,861) | 1.00 (419,430) |
| B. always_high | 1.00 (12/12) | 1.35 | 1.35 | 0.00 | 0.00 | 27.67 (10,905,190) | 27.67 (10,905,190) |
| B. always_all | 1.00 (12/12) | 1.40 | 1.40 | 0.00 | 0.00 | 28.67 (11,324,621) | 27.67 (10,905,190) |
| B. always_se_low | 1.00 (12/12) | 5.03 | 5.03 | 0.33 | 0.33 | 2.00 (838,861); view alone 1.00 (419,430) | 1.00 (419,430); view alone 1.00 (419,430) |
| B. training_mean | 1.00 (12/12) | 14.26 | 14.26 | 1.00 | 1.00 | 1.00 (419,430) | 1.00 (419,430) |
| B. ours@B0 | 0.92 (11/12) | 2.87 | 2.68 | 0.08 | 0.08 | 1.00 (419,430) | 1.00 (419,430) |
| B. ours@B1 | 0.92 (11/12) | 2.69 | 2.68 | 0.08 | 0.08 | 1.08 (445,645) | 1.00 (419,430) |
| B. ours@B25 | 1.00 (12/12) | 2.45 | 2.45 | 0.08 | 0.08 | 3.86 (1,319,458) | 3.78 (1,293,244) |
| B. ours@B50 | 1.00 (12/12) | 2.45 | 2.45 | 0.08 | 0.08 | 3.86 (1,319,458) | 3.78 (1,293,244) |
| B. ours@B100 | 1.00 (12/12) | 2.45 | 2.45 | 0.08 | 0.08 | 3.86 (1,319,458) | 3.78 (1,293,244) |
| B. equal_cost_random@B0, charged cost matched | 1.00 (forced) | 2.87 (2.87-2.87) | 2.87 (2.87-2.87) | 0.17 | 0.17 | 1.00 (419,430) | 1.00 (419,430) |
| B. equal_cost_random@B0, SE free cost matched | 1.00 (forced) | 2.63 (1.85-3.41) | 2.63 (1.85-3.41) | 0.17 | 0.17 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B1, charged cost matched | 1.00 (forced) | 2.76 (2.69-2.82) | 2.76 (2.69-2.82) | 0.12 | 0.12 | 1.08 (445,645) | 1.00 (419,430) |
| B. equal_cost_random@B1, SE free cost matched | 1.00 (forced) | 2.63 (1.85-3.41) | 2.63 (1.85-3.41) | 0.17 | 0.17 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B25, charged cost matched | 1.00 (forced) | 2.63 (2.45-2.80) | 2.63 (2.45-2.80) | 0.12 | 0.12 | 3.86 (1,319,458) | 3.78 (1,293,244) |
| B. equal_cost_random@B25, SE free cost matched | 1.00 (forced) | 2.51 (1.61-3.39) | 2.51 (1.61-3.39) | 0.16 | 0.16 | 3.76 (1,520,435) | 3.22 (1,293,244) |
| B. equal_cost_random@B50, charged cost matched | 1.00 (forced) | 2.63 (2.45-2.80) | 2.63 (2.45-2.80) | 0.12 | 0.12 | 3.86 (1,319,458) | 3.78 (1,293,244) |
| B. equal_cost_random@B50, SE free cost matched | 1.00 (forced) | 2.51 (1.61-3.39) | 2.51 (1.61-3.39) | 0.16 | 0.16 | 3.76 (1,520,435) | 3.22 (1,293,244) |
| B. equal_cost_random@B100, charged cost matched | 1.00 (forced) | 2.63 (2.45-2.80) | 2.63 (2.45-2.80) | 0.12 | 0.12 | 3.86 (1,319,458) | 3.78 (1,293,244) |
| B. equal_cost_random@B100, SE free cost matched | 1.00 (forced) | 2.51 (1.61-3.39) | 2.51 (1.61-3.39) | 0.16 | 0.16 | 3.76 (1,520,435) | 3.22 (1,293,244) |

Equal-cost random rows: exact mean (min-max) over the equal-cost assignments; coverage 1 (forced answer), so MAE accepted = MAE all and both wrong-stop shares are equal.

## Decisions of ours@, outer seed 902, 12 regions

| Level | Accepted at stage 1 | Accepted at stage 2 | Accepted at stage 3 | Abstained | Wrong accepts | Unneeded requests | Abstained although within 5 pp | High-dwell views |
|---|---|---|---|---|---|---|---|---|
| ours@B0 | 11 | 0 | 0 | 1 | 1 | 0 | 0 | 0 |
| ours@B1 | 11 | 0 | 0 | 1 | 1 | 0 | 1 | 0 |
| ours@B25 | 11 | 0 | 1 | 0 | 1 | 1 | 0 | 1 |
| ours@B50 | 11 | 0 | 1 | 0 | 1 | 1 | 0 | 1 |
| ours@B100 | 11 | 0 | 1 | 0 | 1 | 1 | 0 | 1 |

## Random abstention at equal coverage, outer seed 902

- ours@B0: abstains 1 of 12 (per fold 0, 0, 1); 4 combinations. Accepted MAE ours 2.68 pp, random 2.87 (2.68-3.22) pp; wrong stops of all ours 0.08, random 0.15 (0.08-0.17); of accepted ours 0.08, random 0.17 (0.08-0.19); share of combinations with accepted MAE <= ours 0.25.
- ours@B1: abstains 1 of 12 (per fold 0, 0, 1); 4 combinations. Accepted MAE ours 2.68 pp, random 2.69 (2.51-2.98) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 0.75.
- ours@B25: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.45 pp, random 2.45 (2.45-2.45) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.
- ours@B50: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.45 pp, random 2.45 (2.45-2.45) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.
- ours@B100: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.45 pp, random 2.45 (2.45-2.45) pp; wrong stops of all ours 0.08, random 0.08 (0.08-0.08); of accepted ours 0.08, random 0.08 (0.08-0.08); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.

## Equal-cost random arm, outer seed 902

- equal_cost_random@B0, charged cost matched: 20 draws (seeds 0-19) MAE all 2.87 (2.87-2.87) pp; exact 2.87 (2.87-2.87) pp; equal-cost set size per fold 1, 1, 1; share with fold MAE <= ours per fold 1.00, 1.00, 1.00.
- equal_cost_random@B0, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.67 (2.01-3.28) pp; exact 2.63 (1.85-3.41) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.56, 1.00, 1.00.
- equal_cost_random@B1, charged cost matched: 20 draws (seeds 0-19) MAE all 2.73 (2.69-2.82) pp; exact 2.76 (2.69-2.82) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B1, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.67 (2.01-3.28) pp; exact 2.63 (1.85-3.41) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.56, 1.00, 0.50.
- equal_cost_random@B25, charged cost matched: 20 draws (seeds 0-19) MAE all 2.54 (2.45-2.80) pp; exact 2.63 (2.45-2.80) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B25, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.55 (1.86-3.17) pp; exact 2.51 (1.61-3.39) pp; equal-cost set size per fold 16, 16, 32; share with fold MAE <= ours per fold 0.56, 1.00, 0.25.
- equal_cost_random@B50, charged cost matched: 20 draws (seeds 0-19) MAE all 2.54 (2.45-2.80) pp; exact 2.63 (2.45-2.80) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B50, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.55 (1.86-3.17) pp; exact 2.51 (1.61-3.39) pp; equal-cost set size per fold 16, 16, 32; share with fold MAE <= ours per fold 0.56, 1.00, 0.25.
- equal_cost_random@B100, charged cost matched: 20 draws (seeds 0-19) MAE all 2.54 (2.45-2.80) pp; exact 2.63 (2.45-2.80) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B100, SE free cost matched: 20 draws (seeds 0-19) MAE all 2.55 (1.86-3.17) pp; exact 2.51 (1.61-3.39) pp; equal-cost set size per fold 16, 16, 32; share with fold MAE <= ours per fold 0.56, 1.00, 0.25.

## Spread over outer seeds [902]

The same frozen risk models (fitted on inner seed 902) for every outer seed; min-max over the outer seeds.

Only outer seed 902 was evaluated.

## Order sensitivity, outer seed 902

- ours@B0, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 0.92 (0.92-0.92); MAE all 2.87 (2.87-2.87) pp; MAE accepted 2.68 (2.68-2.68) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 1.00 (1.00-1.00), SE free 1.00 (1.00-1.00) low-view units.
- ours@B1, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 0.92 (0.92-0.92); MAE all 2.69 (2.69-2.69) pp; MAE accepted 2.68 (2.68-2.68) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 1.08 (1.08-1.08), SE free 1.00 (1.00-1.00) low-view units.
- ours@B25, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.45 (2.45-2.45) pp; MAE accepted 2.45 (2.45-2.45) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 3.86 (3.86-3.86), SE free 3.78 (3.78-3.78) low-view units.
- ours@B50, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.45 (2.45-2.45) pp; MAE accepted 2.45 (2.45-2.45) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 3.86 (3.86-3.86), SE free 3.78 (3.78-3.78) low-view units.
- ours@B100, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.45 (2.45-2.45) pp; MAE accepted 2.45 (2.45-2.45) pp; wrong stops of all 0.08 (0.08-0.08), of accepted 0.08 (0.08-0.08); cost charged 3.86 (3.86-3.86), SE free 3.78 (3.78-3.78) low-view units.

## The rule per fold

outer_AsCast (held-out AsCast):
- stage 1, bse_low: predicted error = max(0, 2.122 - 1.864 x (sdc - 0.9549) / 0.03376 - 1.371 x (tta_spread - 0.00698) / 0.01257) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 1.327 + 0.3265 x (uncertain_share - 0.03705) / 0.03052 - 0.6915 x (sdc - 0.9329) / 0.05686) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 1.289 - 1.132 x (sdc - 0.9433) / 0.04739) pp; accept if at most 5 pp, otherwise abstain

outer_Q980_0h_WC (held-out Q980_0h_WC):
- stage 1, bse_low: predicted error = max(0, 7.227 - 7.421 x (sdc - 0.8013) / 0.2865) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 7.893 - 7.45 x (sdc - 0.7028) / 0.298 + 1.676 x (tta_spread - 0.01292) / 0.005207) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 5.73 - 1.605 x (boundary_len - 0.008473) / 0.005947 - 4.025 x (sdc - 0.8109) / 0.1584) pp; accept if at most 5 pp, otherwise abstain

outer_Q980_9h_AC (held-out Q980_9h_AC):
- stage 1, bse_low: predicted error = max(0, 4.165 - 2.763 x (sdc - 0.9116) / 0.08814) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 5.608 - 0.9151 x (disagree_frac - 0.1389) / 0.08789 - 4.3 x (seed_pair_dice - 0.8439) / 0.1466) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 3.112 + 2.229 x (uncertain_share - 0.143) / 0.08019 - 2.031 x (disagree_frac - 0.1468) / 0.07978) pp; accept if at most 5 pp, otherwise abstain

Budget levels are caps per fold (the held-out regions of one specimen): B0 no extra view; B1 low-dwell extra views for every region, no high-dwell view; B25, B50, B100 low-dwell extras for every region and a high-dwell view (name ending in _high) for at most 25, 50, 100 % of the fold's regions, rounded down (1, 2, 4 of 4). Regions are processed in the starter Dataset's region order; a region that reaches the high-dwell stage gets the view while the fold's cap is not used up, otherwise it abstains.
Access: each region is a starter Replay built from its index entry, as the starter benchmark builds it. A policy obtains a view only through Replay.request; the view's cached probability map and meta.json entry are handed to it only after that (cache through Replay). Charged cost is Replay.cost. No policy receives a Dataset, a label or another region's data; training_mean reads its fold's training labels only. Every decision was made and decision_log.csv written before any held-out label was opened.
Block A: the starter's published controls (its threshold predictor, from its own summary.json files). Its policies acquire only bse_low and bse_high, so both cost conventions coincide; low-view units are not available from its summary. Block B: every policy on our segmenter (outer models). Claims about the stop rule come only from block B.
Risk models: the frozen per-fold, per-state models of E3 (results/e8_ensemble_pairs/s02/e3/risk_models.json, sha256 109efee4d3cac1a27810de16cd73213136145862ad883dabf2fb9936d585901a), fitted on inner seed 902; outer seeds other than 902 reuse them (spread over outer seeds, risk models fitted on inner seed 902).
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so inner errors are probably larger and limits fitted on them are cautious.
Costs, two conventions: charged = every view pays its own Replay charge; SE free = an SE view costs nothing when the BSE view of the same dwell was acquired (as if recorded in the same scan). Low-view units = cost / the region's bse_low cost; costs are means over the regions of a specimen, then over specimens; raw cost in parentheses, in dwell microseconds x registered crop pixels (the starter's Replay proxy; not time or dose).
Metrics: the starter's summarize() (regions within a specimen, then specimens). MAE all regions uses the estimate at the final acquired state of every region, abstained regions included (forced answer); MAE accepted uses accepted regions only. Wrong stop: accepted with error > 5 pp, as a share of all regions and of accepted regions. Estimates: the preregistered fusion (section 5) of the state's views, p > 0.5. always_se_low: the se_low map alone; the Replay acquires bse_low first, so its cost includes bse_low, and the view alone is given beside it. training_mean: the mean reference fraction of the fold's training regions, at the cost of bse_low.
Equal-cost random: each region of a fold gets one prefix of the arm, answer forced there; the equal-cost set holds the assignments whose total fold cost equals that of ours@ at the level under the named convention (np.isclose, rtol 1e-12, atol 1e-6, as the starter's budget_matched_random). Exact: mean (min-max) over each fold's equal-cost set, then the mean over folds. Draws: seeds 0-19, numpy default_rng, folds in fixed order, one uniform pick per fold.
Random abstention: ours@'s final states and estimates are kept and every way to abstain the same number of regions per fold as ours did is enumerated. Unneeded request: an upgrade requested although the previous state's error was already at most 5 pp (counted per request).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:48:52-05:00 (2026-12-15T07:48:52+00:00 UTC).
