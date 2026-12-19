# Table 3 (E4): accept / request / abstain, leave one specimen out

Outer seed 0; arm bse_low -> se_low -> bse_high; 12 held-out regions; tolerance 5 pp.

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
| B. always_low | 1.00 (12/12) | 2.43 | 2.43 | 0.00 | 0.00 | 1.00 (419,430) | 1.00 (419,430) |
| B. always_bse_se_low | 1.00 (12/12) | 1.48 | 1.48 | 0.00 | 0.00 | 2.00 (838,861) | 1.00 (419,430) |
| B. always_high | 1.00 (12/12) | 1.47 | 1.47 | 0.00 | 0.00 | 27.67 (10,905,190) | 27.67 (10,905,190) |
| B. always_all | 1.00 (12/12) | 1.14 | 1.14 | 0.00 | 0.00 | 28.67 (11,324,621) | 27.67 (10,905,190) |
| B. always_se_low | 1.00 (12/12) | 3.25 | 3.25 | 0.17 | 0.17 | 2.00 (838,861); view alone 1.00 (419,430) | 1.00 (419,430); view alone 1.00 (419,430) |
| B. training_mean | 1.00 (12/12) | 14.26 | 14.26 | 1.00 | 1.00 | 1.00 (419,430) | 1.00 (419,430) |
| B. ours@B0 | 0.75 (9/12) | 2.43 | 2.53 | 0.00 | 0.00 | 1.00 (419,430) | 1.00 (419,430) |
| B. ours@B1 | 0.92 (11/12) | 2.26 | 2.43 | 0.00 | 0.00 | 1.25 (498,074) | 1.00 (419,430) |
| B. ours@B25 | 1.00 (12/12) | 2.20 | 2.20 | 0.00 | 0.00 | 4.03 (1,371,887) | 3.78 (1,293,244) |
| B. ours@B50 | 1.00 (12/12) | 2.20 | 2.20 | 0.00 | 0.00 | 4.03 (1,371,887) | 3.78 (1,293,244) |
| B. ours@B100 | 1.00 (12/12) | 2.20 | 2.20 | 0.00 | 0.00 | 4.03 (1,371,887) | 3.78 (1,293,244) |
| B. equal_cost_random@B0, charged cost matched | 1.00 (forced) | 2.43 (2.43-2.43) | 2.43 (2.43-2.43) | 0.00 | 0.00 | 1.00 (419,430) | 1.00 (419,430) |
| B. equal_cost_random@B0, SE free cost matched | 1.00 (forced) | 1.95 (1.40-2.51) | 1.95 (1.40-2.51) | 0.00 | 0.00 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B1, charged cost matched | 1.00 (forced) | 2.32 (2.26-2.38) | 2.32 (2.26-2.38) | 0.00 | 0.00 | 1.25 (498,074) | 1.00 (419,430) |
| B. equal_cost_random@B1, SE free cost matched | 1.00 (forced) | 1.95 (1.40-2.51) | 1.95 (1.40-2.51) | 0.00 | 0.00 | 1.50 (629,146) | 1.00 (419,430) |
| B. equal_cost_random@B25, charged cost matched | 1.00 (forced) | 2.28 (2.20-2.37) | 2.28 (2.20-2.37) | 0.00 | 0.00 | 4.03 (1,371,887) | 3.78 (1,293,244) |
| B. equal_cost_random@B25, SE free cost matched | 1.00 (forced) | 1.88 (1.33-2.50) | 1.88 (1.33-2.50) | 0.00 | 0.00 | 3.76 (1,520,435) | 3.22 (1,293,244) |
| B. equal_cost_random@B50, charged cost matched | 1.00 (forced) | 2.28 (2.20-2.37) | 2.28 (2.20-2.37) | 0.00 | 0.00 | 4.03 (1,371,887) | 3.78 (1,293,244) |
| B. equal_cost_random@B50, SE free cost matched | 1.00 (forced) | 1.88 (1.33-2.50) | 1.88 (1.33-2.50) | 0.00 | 0.00 | 3.76 (1,520,435) | 3.22 (1,293,244) |
| B. equal_cost_random@B100, charged cost matched | 1.00 (forced) | 2.28 (2.20-2.37) | 2.28 (2.20-2.37) | 0.00 | 0.00 | 4.03 (1,371,887) | 3.78 (1,293,244) |
| B. equal_cost_random@B100, SE free cost matched | 1.00 (forced) | 1.88 (1.33-2.50) | 1.88 (1.33-2.50) | 0.00 | 0.00 | 3.76 (1,520,435) | 3.22 (1,293,244) |

Equal-cost random rows: exact mean (min-max) over the equal-cost assignments; coverage 1 (forced answer), so MAE accepted = MAE all and both wrong-stop shares are equal.

## Decisions of ours@, outer seed 0, 12 regions

| Level | Accepted at stage 1 | Accepted at stage 2 | Accepted at stage 3 | Abstained | Wrong accepts | Unneeded requests | Abstained although within 5 pp | High-dwell views |
|---|---|---|---|---|---|---|---|---|
| ours@B0 | 9 | 0 | 0 | 3 | 0 | 0 | 3 | 0 |
| ours@B1 | 9 | 2 | 0 | 1 | 0 | 3 | 1 | 0 |
| ours@B25 | 9 | 2 | 1 | 0 | 0 | 4 | 0 | 1 |
| ours@B50 | 9 | 2 | 1 | 0 | 0 | 4 | 0 | 1 |
| ours@B100 | 9 | 2 | 1 | 0 | 0 | 4 | 0 | 1 |

## Random abstention at equal coverage, outer seed 0

- ours@B0: abstains 3 of 12 (per fold 2, 0, 1); 24 combinations. Accepted MAE ours 2.53 pp, random 2.43 (1.87-3.08) pp; wrong stops of all ours 0.00, random 0.00 (0.00-0.00); of accepted ours 0.00, random 0.00 (0.00-0.00); share of combinations with accepted MAE <= ours 0.67.
- ours@B1: abstains 1 of 12 (per fold 0, 0, 1); 4 combinations. Accepted MAE ours 2.43 pp, random 2.26 (2.02-2.48) pp; wrong stops of all ours 0.00, random 0.00 (0.00-0.00); of accepted ours 0.00, random 0.00 (0.00-0.00); share of combinations with accepted MAE <= ours 0.75.
- ours@B25: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.20 pp, random 2.20 (2.20-2.20) pp; wrong stops of all ours 0.00, random 0.00 (0.00-0.00); of accepted ours 0.00, random 0.00 (0.00-0.00); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.
- ours@B50: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.20 pp, random 2.20 (2.20-2.20) pp; wrong stops of all ours 0.00, random 0.00 (0.00-0.00); of accepted ours 0.00, random 0.00 (0.00-0.00); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.
- ours@B100: abstains 0 of 12 (per fold 0, 0, 0); 1 combinations. Accepted MAE ours 2.20 pp, random 2.20 (2.20-2.20) pp; wrong stops of all ours 0.00, random 0.00 (0.00-0.00); of accepted ours 0.00, random 0.00 (0.00-0.00); share of combinations with accepted MAE <= ours 1.00. Degenerate: ours abstains none or all regions in every fold, so ours is the only combination.

## Equal-cost random arm, outer seed 0

- equal_cost_random@B0, charged cost matched: 20 draws (seeds 0-19) MAE all 2.43 (2.43-2.43) pp; exact 2.43 (2.43-2.43) pp; equal-cost set size per fold 1, 1, 1; share with fold MAE <= ours per fold 1.00, 1.00, 1.00.
- equal_cost_random@B0, SE free cost matched: 20 draws (seeds 0-19) MAE all 1.93 (1.55-2.42) pp; exact 1.95 (1.40-2.51) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.88, 1.00, 1.00.
- equal_cost_random@B1, charged cost matched: 20 draws (seeds 0-19) MAE all 2.29 (2.26-2.38) pp; exact 2.32 (2.26-2.38) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B1, SE free cost matched: 20 draws (seeds 0-19) MAE all 1.93 (1.55-2.42) pp; exact 1.95 (1.40-2.51) pp; equal-cost set size per fold 16, 16, 16; share with fold MAE <= ours per fold 0.94, 1.00, 0.50.
- equal_cost_random@B25, charged cost matched: 20 draws (seeds 0-19) MAE all 2.24 (2.20-2.37) pp; exact 2.28 (2.20-2.37) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B25, SE free cost matched: 20 draws (seeds 0-19) MAE all 1.88 (1.42-2.30) pp; exact 1.88 (1.33-2.50) pp; equal-cost set size per fold 16, 16, 32; share with fold MAE <= ours per fold 0.94, 1.00, 0.56.
- equal_cost_random@B50, charged cost matched: 20 draws (seeds 0-19) MAE all 2.24 (2.20-2.37) pp; exact 2.28 (2.20-2.37) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B50, SE free cost matched: 20 draws (seeds 0-19) MAE all 1.88 (1.42-2.30) pp; exact 1.88 (1.33-2.50) pp; equal-cost set size per fold 16, 16, 32; share with fold MAE <= ours per fold 0.94, 1.00, 0.56.
- equal_cost_random@B100, charged cost matched: 20 draws (seeds 0-19) MAE all 2.24 (2.20-2.37) pp; exact 2.28 (2.20-2.37) pp; equal-cost set size per fold 1, 1, 2; share with fold MAE <= ours per fold 1.00, 1.00, 0.50.
- equal_cost_random@B100, SE free cost matched: 20 draws (seeds 0-19) MAE all 1.88 (1.42-2.30) pp; exact 1.88 (1.33-2.50) pp; equal-cost set size per fold 16, 16, 32; share with fold MAE <= ours per fold 0.94, 1.00, 0.56.

## Spread over outer seeds [0, 1, 2]

The same frozen risk models (fitted on inner seed 0) for every outer seed; min-max over the outer seeds.

| Policy | MAE all (min-max) | MAE accepted (min-max) | Coverage (min-max) | Wrong stops of all (min-max) |
|---|---|---|---|---|
| always_low | 2.43-3.60 | 2.43-3.60 | 1.00-1.00 | 0.00-0.25 |
| always_bse_se_low | 1.48-4.33 | 1.48-4.33 | 1.00-1.00 | 0.00-0.25 |
| always_high | 1.47-1.58 | 1.47-1.58 | 1.00-1.00 | 0.00-0.00 |
| always_all | 1.14-3.22 | 1.14-3.22 | 1.00-1.00 | 0.00-0.25 |
| always_se_low | 3.25-6.49 | 3.25-6.49 | 1.00-1.00 | 0.17-0.42 |
| training_mean | 14.26-14.26 | 14.26-14.26 | 1.00-1.00 | 1.00-1.00 |
| ours@B0 | 2.43-3.60 | 2.39-2.67 | 0.67-0.75 | 0.00-0.00 |
| ours@B1 | 2.26-4.75 | 2.43-4.09 | 0.92-0.92 | 0.00-0.17 |
| ours@B25 | 2.20-4.42 | 2.20-4.42 | 1.00-1.00 | 0.00-0.25 |
| ours@B50 | 2.20-4.42 | 2.20-4.42 | 1.00-1.00 | 0.00-0.25 |
| ours@B100 | 2.20-4.42 | 2.20-4.42 | 1.00-1.00 | 0.00-0.25 |

## Order sensitivity, outer seed 0

- ours@B0, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 0.75 (0.75-0.75); MAE all 2.43 (2.43-2.43) pp; MAE accepted 2.53 (2.53-2.53) pp; wrong stops of all 0.00 (0.00-0.00), of accepted 0.00 (0.00-0.00); cost charged 1.00 (1.00-1.00), SE free 1.00 (1.00-1.00) low-view units.
- ours@B1, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 0.92 (0.92-0.92); MAE all 2.26 (2.26-2.26) pp; MAE accepted 2.43 (2.43-2.43) pp; wrong stops of all 0.00 (0.00-0.00), of accepted 0.00 (0.00-0.00); cost charged 1.25 (1.25-1.25), SE free 1.00 (1.00-1.00) low-view units.
- ours@B25, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.20 (2.20-2.20) pp; MAE accepted 2.20 (2.20-2.20) pp; wrong stops of all 0.00 (0.00-0.00), of accepted 0.00 (0.00-0.00); cost charged 4.03 (4.03-4.03), SE free 3.78 (3.78-3.78) low-view units.
- ours@B50, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.20 (2.20-2.20) pp; MAE accepted 2.20 (2.20-2.20) pp; wrong stops of all 0.00 (0.00-0.00), of accepted 0.00 (0.00-0.00); cost charged 4.03 (4.03-4.03), SE free 3.78 (3.78-3.78) low-view units.
- ours@B100, over all processing orders of each fold (24 x 24 x 24 = 13824 combinations), exact mean (min-max): coverage 1.00 (1.00-1.00); MAE all 2.20 (2.20-2.20) pp; MAE accepted 2.20 (2.20-2.20) pp; wrong stops of all 0.00 (0.00-0.00), of accepted 0.00 (0.00-0.00); cost charged 4.03 (4.03-4.03), SE free 3.78 (3.78-3.78) low-view units.

## The rule per fold

outer_AsCast (held-out AsCast):
- stage 1, bse_low: predicted error = max(0, 2.406 + 1.634 x (thr_sens - 0.01083) / 0.008583 - 1.096 x (tta_spread - 0.007874) / 0.01423) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 1.443 - 1.031 x (sdc - 0.9309) / 0.05649) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 1.406 - 1.229 x (sdc - 0.9412) / 0.04785) pp; accept if at most 5 pp, otherwise abstain

outer_Q980_0h_WC (held-out Q980_0h_WC):
- stage 1, bse_low: predicted error = max(0, 8.332 - 7.983 x (sdc - 0.7914) / 0.2843) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 8.444 - 8.203 x (sdc - 0.6941) / 0.2932) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 7.238 - 7.547 x (sdc - 0.7328) / 0.2943 + 0.8676 x (tta_spread - 0.01037) / 0.00379) pp; accept if at most 5 pp, otherwise abstain

outer_Q980_9h_AC (held-out Q980_9h_AC):
- stage 1, bse_low: predicted error = max(0, 4.724 - 1.001 x (boundary_len - 0.009548) / 0.004824 - 3.454 x (sdc - 0.9213) / 0.07781) pp; accept if at most 5 pp, otherwise request se_low if the budget level allows it, else abstain
- stage 2, bse_low+se_low: predicted error = max(0, 6.956 - 2.438 x (uncertain_share - 0.1888) / 0.1091 - 4.705 x (sdc - 0.7521) / 0.1642) pp; accept if at most 5 pp, otherwise request bse_high if the budget level allows it, else abstain
- stage 3, bse_low+se_low+bse_high: predicted error = max(0, 4.014 + 3.089 x (uncertain_share - 0.1483) / 0.0862 - 2.808 x (disagree_frac - 0.1772) / 0.1077) pp; accept if at most 5 pp, otherwise abstain

Budget levels are caps per fold (the held-out regions of one specimen): B0 no extra view; B1 low-dwell extra views for every region, no high-dwell view; B25, B50, B100 low-dwell extras for every region and a high-dwell view (name ending in _high) for at most 25, 50, 100 % of the fold's regions, rounded down (1, 2, 4 of 4). Regions are processed in the starter Dataset's region order; a region that reaches the high-dwell stage gets the view while the fold's cap is not used up, otherwise it abstains.
Access: each region is a starter Replay built from its index entry, as the starter benchmark builds it. A policy obtains a view only through Replay.request; the view's cached probability map and meta.json entry are handed to it only after that (cache through Replay). Charged cost is Replay.cost. No policy receives a Dataset, a label or another region's data; training_mean reads its fold's training labels only. Every decision was made and decision_log.csv written before any held-out label was opened.
Block A: the starter's published controls (its threshold predictor, from its own summary.json files). Its policies acquire only bse_low and bse_high, so both cost conventions coincide; low-view units are not available from its summary. Block B: every policy on our segmenter (outer models). Claims about the stop rule come only from block B.
Risk models: the frozen per-fold, per-state models of E3 (results/e3/risk_models.json, sha256 18d2e0e23daa07e7e0d41246094bf2e060449056ef94f9546bd72ff3c74a91f8), fitted on inner seed 0; outer seeds other than 0 reuse them (spread over outer seeds, risk models fitted on inner seed 0).
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so inner errors are probably larger and limits fitted on them are cautious.
Costs, two conventions: charged = every view pays its own Replay charge; SE free = an SE view costs nothing when the BSE view of the same dwell was acquired (as if recorded in the same scan). Low-view units = cost / the region's bse_low cost; costs are means over the regions of a specimen, then over specimens; raw cost in parentheses, in dwell microseconds x registered crop pixels (the starter's Replay proxy; not time or dose).
Metrics: the starter's summarize() (regions within a specimen, then specimens). MAE all regions uses the estimate at the final acquired state of every region, abstained regions included (forced answer); MAE accepted uses accepted regions only. Wrong stop: accepted with error > 5 pp, as a share of all regions and of accepted regions. Estimates: the preregistered fusion (section 5) of the state's views, p > 0.5. always_se_low: the se_low map alone; the Replay acquires bse_low first, so its cost includes bse_low, and the view alone is given beside it. training_mean: the mean reference fraction of the fold's training regions, at the cost of bse_low.
Equal-cost random: each region of a fold gets one prefix of the arm, answer forced there; the equal-cost set holds the assignments whose total fold cost equals that of ours@ at the level under the named convention (np.isclose, rtol 1e-12, atol 1e-6, as the starter's budget_matched_random). Exact: mean (min-max) over each fold's equal-cost set, then the mean over folds. Draws: seeds 0-19, numpy default_rng, folds in fixed order, one uniform pick per fold.
Random abstention: ours@'s final states and estimates are kept and every way to abstain the same number of regions per fold as ours did is enumerated. Unneeded request: an upgrade requested although the previous state's error was already at most 5 pp (counted per request).
PREREGISTRATION.md sha256 4a8e31bf6d947a351876182a74218889d832d5458fd1c32f11c5578288d07e82; evaluated 2026-12-15T00:55:03-05:00 (2026-12-15T05:55:03+00:00 UTC).
