# Final results (test split)

Run `night_A2_test` (v23 + v24 tool-list fix for one case), `--predictor agent --generator --input png`, Claude Sonnet 5.5. Test split never used for tuning. CIs: Clopper-Pearson 95 %.

| group | n | top-1 | 95 % CI | top-3 | stated conf | Platt conf | core Tanimoto | chance top-1 (expected / shuffle runs) |
|---|---|---|---|---|---|---|---|---|
| H2Pc | 15 (15 answered) | 8/15 = 53% | 27%–79% | 67% | 0.83 | 0.233 | 0.671 | 48% / 48% |
| TOAT | 7 (7 answered) | 0/7 = 0% | 0%–41% | 0% | 0.984 | 0.358 | 0.316 | 21% / 19% |
| TOAT-Cl-2Br | 8 (8 answered) | 0/8 = 0% | 0%–37% | 0% | 0.674 | 0.015 | 0.108 | 24% / 21% |
| all exact | 30 (30 answered) | 8/30 = 27% | 12%–46% | 33% | 0.824 | 0.204 | 0.438 | 35% / 34% |
| expert (agreement with Zahl, carbon core) | 4 (4 answered) | 0/4 = 0% | 0%–60% | 0% | 0.636 | 0.01 | 0.242 | n/a |

**Chance baseline.** The shuffle predictor gives each case another test case's reference structure. With only 3 molecules in the exact test set it is strong: it already 'knows' the answer is one of 3 molecules, which our pipeline does not (it proposes from the image, any structure). Expected top-1 = mean over cases of (same-molecule cases − 1)/(n − 1); shuffle runs: 20 seeds (overall mean 34%, range 17%–53%).

## Baselines on the same 30 exact test cases (no Claude)

| method | H2Pc | TOAT | TOAT-Cl-2Br | all exact (95 % CI) |
|---|---|---|---|---|
| agent (Claude + generator + physics), open set | 8/15 | 0/7 | 0/8 | 8/30 (12%–46%) |
| size-only, open set (library of 186) | 0/15 | 0/7 | 0/8 | 0/30 (0%–12%) |
| physics-only (ppafm match), closed set of 3 | 11/15 | 7/7 | 5/8 | 23/30 (58%–90%) |
| shuffle = closed-set chance (mean of 20 seeds) | 48% | 19% | 21% | 34% |
| closed-set chance, expected | 48% | 21% | 24% | 35% |

Open set = the method may answer any structure; closed set = it chooses among the 3 test molecules (a prior the agent does not get). Size-only: image extent (brightest 30 % of the crop) vs 2-D extent of each library SMILES. Physics-only: ppafm at 3 tip heights, best match_score.

## Confidence signal (chosen on dev, reported on test)

| signal | AUROC dev | AUROC test |
|---|---|---|
| agent confidence (kept: tie on dev) | 1.0 | 0.585 |
| physics margin (best - second) | 1.0 | 0.58 |

**Tie on dev** (both separate the 12 dev points perfectly: dev is too small to choose); the default signal, agent confidence, is kept. Dev: 12 points (6 cases x 2 runs), test: 30. Physics margin is recovered from the stored softmax p (T = 0.02); undefined (single candidate) for 0 dev / 0 test cases, which are left out of its AUROC. AUROC 0.5 = no better than random at separating right from wrong.

## Calibration (fitted on dev only)

Platt scaling p' = σ(a·logit(p) + b), a = 0.997, b = -5.911, fitted on 12 dev points (6 distinct cases, each run twice: m3b_sizefix, night_A1_dev_v23). This is a very small, non-independent fit set; treat the calibrated numbers as indicative only.

| set | n | accuracy | mean conf before → after | ECE before → after | Brier before → after |
|---|---|---|---|---|---|
| dev (in-sample) | 12 | 33% | 0.84 → 0.33 | 0.511 → 0.024 | 0.408 → 0.001 |
| test, exact | 30 | 27% | 0.82 → 0.20 | 0.599 → 0.251 | 0.539 → 0.254 |
| test, all answered | 34 | 24% | 0.80 → 0.18 | 0.586 → 0.220 | 0.530 → 0.224 |

Plots: `fig_reliability_test.png`, `fig_reliability_dev.png`.

## Findings to report as they are

- TOAT and TOAT-Cl-2Br: 0/15 correct on test (0/4 on dev). TOAT is where the stated confidence is highest (mean 0.984).
- Overall top-1 on exact refs (27%) is not above the shuffle chance baseline (35%), which knows the 3-molecule answer set; H2Pc alone (53% vs 48%) is also within chance.
- Platt scaling (dev fit) removes most of the overconfidence on test but under-states H2Pc confidence; it hinges on the clipping of p = 1.0 (logit eps 1e-4), since dev correct cases all had p ≈ 1.
- In some H2Pc test cases the true structure was the generator's top pool entry but was not ranked first by the physics ranking (e.g. H2Pc-85, H2Pc-91). Reported as a finding; ranking was NOT changed using test cases.
- Physics-only on the closed set of 3 molecules gets 23/30 (58%–90%), the agent 8/30 (12%–46%): the physics comparison works when the true structure is among the candidates; the weak link is generating it (open set). The closed-set prior is not available for unknown samples (meteorites).
- On test both confidence signals barely separate right from wrong (AUROC ~0.58).
- Expert references measure agreement with Zahl's carbon cores, not ground truth.

## Figures

- `fig_H2Pc_correct.png`: H2Pc-79, NCC scores {'predicted': 0.512}, stated p 1.00, Platt p 0.96
- `fig_TOAT_wrong.png`: TOAT_exp-187, NCC scores {'predicted': 0.634, 'reference': 0.503}, stated p 1.00, Platt p 0.88
