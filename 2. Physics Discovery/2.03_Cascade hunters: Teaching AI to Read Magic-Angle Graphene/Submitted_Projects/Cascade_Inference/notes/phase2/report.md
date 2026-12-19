# Cascade Hunters · Phase 2 scientific audit and confirmation

**Lead decision record · 17 December 2026 · Local main**

## Executive summary

**Recommend the unchanged [A4 direct classifier](../../configs/a4/direct.json), seed 31, for a separately authorized submission.** On one independent synthetic cohort, A4 and A1 both earned **468/480 points (97.50%)**. Each improved on the official baseline by 12.50 percentage points and passed the joint statistical rule. Exact recovery broke the tie. A4 recovered all three parameters on **234 of 240** maps, compared with 220 for A1 and 175 for the baseline.

The weighted-score comparison between A1 and A4 remains unresolved. Each missed four different hard cases. The adjusted interval for their difference extends about 4.4 points in either direction. A4 also had the smallest mean angle error and fastest measured prediction time. A1 made fewer tunneling-ratio errors (one versus four) and had lower screening error. The declared priority of exact recovery decides this trade-off.

A2 showed useful error ranking but little gain in point accuracy. A3 provided evidence for the information in relative spectral energies, with inconsistent gains across distortions. The audit found no material correctness or integrity blocker. Several original mechanistic claims need qualification. The evidence concerns new simulated measurements of **known** theory templates. Generalization to new materials, solvers and experimental devices remains open.

[Audit](audit.md) · [Decision and freeze](../../evaluation/freezes/phase2.json) · [Run record](20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3.md) · [Flat comparison tables](../../results/curated/phase2/comparison.json) · [Figures and captions](../../figures/curated/phase2/README.md)

| Milestone | Immutable reference |
| --- | --- |
| Integration of all four histories | `7a1f3714bcc756b913f4a868c2b815df3067a54c` |
| Analysis fixed before development | `6ab0259942fe6c581c8955e9ff0977a5f9842a3c` |
| Completion of pre-confirmation audit | `b96c5b1a7e6d5729f3f46457f5e45bdba86e7a22` |
| Formal freeze and execution revision | `5c2cd1cced3e16f2385714a33890a387f4a08189` |
| Sole holdout run | `20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3` |
| Confirmation evidence commit | `036f7172928e4069538e3b6c014b385f9b433b60` |
| Figures and comparison tables | `6e4515477af2428e14b197908e9621d61f0c93c2` |

## 1. Confirmation results

Every method saw the same randomized transport of 240 maps. All 1,200 predictions were valid. There were no exclusions, early reads, retries or model changes. The [canonical runner](../../evaluation/run.py) sealed every CSV before scoring. The [locked analysis](analyze.py) then independently reproduced the input digest from the retained key and reconciled every metric with the runner. The key remains local in the ignored run directory with permissions 0700 on the directory and 0600 on the key file.

A near hit requires θ within 0.02°, ε within one unit and the correct tunneling ratio r = w₀/w₁. The pinned scorer uses 0.021°, 1.0001 and strict absolute difference below 10⁻⁶ for equality. All five frozen methods returned grid values. Nominal and scorer near decisions agreed on every map. Exact means equality on all three coordinates under that strict tolerance.

With 80 cases at each difficulty, the score **W = (easy hits + 2 × medium hits + 3 × hard hits) / 480**. Here and below “pp” denotes percentage points. The intervals beside individual scores are pointwise bootstrap intervals. Paired contrasts determine the decision.

| Pipeline | Points / 480 | Weighted near | 95% interval (%) | Near / 240 | Exact / 240 | Exact rate | Δ vs official (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline/official` | 408 | 85.00% | [79.58, 90.00] | 213 | 175 | 72.92% | — |
| `a1/extension` | 468 | 97.50% | [95.00, 99.38] | 236 | 220 | 91.67% | +12.50 |
| `a2/window2` | 410 | 85.42% | [80.21, 90.42] | 214 | 173 | 72.08% | +0.42 |
| `a3/core` | 431 | 89.79% | [85.21, 93.96] | 220 | 184 | 76.67% | +4.79 |
| `a4/direct` | 468 | 97.50% | [95.00, 99.38] | 236 | 234 | 97.50% | +12.50 |

![Weighted score with pointwise 95% intervals and pooled exact versus near recovery](../../figures/curated/phase2/01-recovery.png)

The matching 97.50% figures for A4's weighted near score and pooled exact rate are coincidental. Its 236 unweighted near hits give 98.33%. Four misses all at hard difficulty cost 12 weighted points. A1 had the same weighted and unweighted near counts, with 16 near-but-inexact recoveries against A4's two.

### Difficulty and distortion

Entries are **near / exact counts**. Each difficulty column has 80 observations. Each profile has 60 across levels. These are two partitions of the same maps. The [full evidence](../../results/curated/phase2/holdout.json) includes all 12 intersections of 20 maps per method, losses against baseline, errors, coverage and widths.

| Method | Easy | Medium | Hard | Miscalibrated | Mixed | Noisy tip | Warm broad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official | 80 / 72 | 71 / 59 | 62 / 44 | 47 / 28 | 47 / 32 | 59 / 57 | 60 / 58 |
| A1 | 80 / 80 | 80 / 77 | 76 / 63 | 57 / 47 | 59 / 53 | 60 / 60 | 60 / 60 |
| A2 | 80 / 72 | 72 / 57 | 62 / 44 | 47 / 27 | 48 / 31 | 59 / 57 | 60 / 58 |
| A3 | 77 / 68 | 75 / 64 | 68 / 52 | 57 / 53 | 53 / 42 | 55 / 47 | 55 / 42 |
| A4 | 80 / 80 | 80 / 80 | 76 / 74 | 59 / 59 | 57 / 55 | 60 / 60 | 60 / 60 |

![Percentage recovery by difficulty and distortion](../../figures/curated/phase2/03-strata.png)

The baseline missed 27 near hits, of which 26 were miscalibrated or mixed. For both leaders, all eight misses across the two methods also fell in these families. Each gained nine medium and a net 14 hard hits versus official. This gives 18 + 42 = 60 additional points. Both recovered every noisy-tip and warm-broad case exactly.

The hard stratum shows why the two leaders can earn identical scores and recover different physics. On miscalibrated maps A4 recovered 19 of 20 exactly and A1 recovered nine. On mixed maps A1 had 19 near hits to A4's 17, yet A4 had one more exact hit. Each hard profile contains only 20 maps. One case changes a cell by five points.

![Hard-case near and exact counts by profile](../../figures/curated/phase2/04-hard.png)

### Parameter errors and computational cost

Numbers are pooled over the same 240 cases. θ is the twist angle, ε is dielectric screening and r is categorical. Only A2 exported uncertainties. A dash means unavailable. Runner time includes isolated startup, model construction or loading, prediction, CSV writing and hashing. The per-map figure amortizes setup. It does not estimate steady-state latency.

| Method | θ MAE (°) | ε MAE | Ratio correct | Joint 2σ | Seconds | ms/map | Time / official |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official | 0.00842 | 0.07500 | 228 (95.00%) | — | 5.759 | 24.00 | 1.00× |
| A1 | 0.00225 | 0.00417 | 239 (99.58%) | — | 51.993 | 216.64 | 9.03× |
| A2 | 0.00858 | 0.07500 | 228 (95.00%) | 225 (93.75%) | 6.063 | 25.26 | 1.05× |
| A3 | 0.00708 | 0.05833 | 236 (98.33%) | — | 13.596 | 56.65 | 2.36× |
| A4 | 0.00108 | 0.02083 | 236 (98.33%) | — | 1.708 | 7.11 | 0.30× |

![Mean absolute errors, incorrect ratios and CPU prediction time](../../figures/curated/phase2/05-errors-time.png)

A4's four ratio mistakes account for **all** its near misses because any wrong ratio fails the criterion. Other coordinates can also be wrong on those maps. Three of the four occurred in hard mixed cases. A1 missed only one ratio, so at least three near failures came from continuous-parameter errors with the correct ratio. Its total absolute ε error was one unit versus five for A4. A3 reduced both MAEs and the ratio error count from baseline. A2 slightly worsened θ MAE and left ε MAE and ratio accuracy unchanged.

The entire canonical command took **87.91 s wall**, 88.35 CPU seconds and 311,072 KiB peak process RSS. The five recorded prediction steps sum to 79.12 s. A1 took 30.45 times as long as A4 in this single comparison. Timing includes system noise, order and cache effects. A4 paid for fitting in Phase 1. The 4,128-map learning-curve entry records 140.21 s generation and 17.58 s fitting, and the matched fit reports 15.77 s for direct. The other methods rely chiefly on online theory matching, with a training-fitted scalar for A2 and training-fitted feature scales and offsets for A3. No training was charged to the confirmation run. See the [training summary](../../results/curated/a4/summary.md) and [run costs](../../results/curated/phase2/confirmation_cost.json).

## 2. Decision rule and statistical evidence

The [pre-development plan](decision.json) and [formal freeze](../../evaluation/freezes/phase2.json) use four primary contrasts against the common official baseline. Minimum point gains are 3 pp for A1 and 2 pp each for A2, A3 and A4, following their assignments. The secondary contrast is A1 minus A4, with 2 pp as the minimum absolute difference. All five belong to one family.

A supported improvement requires the practical point gain, a Bonferroni 99% interval wholly above zero and a two-sided Holm p ≤ 0.05. The minimum gain applies to the **estimate**. For secondary evidence in either direction the interval must also exclude zero in that direction. If no finalist qualifies, keep official. Otherwise consider qualifiers less than 2 pp below the best as tied, then prefer higher pooled exact count, fewer ratio errors, lower θ MAE, lower ε MAE, faster prediction and finally lexical order. The lead chose the 2 pp band before development to match the smaller assignment threshold.

### Paired weighted comparisons

The [analysis code](analyze.py) used 20,000 NumPy default_rng replicates with seed 3102. Each replicate draws 80 maps with replacement within each difficulty, sharing indices across all methods. It recomputes weighted score differences, using linear percentile quantiles. The fixed-mixture sensitivity analysis restarts the seed and draws 20 maps within each difficulty × family cell. It respects the generator's exact balance. Interval units are pp.

| Contrast | Δ (pp) | 95% | 99% | Fixed mix 95% | Raw p | Holm p | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 − Official | +12.50 | [7.29, 18.13] | [5.83, 19.79] | [7.50, 17.71] | 0.000006899 | 0.00003450 | Yes |
| A2 − Official | +0.42 | [0.00, 1.25] | [0.00, 1.67] | [0.00, 1.25] | 1 | 1 | No |
| A3 − Official | +4.79 | [−2.08, 11.88] | [−4.17, 13.96] | [−1.46, 11.25] | 0.1998 | 0.5995 | No |
| A4 − Official | +12.50 | [6.88, 18.33] | [5.21, 20.00] | [7.29, 17.71] | 0.00002196 | 0.00008786 | Yes |
| A1 − A4 | 0.00 | [−3.13, 3.75] | [−4.38, 4.38] | [−3.13, 3.13] | 1 | 1 | Secondary |

![Five paired contrasts with pointwise and Bonferroni intervals](../../figures/curated/phase2/02-paired.png)

The exact check conditions on the number of discordant near outcomes within each level. Under independent, exchangeable signs within levels, the number favoring the first method is binomial with probability ½. The weighted signed sum is Σ w(2 wins − discordances) for weights 1, 2 and 3. The two-sided tail includes all outcomes at least as extreme in absolute points. The implementation convolves binomial masses and applies Holm step-down to the five p values. An [independent integer count](figures.py) reproduced every raw p value. Sign exchangeability is stronger than equality of the weighted mean alone.

One easy, medium or hard near hit changes W by 0.2083, 0.4167 or 0.6250 pp. Clearing 2 pp requires at least 10 net points, and 3 pp requires 15. A2 gained only one medium hit. Its interval starts at zero because resampling cannot produce unobserved losses. The exact test gives p = 1. A3 cleared its point threshold, with a wide interval spanning harm and benefit. A1 and A4 both qualified, each with a 99% lower endpoint above its practical target.

### Paired gains, regressions and tie-break

Gains mean cases where only the first method hit, losses where only the second hit. E / M / H counts refer to discordant near outcomes. The exact differences are pooled and their 95% intervals are descriptive, outside the five adjusted tests.

| Contrast | Near gains / losses | Both miss near | Discordant E / M / H | Exact gains / losses | Both miss exact | Δ exact (pp) | 95% (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 − Official | 25 / 2 | 2 | 0 / 9 / 18 | 47 / 2 | 18 | +18.75 | [13.75, 24.17] |
| A2 − Official | 1 / 0 | 26 | 0 / 1 / 0 | 0 / 2 | 65 | −0.83 | [−2.08, 0.00] |
| A3 − Official | 25 / 18 | 2 | 3 / 14 / 26 | 48 / 39 | 17 | +3.75 | [−3.75, 11.25] |
| A4 − Official | 26 / 3 | 1 | 0 / 9 / 20 | 59 / 0 | 6 | +24.58 | [19.58, 30.00] |
| A1 − A4 | 4 / 4 | 0 | 0 / 0 / 8 | 2 / 16 | 4 | −5.83 | [−9.17, −2.50] |

A1 and A4 agreed on 232 near hits and split eight discordant hard cases evenly. Neither missed a near hit on a map missed by the other. Their weighted difference was exactly zero. The 99% interval [−4.375, +4.375] pp contains differences exceeding the practical margin in either direction. **The evidence cannot establish equivalence or a weighted-score winner.** The fixed-mixture interval gives the same qualitative conclusion.

A4 alone in that pair recovered the exact triple on 16 maps. A1 alone did so on two, for a net A4 gain of 14 or 5.83 pp (descriptive 95% interval +2.50 to +9.17). Four maps defeated both on exact recovery, including three where no method was exact. A4 retained all 175 official exact hits. A3 rescued 48 official exact misses but lost 39 official hits. A2 retained 26 of the 27 near misses and sacrificed two exact hits. A3 recovered three of A4's four near misses but lost 19 near hits against A4.

The same cohort selected among the qualifying frozen methods. The exact-recovery contrast describes the operational choice and carries no independent multiplicity-adjusted claim. Intervals condition on the fitted pipelines, the pinned library and its sampling law. They omit model-training variability, upstream physics and uncertainty about unseen template populations. Bootstrap intervals are approximate, particularly for sparse discordances. A cell with no observed failures still has finite risk. No method had zero pooled near failures, so the frozen zero-failure bound was unnecessary for whole methods.

### What A2 uncertainty tells us

The only legitimate joint coverage calculation uses A2's θ and ε bounds, simultaneously within ±2 reported sigmas. The official statistic excludes r. Full widths averaged 0.07091° and 1.7042 ε units. It covered 225/240 maps (93.75%), with 80/80, 72/80 and 73/80 by increasing difficulty. Coverage was 52/60 for miscalibrated and 53/60 for mixed, versus 60/60 for each other profile. All 15 coverage failures were in the two calibration-affected profiles.

| A2 θ spread, ordered thirds | σθ range in degrees | Near misses / 80 | Exact misses / 80 | Joint covered / 80 |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.00009–0.01173 | 2 | 4 | 76 |
| Middle | 0.01191–0.02244 | 9 | 26 | 74 |
| High | 0.02272–0.05705 | 15 | 37 | 75 |

The empirical near-miss rate rose from 2.5% to 18.75% across thirds. This is useful descriptive ordering, potentially confounded by difficulty. A2 computes action-centered RMS distances under weights on the full 86-entry grid. The widths include bias of the action relative to the weighted mean. These discrete, model-dependent bounds have no automatic Gaussian or conditional coverage guarantee. A2's risk estimates have not been validated for A4.

## 3. Scientific integrity and physical interpretation

I compared the code with the four assignments, original ledgers, fitted products and scorer before confirmation. The [independent audit](audit.md) gives the review findings and the [provenance checker](provenance.py) records the independent selection calculations. No frozen predictor, prior result, source assignment, scorer or guard was modified. The mechanistic evidence below comes from reviewed Phase 1 controls. The lead replays verify the tuning measurements. The lead did not repeat the off-runner model fits or perturbation studies.

### Baseline and the unusually high scores

The starter matches normalized conductance by Pearson correlation to 86 nominal templates on a 0.05-filling lookup. It assumes the instrument's fixed bias grid. The [simulator](../../src/synthetic.py) starts from those same IPT calculations, mirrors the filling axis, draws a target with replacement, and applies known families of distortion, broadening, setpoint effects and noise. Split, target and measurement streams are separate. Profiles and difficulties balance in shuffled blocks of 12. There are only 86 discrete answers, with an irregular density of nearby acceptable answers. The 240 fresh maps represented 81 distinct triples already in the theory library.

A strong score is plausible when the inverse procedure models the same forward distortions, or learns many views of each template. The baseline already achieved 80/80 easy near hits but recovered 72 exactly. A score of 100% on a small tuning set is compatible with mistakes on fresh simulations. Both leaders dropped from 100% on tuning to 97.50% here. A3 fell from 98.33% to 89.79%. This comparison illustrates sampling and selection risk. No estimate pools splits.

The methods operate on individual physical maps. Inspection found no reliance on hidden identifiers, order, paths, measured labels, filenames, inferred random state, fingerprints, missingness codes, precomputed answers or cross-case fitting. Physical use of axes is necessary for matching. The finite library, particular nearest-filling discretization, training grid, support, interpolation and exact mirror symmetry can leave recognizable structure even after cropping. Source and replay checks cannot rule out all incidental simulator cues.

### A1 · Calibration-aware matching

The [matcher](../../approaches/a1/method.py) profiles a monotone gate law **Vg = b + aν + cν²** separately for each template. The shift b moves all features, the slope a stretches their spacing and curvature c changes spacing with filling. It uses a numerically stable inverse, common support constraints, the nearest native filling, normalized smoothed columns and a Pearson objective on available pixels within ±30 V and ±60 mV. A nine-point lattice per coordinate and two refinements approximate the optimum. No energy shift or tip-slope parameter was active in this finalist. Positive slope across ±3.7 filling and endpoint checks restrict the fit. The full allowed distortion box guarantees only about ±29.33 V on the shortest templates, leaving possible truncation at the edge.

The [diagnostic controls](../../results/curated/a1/diagnostic.json) on 48 labeled training draws make **scale** the best supported correction. The original baseline scored 87.50%, the cropped baseline 84.38%, and A1's fixed nominal renderer 83.33%. Offset alone fell to 75.00%. Scale alone reached 93.75%, affine 96.88% and affine plus curvature 96.88%. The latter two preserved 24/24 near hits in the nominal profiles and increased hits from 18 to 23 of 24 affected maps versus the nominal renderer. The diagnostic gain over official had a wide paired 95% interval of approximately −3.13 to +21.88 pp.

On two affine distortions of each of 12 noise-free sources, [affine fitting](../../results/curated/a1/controls.json) raised exact recovery from 8/24 to 24/24. A five-distortion control gave 8/12 exact with affine and 12/12 with a separate joint model. The latter model was ineligible for confirmation after the design choice. Curvature added one hard near hit over affine on tuning. There was no isolated noisy curvature control or frozen affine comparator in Phase 2. The holdout supports the full pipeline and the predicted concentration of gains. It does not identify curvature's causal contribution, guarantee globally optimal fits or validate nuisance parameter estimates. Improving template correlation can also help a wrong template.

### A2 · Weighting multiple templates

[A2](../../approaches/a2/inference.py) preserves the official similarity scores. A bounded training log-loss fit produced inverse temperature 55.76889665221929. Stable softmax weights on the two leaders drive an action maximizing nominal near-hit mass over the grid. A top-ranked template often covers both. Otherwise a bridge can cover two separated hypotheses. Because the irregular grid offers different numbers of neighbors, an inward move can trade exact truth for a greater chance of a near hit. The original argument that K = 2 forbids coverage-preserving inward moves has a [counterexample](audit.md). It is a reasoning error in the narrative. The implemented utility and observed outcomes remain reproducible.

The primary Phase 1 hypothesis concerned window5, which gained one hard near hit on tuning yet fell to 37 exact from the baseline's 45. Window86 made only 22 exact. The selected window2 lost five exact hits versus official on 240 reserved training diagnostics (172 versus 177), with an estimated weighted gain of 0.62 pp. This small effect resembles the one medium rescue here. The [original confidence analysis](../a2/report.md) found a near-event Brier score of 0.0770 versus 0.1035 for its primary constant reference. That statistic uses full-grid near-window mass. It is distinct from testing the width of the reported intervals. Similarity weighting cannot recover information that calibration errors remove from the rankings.

### A3 · Physics-based feature matching

The [extractor](../../approaches/a3/extract.py) follows a conductance ridge as filling changes. It measures energy jumps at the first two resets (J1, J2), energies relative to an early plateau at 55%, 70% and 85% of a cycle, normalized gate geometry, pinning and central spectral weight. The [matcher](../../approaches/a3/matcher.py) uses positive-scale robust training standardization, family-balanced Huber loss and a common feature set across references. A whole-support statistic substitutes when an entire family is unavailable. Relative energies suppress a common bias offset when the same branches are detected. A tip-dependent slope, split votes, finite gate spacing and different query and reference limits can still move or hide a reset.

In the [516-map diagnostic](../a3/report.md), each single feature was compared against immediate neighbors with the other parameters held fixed. Ties and unavailable features counted half. J1 distinguished ε neighbors 98% of the time. J2 was strongest for θ at 82%. The 85%-cycle relative energy distinguished r neighbors 95% of the time. These are local discrimination results. On full retrieval, energy alone scored 89.7%, geometry alone 35.7%, core 88.3% and official 85.6%. Small landmark movements can fall below the available filling resolution. The results support energy differences more strongly than geometry.

On the fresh hard miscalibrated cases, core improved near hits from 10 to 19 of 20. On hard warm-broad cases the count fell from 20 to 16. Three easy hits also regressed. The earlier weakness on broadened maps is consistent with ridge and reset ambiguity. A [qualitative post-lock QMC check](../../results/curated/a3/qmc_check.json) placed 15 of 19 features outside the IPT range on a different theory spectrum. The parameter setting is unknown and total versus projected spectral weight differs. This warns of domain mismatch without isolating solver bias.

### A4 · Simulation-trained classifier

The [feature map](../../approaches/a4/features.py) normalizes conductance by gate column, resamples in the interior (±27 V, ±60 mV), smooths, applies an offset log and pools multiple scales. This reduces sensitivity to gain and modest shifts. Floors and log offsets prevent exact cancellation. The interior suppresses endpoint cues. Out-of-support interpolation could clamp on a different instrument. The [model](../../approaches/a4/models.py) uses a training-only 112-dimensional projection of 1,476 inputs, a 64-dimensional nonlinear residual representation and an 86-way class decision. The [worker](../../approaches/a4/method.py) returns the maximizing triple, without sigmas. Independent temperature calibration cannot change that ranking.

Every grid point appeared in training. The [learning curve](../../results/curated/a4/learning_curve.json) rose from 67.50% at 120 parents to 99.38% at 4,128 on a reused check split, with 95.21% for linear ridge at the endpoint. All six full fits reached the planned 220-iteration L-BFGS limit with finite objectives and a false optimizer success flag. The frozen products are fixed-budget iterates. Reproducibility of prediction does not establish convergence. No additional optimization was performed.

The [post-selection training diagnostics](../../results/curated/a4/diagnostics.json) show robustness to some changes within this family. Direct had 239/240 exact and 240/240 near under the original simulator. With extra combined shifts it scored 98.75%, and with extra blur 97.50%. Some added shifts overlap training magnitudes. Masking the outer gate region after smoothing reduced the score to 87.50%. Removing that information also changes the input distribution. The mask cannot identify the causal spectral features. A separate model trained without mixed profiles reached 92.50% on them versus 100% for full training. A joint auxiliary head recovered added calibration shifts well but showed no consistent gain in material recovery.

Permuted-label controls fell to 3.96% and 5.83% versus a 3.96% constant predictor. This argues against a trivial label-independent success mechanism while leaving template recognition and simulator-specific associations possible. The reported 59/59 near hits on omitted 1.06° cases used a separately refitted **regressor** and one fixed angle. That result cannot establish unseen-angle interpolation by the frozen 86-class model. The strongest defensible reading is robust recognition of known templates under varied simulated measurements.

## 4. Integration, exposure and reproducibility

The project [protocol](../../docs/protocol.md) and [authorized lead plan](plan.md) govern this study. The reviewed tips were clean and descended from `fa18a9f236b0fe132e334d579085e25d02b9063a`. Each archived assignment matched the corresponding regular root handoff. Path review and an exact tree comparison confirmed the five-parent merge added the 215 reviewed files within the four namespaces. Original worktrees, failed trials, negative findings, commits and ledgers remain intact. The [audit table](audit.md) records every full parent SHA and its tuning revision.

| Assignment and plan | Phase 1 exposures including baseline | Independent check of the recommendation |
| --- | --- | --- |
| [A1](../a1/GOAL.md) · [plan](../a1/PLAN.md) · [record](../a1/REPORT.md) | Training 0–11 pilot, 12–59 design, 60–107 screen, 12 controlled sources. 7/7 tuning looks. | Smaller penalty broke the regularization tie. Fewer coordinates favored curvature over joint fitting. Scale, affine, shrink and extension passed eligibility. Extension won at 120/120 weighted points. |
| [A2](../a2/GOAL.md) · [plan](../a2/plan.md) · [record](../a2/ledger.md) | Fit 0–479, diagnostics 480–719. 9/9 looks. | Five variants tied at 102 points. Window2 won with 46 exact, ahead of window3 at 45, window5 and profile5 at 37 and window86 at 22. The original window5 hypothesis remains separate. |
| [A3](../a3/GOAL.md) · [plan](../a3/prereg.md) · [record](../a3/ledger.md) | Fit 0–1031, diagnostics 1032–1547. 8/8 looks. One qualitative theory check after lock. | Core scored 118 points, ahead of the only eligible alternative at 114. Alternative had scored better on training diagnostics (91.7% vs 88.3%). The tuning rule prevailed. |
| [A4](../a4/GOAL.md) · [plan and ledger](../a4/ledger.md) · [report](../a4/report.md) | Nested training through 4128 parents, checks 12000–12239, calibration 24000–24239, post-lock diagnostics 36000–36239. 7/7 looks. | The learning curve never met the two-consecutive-small-gains stopping rule before the cap. All four eligible variants achieved 120 points and 20 hard hits. Direct won by earlier order. Representation and seed 73 were diagnostic. |

Ranges above are inclusive where endpoints are shown. A4 trained on indices 0–4127. Shared training indices intentionally reproduce the same maps across approaches. The four original baseline runs used identical tuning observations. The 31 tuning looks and the lead's 28 unique replays all refer to **one fixed 60-map set**. Their shared use made them adaptive. The [complete tuning appendix](#locked-tuning-reproduction) and [machine ledger](../../results/curated/phase2/tuning.json) retain all outcomes. Tuning truths were never reconstructed. No paired tuning interval is inferred from marginal counts.

### Reproduction checks and exceptions

- **Pins and inputs.** Offline lock, sync and package checks passed with uv 0.9.3, CPython 3.12.3, NumPy 2.5.5 and SciPy 1.18.1. The installed starter matched its recorded source. The lead ran the full pinned byte-integrity check, with restricted assets treated as opaque bytes. No blind spectra or real panels were opened for inference or analysis. The standalone `tests/smoke.py` loads real data and was deliberately omitted. Package and file hashes rely on the existing trusted installation.
- **Recorded failures.** A lead assertion comparing the full CPython build string failed. The system build date had changed from 31 August to 15 December 2026, with the same release and GCC 13.3.0. The historical binary itself remains unverified. The [log](plan.md) records the distinction. Project pins, prediction digests and scoring gates were preserved. Earlier Phase 1 issues include A2's import-path failure before fitting and A3's bracket-priority repair after inspecting in-sample results but before diagnostics or tuning.
- **Products.** The A2 temperature and A3 offsets and scales matched the recorded training summaries. All six A4 training products were verified against frozen hashes, inspected as finite pickle-free numeric arrays and copied unchanged to ignored local storage. Direct matches both the learning-curve and matched-fit records. Its 1,637,694-byte `artifacts/a4/direct_s31.npz` has SHA-256 `b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f`. No retraining. The audit verifies the available bytes and documented chain of custody. It cannot guarantee bit-identical refitting on other hardware.
- **Tests and order.** Five shared and 41 method tests passed (A1 11, A2 10, A3 15, A4 5), plus four statistical fixtures. Tests include isolation and repeated or reordered calls. At `d2695b3f50ca5c9acb1ac373ed88ee9e7896d8dc`, all 28 unique randomized-order replays produced byte-identical sorted prediction digests and identical complete metric dictionaries to their archived counterparts. This supports determinism and order independence on the tested inputs. The isolated worker, shared Unix identity and available files still require trusted code and local custody.
- **Execution.** One job at a time, CPU affinity 0 and 12, single-thread numerical libraries, 6 GiB cap. The [pre-freeze ledger](audit.md), [replay and development costs](../../results/curated/phase2/costs.json), [cohort log](20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3.md) and [rendering log](2f84a0cffd374488b84cbdd4619a6a86.md) document about 519 s of timed work, including the two failed checks and three figure renders. This excludes interactive review and Git operations. Peak recorded process RSS was 609,336 KiB. No timeout or resource stop was triggered. A complete, valid record was mandatory. Any compromised input, missing prediction, invalid run or change to the scientific code would have stopped the decision without retry.

### Official development diagnostics

The two prior official baseline runs had identical inputs, prediction hashes and metrics. Both were rescored. Each locked finalist ran once on the same 60 official cases at the pre-development decision commit. Development carried **zero decision weight**. Earlier aggregate error patterns informed the original questions, so this is an external diagnostic with prior exposure.

Each difficulty has 20 maps. Entries for the levels are near / exact counts. Ratio and joint coverage give counts out of 60. The two baseline times are the historical observations.

| Method | Weighted near | Δ (pp) | Near / exact | Easy | Medium | Hard | θ MAE (°) | ε MAE | Ratio correct | Joint 2σ | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official | 83.33% | — | 51 / 43 | 19 / 18 | 15 / 11 | 17 / 14 | 0.01000 | 0.0500 | 56 | — | 6.43 / 6.40 |
| A1 | 97.50% | +14.17 | 59 / 52 | 20 / 20 | 20 / 17 | 19 / 15 | 0.00400 | 0.0000 | 59 | — | 10.42 |
| A2 | 85.83% | +2.50 | 52 / 43 | 19 / 18 | 15 / 11 | 18 / 14 | 0.00967 | 0.0500 | 56 | 53 | 4.91 |
| A3 | 86.67% | +3.33 | 54 / 46 | 20 / 19 | 18 / 16 | 16 / 11 | 0.00733 | 0.0000 | 60 | — | 12.34 |
| A4 | 97.50% | +14.17 | 59 / 59 | 20 / 20 | 20 / 20 | 19 / 19 | 0.00033 | 0.0000 | 59 | — | 1.32 |

The first lead export assumed equal profile frequencies within difficulty and stopped before development aggregation. The official set contains 17 miscalibrated, 13 mixed, 18 noisy-tip and 12 warm-broad maps, with 3–7 cases per intersection. I corrected the **reporting denominator** using the observed counts and re-exported the sealed records. No second prediction, new analysis choice for the holdout, candidate substitution or model edit followed. The [development file](../../results/curated/phase2/development.json) gives both prior baseline IDs, the four diagnostic IDs, 46 distinct targets and all metrics.

## 5. Recommendation, stopping point and research agenda

Use only the frozen [A4 entry point](../../approaches/a4/method.py), configuration and verified seed-31 artifact for any subsequently authorized blind pass. Keep the existing three-coordinate output. The recommendation follows the primary score, two evidence requirements and first tie-break. A1's lower ε and ratio errors matter for scientific users with different losses. The present decision does not assign universal superiority to A4.

**Stop here.** The holdout is spent. The local key and complete runner files should remain private. Before any authorized blind work, verify the freeze, model digest and unchanged code again. A later authorization would cover a single frozen local pass and complete row validation. Separate approvals remain necessary for submission or publication. No blind prediction, real-data analysis, remote Git operation or submission was performed.

### Future investigations only

1. **Disagreement and hybrids.** The disjoint near failures motivate testing whether training-only calibration of A4 confidence and A1 correlation margins can identify *which* prediction to trust. A possible alternative would compare A4's proposed class with an A1 forward fit and an independent A3 energy-residual check. Choosing with knowledge of the correct answer is infeasible. There is no demonstrated hybrid gain. Any such work needs a new assignment, preregistered training and tuning, a new freeze and a fresh paired cohort with both standalone comparators.
2. **Identification under solver shift.** Compare matched IPT and CT-QMC parameters, observable projections and instrumental grids. Ask whether reset jumps and plateau-relative energy differences still separate ε from r when self-energy, temperature or asymmetry changes. Check the residuals of single-map forward fits before assigning physical meaning to an apparently precise discrete answer.
3. **Unseen materials and uncertainty.** Withhold complete parameter families, angle bands and distortion combinations in an independently designed study. Include off-grid intermediate calculations and unmatched forward models. Test conditional coverage, sharpness and abstention under domain shift. Account for clustering by material and, for future real studies, by device.
4. **Experimental falsification.** Under a separate authorization, blind the metadata and published angles, freeze estimates before comparison, and test whether different tips, resolutions and gate ranges on one device give consistent inferred parameters. Use independent physical constraints to distinguish calibration degeneracy from genuine material variation.

### Reproducibility and credit

[Dataset and solver attribution, licenses and figure regeneration](../../figures/curated/phase2/README.md) follow the pinned project sources. The historical QMC check used theory provided by L. Crippa, credited by the dataset card. See G. Rai, L. Crippa et al., *Phys. Rev. X* **14**, 031045 (2024). No QMC observations were included in the confirmation scores.

Use the [aggregate index](../../results/curated/phase2/README.md) for the exact data, lock, trial and configuration references. The figures and flat tables regenerate from aggregates without access to the key. Reconstructing the original paired analysis is a private audit of the existing completed run. A fresh runner invocation would draw a new cohort and is outside this authorization.

## Locked tuning reproduction

The links below open lead replay notes. All level cells give near / exact counts out of 20, and the reported MAEs and coverage pool the 60 cases. Prediction time includes setup. The [tuning archive](../../results/curated/phase2/tuning.json) retains all original IDs and timings, including the four original baseline measurements. The repeated baseline has one lead replay. Every row matched. No row was used for further optimization.

| Locked spec | Seed | Weighted near | Easy | Medium | Hard | θ MAE (°) | ε MAE | Joint 2σ | Replay s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`baseline/official`](20261217T155128Z-36a4a6a3d47049869e73ad0ee8776346.md) | 0 | 82.50% | 20 / 17 | 20 / 16 | 13 / 12 | 0.00800 | 0.0167 | — | 4.93 |
| [`a1/nominal`](20261217T155136Z-66423704d9fd4a299c2e97746c87906b.md) | 31 | 85.00% | 19 / 16 | 19 / 15 | 15 / 13 | 0.00733 | 0.0667 | — | 3.19 |
| [`a1/affine`](20261217T155143Z-a60b6be3acb24624a78b21dafdc9f5e4.md) | 31 | 97.50% | 20 / 20 | 20 / 19 | 19 / 17 | 0.00167 | 0.0000 | — | 4.25 |
| [`a1/shrink`](20261217T155150Z-0af1e614f7b14a91ad10b27176338f29.md) | 31 | 97.50% | 20 / 20 | 20 / 19 | 19 / 17 | 0.00167 | 0.0000 | — | 4.22 |
| [`a1/offset`](20261217T155158Z-bb0f5f590d784a7b9f00d4e3f95cd9dd.md) | 31 | 82.50% | 20 / 19 | 20 / 16 | 13 / 11 | 0.00833 | 0.0167 | — | 3.57 |
| [`a1/scale`](20261217T155205Z-66038227fe4b4aae8c6083372ad58176.md) | 31 | 95.83% | 20 / 19 | 19 / 18 | 19 / 16 | 0.00367 | 0.0333 | — | 3.51 |
| [`a1/extension`](20261217T155212Z-a242af12027d4d009a7673f785c27bb2.md) | 31 | 100.00% | 20 / 19 | 20 / 19 | 20 / 19 | 0.00100 | 0.0000 | — | 10.53 |
| [`a2/window5`](20261217T155225Z-539bbc4099db4a42a27385d0f9e7eda3.md) | 31 | 85.00% | 20 / 16 | 20 / 11 | 14 / 10 | 0.00933 | 0.1000 | 57/60 | 4.97 |
| [`a2/uniform5`](20261217T155234Z-91104407e6824d46aea1b5b37a1d6e3c.md) | 31 | 68.33% | 18 / 4 | 14 / 1 | 12 / 1 | 0.01623 | 0.3783 | — | 4.90 |
| [`a2/proportional5`](20261217T155242Z-db314c12cd544150aa5da29117ba0671.md) | 31 | 68.33% | 18 / 0 | 14 / 0 | 12 / 0 | 0.01613 | 0.3689 | — | 4.80 |
| [`a2/vote5`](20261217T155250Z-c0a7603040364c5c97b211ab29698cc9.md) | 31 | 82.50% | 20 / 0 | 20 / 1 | 13 / 0 | 0.00909 | 0.0926 | 55/60 | 4.82 |
| [`a2/window2`](20261217T155258Z-17a4d5eabf34459e8bf843f8772b3bf1.md) | 31 | 85.00% | 20 / 18 | 20 / 16 | 14 / 12 | 0.00733 | 0.0167 | 57/60 | 4.84 |
| [`a2/window3`](20261217T155306Z-67cd069baa464c62a17d91260990bdaa.md) | 31 | 85.00% | 20 / 17 | 20 / 16 | 14 / 12 | 0.00733 | 0.0167 | 57/60 | 4.78 |
| [`a2/window86`](20261217T155314Z-586eb69b57cc45ef88a6ace14d726753.md) | 31 | 85.00% | 20 / 12 | 20 / 7 | 14 / 3 | 0.01200 | 0.2333 | 59/60 | 4.88 |
| [`a2/profile5`](20261217T155322Z-701334a5d4f544749aad5ea63afbd61d.md) | 31 | 85.00% | 20 / 16 | 20 / 11 | 14 / 10 | 0.00933 | 0.1000 | 58/60 | 5.42 |
| [`a3/core`](20261217T155331Z-c6ee9f5e2d454a1fb2f38d91666e3cc1.md) | 31 | 98.33% | 20 / 16 | 19 / 16 | 20 / 14 | 0.00567 | 0.0167 | — | 12.61 |
| [`a3/absolute`](20261217T155347Z-e30fb95dd1814f309ca675d955ef395c.md) | 31 | 88.33% | 20 / 18 | 19 / 15 | 16 / 10 | 0.00833 | 0.0667 | — | 13.14 |
| [`a3/energy`](20261217T155405Z-d5e51c96b8674a668cf373d219e5cd71.md) | 31 | 94.17% | 17 / 16 | 18 / 16 | 20 / 14 | 0.00733 | 0.0500 | — | 12.51 |
| [`a3/geometry`](20261217T155421Z-3b8a1bde044e43bc9b42ca11f6bbeb40.md) | 31 | 36.67% | 10 / 5 | 5 / 4 | 8 / 6 | 0.02600 | 1.1500 | — | 12.00 |
| [`a3/no_pin`](20261217T155436Z-679dac974c804e80ba0197ad35d35160.md) | 31 | 92.50% | 20 / 17 | 17 / 15 | 19 / 15 | 0.00633 | 0.0500 | — | 12.95 |
| [`a3/asym`](20261217T155452Z-00498ca70cd14506a53c5027508316e8.md) | 31 | 96.67% | 20 / 17 | 18 / 17 | 20 / 14 | 0.00633 | 0.0333 | — | 14.20 |
| [`a3/alternative`](20261217T155510Z-85191a0c65e549a19f9fb756cd210c05.md) | 31 | 95.00% | 19 / 17 | 19 / 17 | 19 / 14 | 0.00567 | 0.0167 | — | 18.07 |
| [`a4/direct`](20261217T155533Z-c6afe88aa4564f448769eed92b4101ab.md) | 31 | 100.00% | 20 / 20 | 20 / 20 | 20 / 18 | 0.00067 | 0.0000 | — | 1.99 |
| [`a4/augmented`](20261217T155540Z-b8bb45132a40446b802896d12e15443a.md) | 31 | 100.00% | 20 / 20 | 20 / 20 | 20 / 18 | 0.00067 | 0.0000 | — | 1.77 |
| [`a4/joint`](20261217T155546Z-c373e75351bb4ab4a23f8c4d9555fbb6.md) | 31 | 100.00% | 20 / 20 | 20 / 20 | 20 / 18 | 0.00067 | 0.0000 | — | 1.65 |
| [`a4/regression`](20261217T155552Z-218a81485a394ce2941d5f910aaa8e6c.md) | 31 | 100.00% | 20 / 0 | 20 / 1 | 20 / 1 | 0.00145 | 0.0500 | — | 1.52 |
| [`a4/representation`](20261217T155557Z-74c3f9df8bcd415dbb65c5ef867550fc.md) | 31 | 100.00% | 20 / 20 | 20 / 20 | 20 / 17 | 0.00100 | 0.0000 | — | 1.44 |
| [`a4/repeat`](20261217T155602Z-7cb28598b1034a9a83d294afbac1b729.md) | 73 | 100.00% | 20 / 20 | 20 / 20 | 20 / 18 | 0.00067 | 0.0000 | — | 1.57 |
