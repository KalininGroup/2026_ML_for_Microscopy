# A1 · Calibration-aware matching of mirrored IPT spectra

**Recommend [a1/extension](../../configs/a1/extension.json) for independent confirmation against baseline/official.** The offset, scale and curvature model achieved 60/60 near hits and 57/60 exact on synthetic tuning. Its difficulty-weighted near rate was 100%, **17.5 percentage points above official** and **15.0 points above A1 nominal**. The largest caveat is selection on just 60 maps drawn from the same 86 templates used for matching. The separate 48-map training diagnostic gave a smaller gain of 9.375 points vs official with a descriptive paired 95% interval of **−3.125 to +21.875**. Independent confirmation remains open.

| Evidence | Official | A1 nominal | Affine | Affine + curvature |
|---|---:|---:|---:|---:|
| Tuning W, 60 maps | 82.5% | 85.0% | 97.5% | 100.0% |
| Tuning hard near | 13/20 | 15/20 | 19/20 | 20/20 |
| Diagnostic near, nominal calibration | 24/24 | 24/24 | 24/24 | 24/24 |
| Diagnostic near, calibration affected | 20/24 | 18/24 | 23/24 | 23/24 |

[Implementation](../../approaches/a1/method.py) · [Plan](PLAN.md) · [All run records](#chronological-ledger) · [Aggregate exports](../../results/curated/a1/README.md) · [Figure captions and sources](../../figures/curated/a1/README.md)

## What drove the decision

On tuning, the weighted difference from official came entirely from the hard level. From official to the selected model, hard near counts rose from 13 to 20, exact counts from 12 to 19, angle MAE fell from 0.017° to 0.001° and ε MAE fell from 0.05 to zero. Exact counts also rose on easy and medium. The increment over unpenalized affine was only **one hard near hit** (2.5 weighted points). Adding curvature cost one easy exact hit and raised easy angle MAE from zero to 0.001°, while hard exact improved by two. These comparisons support allowing calibration more strongly than they support curvature specifically.

The matched comparison matters. On the diagnostic block, cropping the official renderer reduced W from 87.50% to 84.375%. Native nearest filling at nominal calibration scored 83.33%. With the same A1 renderer and mask, adding curvature to offset and scale achieved 96.875%. Among miscalibrated maps this model rescued five near misses and lost one vs nominal. On mixed maps it rescued one without losses. All 24 nominal-calibration near hits persisted. The difference vs A1 nominal was +13.54 points with interval [0, 28.125]. The remaining near miss exceeded the angle criterion. This pattern is consistent with the registration mechanism. The labeled training API does not reveal the actual calibration, so direct correction errors are available only on injections.

The harm screen allowed at most one net extra nominal-calibration miss vs official and required a positive net recovery on affected maps vs A1 nominal. Scale alone passed with +4 affected hits, affine, shrink and curvature with +5 each. Offset alone failed with −3. All five corrected tuning arms had zero net nominal-map harm in diagnostics. All eligibility checks were applied to unrounded canonical metrics after the seventh look. The eligible order was **extension, affine, shrink, scale**. Affine and shrink tied on W, 56 exact and two fitted coordinates. Their recorded prediction times of 6.65 and 7.81 seconds resolved the tie. The winner needed no tie-break. There were no extra looks or post-diagnostic changes.

![Weighted and per-level tuning rates](../../figures/curated/a1/tuning.svg)

### Counterexamples and trade-offs

- **Offset alone** improved winning correlation on 23 diagnostic maps but lost four near hits vs nominal among those improvements. It finished 12.5 points below official on that block. On tuning it tied official in W, lost one hard exact hit and raised hard angle MAE to 0.020°.
- **Scale alone** gained 13.33 tuning points over official, although medium near dropped by one, angle MAE rose to 0.005° and ε MAE to 0.05 on that level. The median diagnostic gap to second place narrowed from 0.0234 for nominal to 0.0189 for scale. The gate conversion can help a neighboring material match as well.
- **Regularization** helped on training 12–59, then tied affine on tuning aggregates. The selected penalty lost one hard exact hit relative to affine on training 60–107. On the earlier training block affine itself had fewer hard exact hits and larger hard angle error than official despite better W.
- **Extra energy freedom** looked promising but stayed training-only. Tip gating and joint fitting each reached 48/48 near and 47/48 exact on the diagnostic block. Under tip gating the mean best distant score rose to 0.8928, with median distant gap 0.0560 vs affine’s 0.0630. A change of apparent branch slope can also help a wrong template. These data do not establish a unique physical shift. The pre-diagnostic extension choice stands.
- **Curvature** increased winning correlation on 24 diagnostic draws with one lost near hit relative to nominal. Its median score gap was 0.03175 and median distant gap 0.06117, but one distant gap was only 0.00077. Two winners reached a search-box boundary (one scale, one curvature). A high similarity alone cannot certify a physical label.

## What the lead should confirm

Keep only the locked curvature model for A1. The lead can run the authorized external dev diagnostic once without reranking. Earlier dev exposure motivated the question, so dev is exploratory. Preregister the comparison, practical threshold and multiplicity policy across the parallel approaches before a single joint frozen cohort of 240 fresh synthetic maps, 80 per level. Include official in that same cohort. Please use 10,000 paired, within-level resamples with seed 3102 for ΔW. The proposed practical standard is at least +3 points and a paired 95% lower bound above zero, subject to the lead’s policy. A positive effect below target falls short. An interval crossing zero leaves direction uncertain. A wholly negative interval supports harm.

Seven related looks, multiple ablations and possible selection among approaches can make the winning result optimistic. The simulator draws new measurements from known grid points. It does not test unseen materials, solver bias, true instrument calibration, measurement inhomogeneity or the coupling of twist angle and gate conversion in devices. This assignment used neither dev nor real measurements, blind files or a holdout. It performed no freeze, integration, publication or submission.

## What was compared

The official baseline used its original map, nominal gate conversion and 0.05 filling lookup. The training-only interior arm passed the same baseline just the measured columns with |Vg| ≤ 30 V. A1 nominal changed lookup to each mirrored IPT template’s nearest native filling, keeping the interior window. All A1 corrections used exactly that renderer and support. Every prediction chose one of 86 distinct physical triples from one map’s conductance, bias and gate. No artifact files, training parameters beyond the chosen configuration, cross-map updates, sigma estimates or current measurements entered the decision.

I used the public theory audit to enforce a common support condition **before** matching. The most truncated library entries stop at ±3.7, so the simultaneous extremes of offset, scale and curvature guarantee only 29.3286 V. I retained the specified ±30 V window and excluded unsupported combinations globally. No affine grid points were lost. This check depends only on candidate calibration and public coverage. No endpoints or column counts enter the objective. Every comparison uses the same measured pixels within each map. The bias window is ±60 meV, with padded spectra reaching ±300 meV. See [design](DESIGN.md) for the full grid, monotonicity bound and implementation decisions.

For the selected model, I invert Vg = b + aν + cν² on the monotone branch. The search covers b within ±1.30 V, a from 8.759 to 10.241 V per filling, and c within ±0.130 V per filling², subject to the common support condition. It starts from a 9 × 9 × 9 lattice including nominal (0, 9.5, 0) and checks a 3 × 3 × 3 neighborhood at half and quarter steps around each template’s incumbent. The winner maximizes correlation with no shrinkage. Ties prefer a smaller standardized correction, then the lexicographic material triple and fixed theory order. The optional energy models sample E − δ − γν, with δ and γ bounded at ±1.30 meV and ±1.30 meV per filling respectively.

For each template I profiled global Pearson correlation after clipping negative conductance, dividing each column by its safeguarded mean and smoothing with a 1.5 meV Gaussian. The method tabulates column dot products, sums and squared norms. Energy interpolation includes the cross product of adjacent bank columns. Every hypothesis recomputes the global mean and norm. The search retains the best admissible calibration under the stated standardized quadratic penalty. Unpenalized models use λ = 0. A1 refines every template twice. The joint model alternates two parameter blocks on its coarse grid, then refines all five together. It can miss other maxima. No template pruning, solver fitting or independent calibration prior was used.

### Reading the evidence

- W gives near-hit rates weights 1, 2 and 3 for easy, medium and hard levels, divided by six. Near means angle within 0.02°, ε within 1 and an equal ratio. Exact means the generating triple. The pinned scorer ran unchanged. Its numerical tolerances are documented in [the evaluation protocol](../../docs/protocol.md). No prediction used its numerical slack. Counts, MAE and rates use all observations, including misses. No uncertainty outputs were offered, so joint coverage is unavailable.
- The 12 pilot maps measure cost and engineering correctness only. Controls used deterministic injections on public IPT. Each subsequent training block had 16 draws per level and 12 per profile. Diagnostic intervals resample within each level, preserving pairs across methods, for 10,000 draws with NumPy seed 3102. Intervals are pointwise percentile 95% summaries in percentage points. The development intervals also reflect selection on the same draws. Neither set corrects for multiple comparisons.
- The fixed 60-map tuning set contains 20 per level. Only the canonical aggregate records were read. There is no tuning interval, profile breakdown, paired transition count, ratio confusion count or case-level analysis. Marginal rates cannot recover pairing. All tuning looks entered the selection record, including failures to improve.

## Canonical tuning results

Across the balanced tuning set, exact recovery rose from 75% for official to 95% for the selected arm. Mean absolute angle error fell from 0.008° to 0.001° and mean absolute screening error from 0.0167 to zero. The first table follows the actual look order. Shrink uses λ = 0.001 and extension adds curvature to unpenalized affine. Times come from the canonical records and exclude outer interpreter startup. Dashes identify controls or a failed eligibility condition. Differences use percentage points.

| Arm | W | Near | Exact | Δ official (pp) | Δ nominal (pp) | Predict s | Wall s | Eligible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| official | 82.5000% | 53/60 | 45/60 | +0.00 | -2.50 | 6.58 | 8.84 | — |
| nominal | 85.0000% | 53/60 | 44/60 | +2.50 | +0.00 | 4.82 | 6.92 | — |
| affine | 97.5000% | 59/60 | 56/60 | +15.00 | +12.50 | 6.65 | 9.27 | Yes |
| shrink | 97.5000% | 59/60 | 56/60 | +15.00 | +12.50 | 7.81 | 10.05 | Yes |
| offset | 82.5000% | 53/60 | 46/60 | +0.00 | -2.50 | 6.75 | 9.08 | — |
| scale | 95.8333% | 58/60 | 53/60 | +13.33 | +10.83 | 5.65 | 7.96 | Yes |
| extension | 100.0000% | 60/60 | 57/60 | +17.50 | +15.00 | 13.82 | 16.21 | Yes |

| Arm | Level | Near | Exact | Angle MAE (°) | ε MAE |
| --- | --- | --- | --- | --- | --- |
| official | easy | 20/20 (100.0%) | 17/20 (85.0%) | 0.00300 | 0.0000 |
| official | medium | 20/20 (100.0%) | 16/20 (80.0%) | 0.00400 | 0.0000 |
| official | hard | 13/20 (65.0%) | 12/20 (60.0%) | 0.01700 | 0.0500 |
| nominal | easy | 19/20 (95.0%) | 16/20 (80.0%) | 0.00500 | 0.0000 |
| nominal | medium | 19/20 (95.0%) | 15/20 (75.0%) | 0.00300 | 0.1000 |
| nominal | hard | 15/20 (75.0%) | 13/20 (65.0%) | 0.01400 | 0.1000 |
| affine | easy | 20/20 (100.0%) | 20/20 (100.0%) | 0.00000 | 0.0000 |
| affine | medium | 20/20 (100.0%) | 19/20 (95.0%) | 0.00100 | 0.0000 |
| affine | hard | 19/20 (95.0%) | 17/20 (85.0%) | 0.00400 | 0.0000 |
| shrink | easy | 20/20 (100.0%) | 20/20 (100.0%) | 0.00000 | 0.0000 |
| shrink | medium | 20/20 (100.0%) | 19/20 (95.0%) | 0.00100 | 0.0000 |
| shrink | hard | 19/20 (95.0%) | 17/20 (85.0%) | 0.00400 | 0.0000 |
| offset | easy | 20/20 (100.0%) | 19/20 (95.0%) | 0.00100 | 0.0000 |
| offset | medium | 20/20 (100.0%) | 16/20 (80.0%) | 0.00400 | 0.0000 |
| offset | hard | 13/20 (65.0%) | 11/20 (55.0%) | 0.02000 | 0.0500 |
| scale | easy | 20/20 (100.0%) | 19/20 (95.0%) | 0.00100 | 0.0000 |
| scale | medium | 19/20 (95.0%) | 18/20 (90.0%) | 0.00500 | 0.0500 |
| scale | hard | 19/20 (95.0%) | 16/20 (80.0%) | 0.00500 | 0.0500 |
| extension | easy | 20/20 (100.0%) | 19/20 (95.0%) | 0.00100 | 0.0000 |
| extension | medium | 20/20 (100.0%) | 19/20 (95.0%) | 0.00100 | 0.0000 |
| extension | hard | 20/20 (100.0%) | 19/20 (95.0%) | 0.00100 | 0.0000 |

## What the controlled distortions establish

The 12 noise-free sources were selected once without replacement. Their four views stayed paired. The clean nominal matcher saturated at 12/12 exact, so this view tests implementation and cannot demonstrate a gain. On the two affine injections nominal matching recovered 1/12 and 7/12 exactly in the prescribed order. Only six of 12 sources were near on both views, and none was exact on both. Both fitted arms recovered both views exactly for every source. Affine fitting rescued 16 exact and six near misses without losses. Its mean filling RMSE fell from 0.1537 to 0.0159. Freeing three more parameters raised that error to 0.0214 despite identical label recovery.

With all five distortions, affine fitting traded two exact rescues for two losses and one near rescue for one loss. Its angle MAE rose from 0.0067° to 0.0117° even as filling RMSE fell from 0.2050 to 0.0834. Joint fitting restored 12/12 exact and reduced mean filling RMSE to 0.0063. Calibration fit and label recovery can move differently.

Both known-calibration arms scored 48/48 exact. Each of the 86 competitors received the same injected calibration, always outside ordinary inference. Over candidate correlations, the maximum absolute discrepancy between direct rendering and the prepared bank was below 2.2×10⁻⁹ for clean and affine views. With bias shifts the mean discrepancy was 0.00192 and the maximum 0.01149. The lowest generating-template correlation was 0.99910. The shifted bank interpolates normalized, smoothed columns between neighboring shift nodes, so it only approximates direct sampling at an arbitrary energy. The exact forward arm is a calibration diagnostic on the generating family, without independent noise.

![Recovery and error on the controlled views](../../figures/curated/a1/injections.svg)

The controlled bank took 3.04 s to build. Direct generation of the four 86-template sets took 1.96, 1.99, 1.96 and 2.12 s. For the affine views the injected (b, a) pairs were (1 V, 8.93 V/filling) and (−1 V, 10.07 V/filling). The combined view used the first pair with c = 0.10 V/filling², δ = −1 meV and γ = 1 meV/filling. These views share no added measurement noise. The paired summaries weight each source equally.

| View | Arm | Near | Exact | Near R/L | Exact R/L | θ MAE (°) | ε MAE | Predict s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | nominal | 12/12 (100.0%) | 12/12 (100.0%) | 0/0 | 0/0 | 0.00000 | 0.0000 | 0.091 |
| clean | direct | 12/12 (100.0%) | 12/12 (100.0%) | 0/0 | 0/0 | 0.00000 | 0.0000 | 0.010 |
| clean | known | 12/12 (100.0%) | 12/12 (100.0%) | 0/0 | 0/0 | 0.00000 | 0.0000 | 3.257 |
| clean | affine | 12/12 (100.0%) | 12/12 (100.0%) | 0/0 | 0/0 | 0.00000 | 0.0000 | 0.404 |
| clean | joint | 12/12 (100.0%) | 12/12 (100.0%) | 0/0 | 0/0 | 0.00000 | 0.0000 | 21.083 |
| affine | nominal | 18/24 (75.0%) | 8/24 (33.3%) | 0/0 | 0/0 | 0.01583 | 0.3750 | 0.189 |
| affine | direct | 24/24 (100.0%) | 24/24 (100.0%) | 6/0 | 16/0 | 0.00000 | 0.0000 | 0.021 |
| affine | known | 24/24 (100.0%) | 24/24 (100.0%) | 6/0 | 16/0 | 0.00000 | 0.0000 | 6.926 |
| affine | affine | 24/24 (100.0%) | 24/24 (100.0%) | 6/0 | 16/0 | 0.00000 | 0.0000 | 0.673 |
| affine | joint | 24/24 (100.0%) | 24/24 (100.0%) | 6/0 | 16/0 | 0.00000 | 0.0000 | 40.319 |
| combined | nominal | 11/12 (91.7%) | 8/12 (66.7%) | 0/0 | 0/0 | 0.00667 | 0.0833 | 0.094 |
| combined | direct | 12/12 (100.0%) | 12/12 (100.0%) | 1/0 | 4/0 | 0.00000 | 0.0000 | 0.011 |
| combined | known | 12/12 (100.0%) | 12/12 (100.0%) | 1/0 | 4/0 | 0.00000 | 0.0000 | 3.452 |
| combined | affine | 11/12 (91.7%) | 8/12 (66.7%) | 1/1 | 2/2 | 0.01167 | 0.0833 | 0.358 |
| combined | joint | 12/12 (100.0%) | 12/12 (100.0%) | 1/0 | 4/0 | 0.00000 | 0.0000 | 21.415 |

R/L means rescues and losses vs nominal. Direct and known both receive the true calibration. Direct uses the full forward model, known uses the A1 approximation. Prediction excludes shared rendering and setup. Calibration columns show mean absolute errors, including residuals for coordinates fixed at nominal. RMSE in filling units is averaged over maps or pooled over all interior gates and maps.

| View | Arm | b (V) | a (V/filling) | c (V/filling²) | δ (meV) | γ (meV/filling) | Mean RMSE | Pooled RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | nominal | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| clean | direct | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| clean | known | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| clean | affine | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| clean | joint | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| affine | nominal | 1.00000 | 0.57000 | 0.00000 | 0.00000 | 0.00000 | 0.15367 | 0.15395 |
| affine | direct | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| affine | known | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| affine | affine | 0.09401 | 0.07214 | 0.00000 | 0.00000 | 0.00000 | 0.01593 | 0.02101 |
| affine | joint | 0.16042 | 0.09530 | 0.01828 | 0.00000 | 0.00000 | 0.02136 | 0.02873 |
| combined | nominal | 1.00000 | 0.57000 | 0.10000 | 1.00000 | 1.00000 | 0.20501 | 0.20501 |
| combined | direct | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| combined | known | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| combined | affine | 0.08542 | 0.20870 | 0.10000 | 1.00000 | 1.00000 | 0.08340 | 0.08413 |
| combined | joint | 0.02500 | 0.01425 | 0.01375 | 0.02500 | 0.02500 | 0.00632 | 0.00632 |

### Directed competition

Across 12 × 86 comparisons the correct correlation stayed at one to numerical precision. Affine optimization increased 821/1,020 wrong-template correlations, by 0.07114 on average across **all** wrong matches. Mean best wrong correlation rose from 0.92724 to 0.93240. Eight of 12 closest wrong labels were still near. The mean best distant correlation rose from 0.87718 to 0.89563. Neither the winner nor the strongest rival switched on any source, with zero top ties. The minimum distant gap was 0.04076. The overall strongest wrong pair was already at 0.99370 before correction and remained there. Its 0.00630 gap is a warning about discrimination among nearby labels.

On that pair, fixing each of 33 scales and optimizing over 33 offsets per template produced four changes of the top label across the scale grid and zero ties. The selected rival never overtook the source. Other competitors accounted for the switches. These directed scores describe 12 sources and a finite search. They cannot establish fundamental non-identifiability or provide physical uncertainty bounds.

![Changes in competitive scores and the scale profile](../../figures/curated/a1/competition.svg)

The complete directed before/after tables are retained in the local control job’s `view0.npz` (score planes 0 and 3). The exported competition evidence consists of aggregate statistics and the selected score profile.

## Training comparisons

The two blocks below are labeled synthetic training, distinct from official development data. Each includes the full and cropped official controls and all eleven A1 configurations. The first table in each block reports counts out of 48 and ΔW in percentage points, with the 95% paired interval described above. Build costs are shared within a bank type and shown per method for comparison. Prediction time covers all 48 maps and excludes label scoring and diagnostics.

| Name | Free coordinates and penalty |
|---|---|
| nominal | No correction |
| offset, scale | b alone, a alone |
| affine | b and a |
| reg1, reg2, reg3 | Affine with λ = 0.0001, 0.001 or 0.01 respectively |
| curve, bias, tip | Affine plus c, δ or γ respectively |
| joint | All five coordinates |

### Design block · indices 12–59

Reg2 and reg3 tied on W and 41 exact, so the smaller penalty won. Curve and joint tied on W. The predeclared extension rule favored three parameters over five, even though joint recovered six more exact labels. Bias and tip each beat affine in W but fell short of those two alternatives. These comparisons used the same 12-map timing pilot. The [lock](LOCK.md) was committed before the diagnostic pass.

| Arm | W | Near | Exact | Δ official [95%] | Δ nominal [95%] | Build s | Predict s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| official | 88.54% | 44 | 37 | +0.00 [0.00, 0.00] | +4.17 [0.00, 11.46] | 3.46 | 0.27 |
| interior | 88.54% | 44 | 35 | +0.00 [0.00, 0.00] | +4.17 [0.00, 11.46] | 3.46 | 0.30 |
| nominal | 84.38% | 42 | 38 | -4.17 [-11.46, 0.00] | +0.00 [0.00, 0.00] | 1.55 | 0.35 |
| offset | 76.04% | 40 | 37 | -12.50 [-25.00, -3.12] | -8.33 [-18.75, 0.00] | 1.55 | 0.62 |
| scale | 90.62% | 45 | 40 | +2.08 [-7.29, 11.46] | +6.25 [0.00, 14.58] | 1.55 | 0.64 |
| affine | 93.75% | 46 | 41 | +5.21 [-6.25, 16.67] | +9.38 [-3.12, 21.88] | 1.55 | 1.67 |
| reg1 | 93.75% | 46 | 41 | +5.21 [-6.25, 16.67] | +9.38 [-3.12, 21.88] | 1.55 | 1.66 |
| reg2 | 96.88% | 47 | 41 | +8.33 [0.00, 17.71] | +12.50 [3.12, 23.96] | 1.55 | 1.73 |
| reg3 | 96.88% | 47 | 41 | +8.33 [0.00, 17.71] | +12.50 [3.12, 23.96] | 1.55 | 1.63 |
| curve | 100.00% | 48 | 42 | +11.46 [2.08, 22.92] | +15.62 [5.21, 28.12] | 1.55 | 10.18 |
| bias | 96.88% | 47 | 43 | +8.33 [-3.12, 20.83] | +12.50 [0.00, 26.04] | 3.34 | 33.32 |
| tip | 96.88% | 47 | 46 | +8.33 [0.00, 17.71] | +12.50 [3.12, 23.96] | 3.34 | 38.88 |
| joint | 100.00% | 48 | 48 | +11.46 [2.08, 22.92] | +15.62 [5.21, 28.12] | 3.34 | 105.81 |

Each profile cell shows near / exact counts out of 12. Last columns count marginal failures of the near criterion out of 48, which may overlap.

| Arm | Noisy tip | Warm broad | Miscalibrated | Mixed | θ | ε | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| official | 12/11 | 12/12 | 9/5 | 11/9 | 3 | 2 | 2 |
| interior | 12/10 | 12/11 | 9/5 | 11/9 | 3 | 2 | 2 |
| nominal | 12/12 | 12/12 | 8/7 | 10/7 | 5 | 2 | 2 |
| offset | 12/12 | 12/12 | 8/6 | 8/7 | 7 | 1 | 4 |
| scale | 12/12 | 12/12 | 10/8 | 11/8 | 1 | 1 | 3 |
| affine | 12/12 | 12/12 | 11/8 | 11/9 | 2 | 0 | 2 |
| reg1 | 12/12 | 12/12 | 11/8 | 11/9 | 2 | 0 | 2 |
| reg2 | 12/12 | 12/12 | 11/8 | 12/9 | 1 | 0 | 1 |
| reg3 | 12/12 | 12/12 | 11/8 | 12/9 | 0 | 0 | 1 |
| curve | 12/12 | 12/12 | 12/8 | 12/10 | 0 | 0 | 0 |
| bias | 12/12 | 12/12 | 12/10 | 11/9 | 1 | 0 | 1 |
| tip | 12/12 | 12/12 | 11/10 | 12/12 | 1 | 0 | 0 |
| joint | 12/12 | 12/12 | 12/12 | 12/12 | 0 | 0 | 0 |

Rescues / losses out of 48 for each comparator.

| Arm | Near vs official | Exact vs official | Near vs nominal | Exact vs nominal |
| --- | --- | --- | --- | --- |
| official | 0/0 | 0/0 | 2/0 | 2/3 |
| interior | 0/0 | 0/2 | 2/0 | 2/5 |
| nominal | 0/2 | 3/2 | 0/0 | 0/0 |
| offset | 0/4 | 3/3 | 1/3 | 1/2 |
| scale | 2/1 | 4/1 | 3/0 | 2/0 |
| affine | 3/1 | 5/1 | 5/1 | 5/2 |
| reg1 | 3/1 | 5/1 | 5/1 | 5/2 |
| reg2 | 3/0 | 5/1 | 5/0 | 5/2 |
| reg3 | 3/0 | 5/1 | 5/0 | 5/2 |
| curve | 4/0 | 5/0 | 6/0 | 5/1 |
| bias | 4/1 | 7/1 | 6/1 | 7/2 |
| tip | 3/0 | 9/0 | 5/0 | 9/1 |
| joint | 4/0 | 11/0 | 6/0 | 10/0 |

For each A1 arm, peak and outside are mean winning score and mean best score outside its near neighborhood. Gaps are medians to second place, second place by raw score along the search path, and the best distant triple. Boundary counts maps where any winning coordinate reached a box bound. The last three columns count maps with increased winning correlation vs nominal, the subset losing a near hit and the subset staying wrong.

| Arm | Peak | Gap | Raw gap | Outside | Far gap | Ties | Boundary | Higher ρ | Lost | Still wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | 0.8555 | 0.0242 | 0.0242 | 0.7797 | 0.0599 | 0 | 0 | 0 | 0 | 0 |
| offset | 0.8991 | 0.0315 | 0.0315 | 0.8159 | 0.0681 | 0 | 3 | 23 | 3 | 5 |
| scale | 0.8717 | 0.0189 | 0.0189 | 0.8110 | 0.0474 | 0 | 3 | 24 | 0 | 3 |
| affine | 0.9342 | 0.0274 | 0.0274 | 0.8610 | 0.0582 | 0 | 4 | 24 | 1 | 1 |
| reg1 | 0.9340 | 0.0274 | 0.0274 | 0.8607 | 0.0584 | 0 | 4 | 24 | 1 | 1 |
| reg2 | 0.9323 | 0.0266 | 0.0278 | 0.8583 | 0.0602 | 0 | 3 | 24 | 0 | 1 |
| reg3 | 0.9201 | 0.0273 | 0.0293 | 0.8397 | 0.0719 | 0 | 1 | 24 | 0 | 1 |
| curve | 0.9422 | 0.0278 | 0.0278 | 0.8664 | 0.0659 | 0 | 2 | 24 | 0 | 0 |
| bias | 0.9440 | 0.0267 | 0.0267 | 0.8702 | 0.0658 | 0 | 5 | 36 | 1 | 0 |
| tip | 0.9538 | 0.0348 | 0.0348 | 0.8790 | 0.0546 | 0 | 3 | 36 | 0 | 1 |
| joint | 0.9772 | 0.0388 | 0.0388 | 0.8961 | 0.0798 | 0 | 3 | 36 | 0 | 0 |

| Arm | Level | Near | Exact | Angle MAE (°) | ε MAE |
| --- | --- | --- | --- | --- | --- |
| official | easy | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| official | medium | 15/16 (93.8%) | 11/16 (68.8%) | 0.00750 | 0.0000 |
| official | hard | 13/16 (81.2%) | 11/16 (68.8%) | 0.00875 | 0.3750 |
| interior | easy | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| interior | medium | 15/16 (93.8%) | 9/16 (56.2%) | 0.00875 | 0.1250 |
| interior | hard | 13/16 (81.2%) | 11/16 (68.8%) | 0.00875 | 0.3750 |
| nominal | easy | 15/16 (93.8%) | 15/16 (93.8%) | 0.00250 | 0.0000 |
| nominal | medium | 15/16 (93.8%) | 12/16 (75.0%) | 0.00625 | 0.0000 |
| nominal | hard | 12/16 (75.0%) | 11/16 (68.8%) | 0.01125 | 0.3750 |
| offset | easy | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| offset | medium | 15/16 (93.8%) | 13/16 (81.2%) | 0.00500 | 0.1250 |
| offset | hard | 9/16 (56.2%) | 9/16 (56.2%) | 0.02000 | 0.2500 |
| scale | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| scale | medium | 16/16 (100.0%) | 13/16 (81.2%) | 0.00375 | 0.0000 |
| scale | hard | 13/16 (81.2%) | 11/16 (68.8%) | 0.00750 | 0.1250 |
| affine | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| affine | medium | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| affine | hard | 14/16 (87.5%) | 10/16 (62.5%) | 0.01500 | 0.0000 |
| reg1 | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| reg1 | medium | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| reg1 | hard | 14/16 (87.5%) | 10/16 (62.5%) | 0.01500 | 0.0000 |
| reg2 | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| reg2 | medium | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| reg2 | hard | 15/16 (93.8%) | 10/16 (62.5%) | 0.01125 | 0.0000 |
| reg3 | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| reg3 | medium | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| reg3 | hard | 15/16 (93.8%) | 10/16 (62.5%) | 0.00750 | 0.0000 |
| curve | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| curve | medium | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| curve | hard | 16/16 (100.0%) | 11/16 (68.8%) | 0.00625 | 0.0000 |
| bias | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| bias | medium | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| bias | hard | 15/16 (93.8%) | 12/16 (75.0%) | 0.00875 | 0.0000 |
| tip | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| tip | medium | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| tip | hard | 15/16 (93.8%) | 14/16 (87.5%) | 0.00500 | 0.0000 |
| joint | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| joint | medium | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| joint | hard | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |

### Locked diagnostic block · indices 60–107

This block informed the prespecified harm screen only. No alternative from this table was promoted after the lock. The official interior control lost one nominal-calibration hit relative to full official. All A1 arms retained 24/24.

| Arm | W | Near | Exact | Δ official [95%] | Δ nominal [95%] | Build s | Predict s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| official | 87.50% | 44 | 39 | +0.00 [0.00, 0.00] | +4.17 [0.00, 10.42] | 4.29 | 0.24 |
| interior | 84.38% | 43 | 34 | -3.12 [-9.38, 0.00] | +1.04 [-7.29, 8.33] | 4.29 | 0.21 |
| nominal | 83.33% | 42 | 38 | -4.17 [-10.42, 0.00] | +0.00 [0.00, 0.00] | 2.02 | 0.34 |
| offset | 75.00% | 39 | 37 | -12.50 [-23.96, -3.12] | -8.33 [-19.79, 2.08] | 2.02 | 0.52 |
| scale | 93.75% | 46 | 42 | +6.25 [0.00, 15.62] | +10.42 [2.08, 20.83] | 2.02 | 0.50 |
| affine | 96.88% | 47 | 41 | +9.38 [-3.12, 21.88] | +13.54 [0.00, 28.12] | 2.02 | 1.82 |
| reg1 | 96.88% | 47 | 41 | +9.38 [-3.12, 21.88] | +13.54 [0.00, 28.12] | 2.02 | 2.15 |
| reg2 | 96.88% | 47 | 40 | +9.38 [-3.12, 21.88] | +13.54 [0.00, 28.12] | 2.02 | 1.80 |
| reg3 | 93.75% | 46 | 43 | +6.25 [0.00, 15.62] | +10.42 [2.08, 20.83] | 2.02 | 1.83 |
| curve | 96.88% | 47 | 42 | +9.38 [-3.12, 21.88] | +13.54 [0.00, 28.12] | 2.02 | 14.31 |
| bias | 96.88% | 47 | 40 | +9.38 [-3.12, 21.88] | +13.54 [0.00, 28.12] | 3.93 | 38.75 |
| tip | 100.00% | 48 | 47 | +12.50 [3.12, 25.00] | +16.67 [5.21, 29.17] | 3.93 | 37.87 |
| joint | 100.00% | 48 | 47 | +12.50 [3.12, 25.00] | +16.67 [5.21, 29.17] | 3.93 | 95.68 |

Each profile cell shows near / exact counts out of 12. Last columns count marginal failures of the near criterion out of 48, which may overlap.

| Arm | Noisy tip | Warm broad | Miscalibrated | Mixed | θ | ε | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| official | 12/12 | 12/12 | 9/6 | 11/9 | 3 | 1 | 1 |
| interior | 11/9 | 12/11 | 9/7 | 11/7 | 4 | 2 | 0 |
| nominal | 12/12 | 12/12 | 7/6 | 11/8 | 6 | 1 | 0 |
| offset | 12/12 | 12/12 | 8/7 | 7/6 | 8 | 0 | 1 |
| scale | 12/12 | 12/12 | 11/8 | 11/10 | 2 | 0 | 1 |
| affine | 12/12 | 12/12 | 11/9 | 12/8 | 1 | 0 | 0 |
| reg1 | 12/12 | 12/12 | 11/9 | 12/8 | 1 | 0 | 0 |
| reg2 | 12/12 | 12/12 | 11/9 | 12/7 | 1 | 0 | 0 |
| reg3 | 12/12 | 12/12 | 11/10 | 11/9 | 2 | 0 | 0 |
| curve | 12/12 | 12/12 | 11/9 | 12/9 | 1 | 0 | 0 |
| bias | 12/12 | 12/12 | 11/9 | 12/7 | 1 | 0 | 0 |
| tip | 12/12 | 12/12 | 12/11 | 12/12 | 0 | 0 | 0 |
| joint | 12/12 | 12/12 | 12/12 | 12/11 | 0 | 0 | 0 |

Rescues / losses out of 48 for each comparator.

| Arm | Near vs official | Exact vs official | Near vs nominal | Exact vs nominal |
| --- | --- | --- | --- | --- |
| official | 0/0 | 0/0 | 2/0 | 2/1 |
| interior | 0/1 | 1/6 | 2/1 | 3/7 |
| nominal | 0/2 | 1/2 | 0/0 | 0/0 |
| offset | 0/5 | 3/5 | 1/4 | 3/4 |
| scale | 2/0 | 3/0 | 4/0 | 4/0 |
| affine | 4/1 | 4/2 | 6/1 | 5/2 |
| reg1 | 4/1 | 4/2 | 6/1 | 5/2 |
| reg2 | 4/1 | 4/3 | 6/1 | 5/3 |
| reg3 | 2/0 | 5/1 | 4/0 | 6/1 |
| curve | 4/1 | 4/1 | 6/1 | 6/2 |
| bias | 4/1 | 4/3 | 6/1 | 5/3 |
| tip | 4/0 | 8/0 | 6/0 | 9/0 |
| joint | 4/0 | 9/1 | 6/0 | 10/1 |

For each A1 arm, peak and outside are mean winning score and mean best score outside its near neighborhood. Gaps are medians to second place, second place by raw score along the search path, and the best distant triple. Boundary counts maps where any winning coordinate reached a box bound. The last three columns count maps with increased winning correlation vs nominal, the subset losing a near hit and the subset staying wrong.

| Arm | Peak | Gap | Raw gap | Outside | Far gap | Ties | Boundary | Higher ρ | Lost | Still wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | 0.8617 | 0.0234 | 0.0234 | 0.7964 | 0.0515 | 0 | 0 | 0 | 0 | 0 |
| offset | 0.9059 | 0.0288 | 0.0288 | 0.8348 | 0.0530 | 0 | 2 | 23 | 4 | 5 |
| scale | 0.8729 | 0.0189 | 0.0189 | 0.8202 | 0.0407 | 0 | 0 | 22 | 0 | 2 |
| affine | 0.9401 | 0.0308 | 0.0308 | 0.8703 | 0.0630 | 0 | 3 | 24 | 1 | 0 |
| reg1 | 0.9399 | 0.0311 | 0.0308 | 0.8700 | 0.0630 | 0 | 3 | 24 | 1 | 0 |
| reg2 | 0.9383 | 0.0307 | 0.0313 | 0.8681 | 0.0630 | 0 | 2 | 24 | 1 | 0 |
| reg3 | 0.9253 | 0.0320 | 0.0313 | 0.8545 | 0.0616 | 0 | 0 | 24 | 0 | 2 |
| curve | 0.9472 | 0.0317 | 0.0317 | 0.8775 | 0.0612 | 0 | 2 | 24 | 1 | 0 |
| bias | 0.9471 | 0.0327 | 0.0327 | 0.8772 | 0.0600 | 0 | 2 | 36 | 1 | 0 |
| tip | 0.9610 | 0.0325 | 0.0325 | 0.8928 | 0.0560 | 0 | 4 | 36 | 0 | 0 |
| joint | 0.9801 | 0.0403 | 0.0403 | 0.9074 | 0.0647 | 0 | 1 | 36 | 0 | 0 |

| Arm | Level | Near | Exact | Angle MAE (°) | ε MAE |
| --- | --- | --- | --- | --- | --- |
| official | easy | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| official | medium | 16/16 (100.0%) | 13/16 (81.2%) | 0.00375 | 0.0625 |
| official | hard | 12/16 (75.0%) | 11/16 (68.8%) | 0.01250 | 0.1875 |
| interior | easy | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| interior | medium | 16/16 (100.0%) | 13/16 (81.2%) | 0.00375 | 0.0000 |
| interior | hard | 11/16 (68.8%) | 7/16 (43.8%) | 0.02125 | 0.3750 |
| nominal | easy | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| nominal | medium | 14/16 (87.5%) | 13/16 (81.2%) | 0.00750 | 0.0625 |
| nominal | hard | 12/16 (75.0%) | 11/16 (68.8%) | 0.01875 | 0.1250 |
| offset | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| offset | medium | 13/16 (81.2%) | 12/16 (75.0%) | 0.01125 | 0.0625 |
| offset | hard | 10/16 (62.5%) | 9/16 (56.2%) | 0.02125 | 0.0625 |
| scale | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| scale | medium | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| scale | hard | 14/16 (87.5%) | 12/16 (75.0%) | 0.01000 | 0.0625 |
| affine | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| affine | medium | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| affine | hard | 15/16 (93.8%) | 11/16 (68.8%) | 0.00625 | 0.0625 |
| reg1 | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| reg1 | medium | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| reg1 | hard | 15/16 (93.8%) | 11/16 (68.8%) | 0.00625 | 0.0625 |
| reg2 | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| reg2 | medium | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| reg2 | hard | 15/16 (93.8%) | 10/16 (62.5%) | 0.00625 | 0.1250 |
| reg3 | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| reg3 | medium | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| reg3 | hard | 14/16 (87.5%) | 12/16 (75.0%) | 0.00750 | 0.0625 |
| curve | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| curve | medium | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| curve | hard | 15/16 (93.8%) | 12/16 (75.0%) | 0.00625 | 0.0000 |
| bias | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| bias | medium | 16/16 (100.0%) | 14/16 (87.5%) | 0.00250 | 0.0000 |
| bias | hard | 15/16 (93.8%) | 10/16 (62.5%) | 0.00625 | 0.1250 |
| tip | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| tip | medium | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| tip | hard | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |
| joint | easy | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| joint | medium | 16/16 (100.0%) | 16/16 (100.0%) | 0.00000 | 0.0000 |
| joint | hard | 16/16 (100.0%) | 15/16 (93.8%) | 0.00125 | 0.0000 |

## Resources and verification

The recorder charged 784.212 seconds of serial wall time (13 min 4 s) against 2,700 seconds. Measured child CPU time totaled 795.95 seconds, including recorder subprocesses. Peak single-process RSS was 813,944 KiB (about 795 MiB). Peak RSS is a per-process measure. The recorder did not measure simultaneous aggregate RSS. Each job inherited the two-CPU mask and single-thread library limits, with a conservative 3 GiB address-space cap per process. The shared test includes two internal dummy fixtures. The runner uses a coordinator and a restricted prediction process. Monitored folders occupied 9,208 KiB at the last check before final notes, far below 8 GiB. This measure includes preexisting files and excludes the shared repository metadata. Run-level limits and before/after totals are in the linked records.

On training indices 0–11, library construction plus 240 mean-cost predictions projected 48.36 s for the selected variant and 391.09 s for the costliest joint arm. The timing estimates exclude coordinator overhead and vary with host load. For the selected variant the actual canonical prediction step including worker setup was 13.82 s for 60 maps, with 16.21 s inside the runner and 19.44 s including startup. No 240-map test was performed here. The official baseline’s 60-map prediction step took 6.58 s. Both are well inside the equal resource allowance.

The pinned theory check and all five shared tests passed. The final A1 suite passed 11 tests covering inverse geometry, physical signs and units, bounds, score parity, native lookup, ties, read-only inputs, discard invariance, deterministic reversal of all locked specs, schema and selection. Across 11,352 fitted pilot correlations the largest absolute difference from direct Pearson was 6.66 × 10⁻¹⁶. Reverse-order pilot repeats for affine and joint checked reproducibility only. No stochastic rerolls, training exclusions, tuning failures, interrupted plans or unresolved checks occurred.

The [aggregate audit](audit.py) verified common protocol, data, Python, lock, split, evaluator, revision, 20 observations per level, configuration and input SHA-256 `569d37a653917bd676c31f2b5f4895a5279fcad6bc567e3b4935370b19f44286`. All seven runs used the same limits. The [evidence check](verify.py) verified prior recorder files, exact aggregate copies, both training blocks against the pinned scorer, fitted bounds and objective arithmetic, canonical plans and records, and byte-for-byte regeneration of the three SVGs. It used the runner’s recorded prediction digests and checked file presence without reading tuning rows.

### Decisions and deviations

The initial missing handoff stopped work before research. The lead supplied a matching regular file and authorized resumption. The later source-base difference was confined to handoff documentation and ignore rules. The public grid audit led to the shared 3.7 feasibility bound described above. No scope, benchmark, selection or look-budget change followed. All optional single-coordinate additions and the combined search ran. I chose the template-specific search, leaving the optional shared calibration-first approach and robust alternatives untested. The selected three-term arm was evaluated on both noisy training blocks and tuning. The noise-free estimated arms were affine and joint, so the injections do not separately validate the selected arm’s curvature error. I used no CT-QMC training or independent physics comparison. No sigma estimates were validated. After look seven the only work was the registered decision, reporting and evidence verification. The first figure export is preserved. The final export removes trailing SVG whitespace and retains byte-identical PNG previews.

### Pilot timing

| Arm | Build (s) | Mean (ms) | Max (ms) | 60 maps (s) | 240 maps (s) |
| --- | --- | --- | --- | --- | --- |
| official | 3.31 | 4.51 | 5.42 | 3.58 | 4.39 |
| interior | 3.31 | 3.96 | 4.71 | 3.55 | 4.26 |
| nominal | 1.53 | 7.29 | 8.54 | 1.97 | 3.28 |
| offset | 1.53 | 11.45 | 13.08 | 2.22 | 4.28 |
| scale | 1.53 | 11.64 | 13.00 | 2.23 | 4.32 |
| affine | 1.53 | 31.85 | 33.75 | 3.44 | 9.17 |
| reg1 | 1.53 | 32.54 | 38.55 | 3.48 | 9.34 |
| reg2 | 1.53 | 30.97 | 38.55 | 3.39 | 8.96 |
| reg3 | 1.53 | 30.83 | 34.25 | 3.38 | 8.93 |
| curve | 1.53 | 195.13 | 260.89 | 13.24 | 48.36 |
| bias | 3.23 | 681.92 | 709.86 | 44.15 | 166.89 |
| tip | 3.23 | 714.90 | 971.48 | 46.13 | 174.81 |
| joint | 3.23 | 1616.05 | 1724.88 | 100.20 | 391.09 |

## Chronological ledger

Every recorded job completed. Each linked note includes the exact invocation, UTC start, full revision, seed scope, resources, interpretation, limitations and output hashes. For canonical rows the first ID belongs to the runner and the second to the timing wrapper. Each such pair describes a single look. For other rows the recorder is the sole run ID. Peak is maximum process RSS in MiB. Wall times here include interpreter startup, unlike the internal runner table.

| # | Job | Run ID and interpretation | Recorder UUID | Wall s | Peak MiB |
|---:|---|---|---|---:|---:|
| 1 | theory | [4e653c3fb48a49cfb596edb2646a1604](4e653c3fb48a49cfb596edb2646a1604.md) | same | 0.380 | 16.4 |
| 2 | shared | [298db9f25167482c9f5b5ee3226456ca](298db9f25167482c9f5b5ee3226456ca.md) | same | 14.532 | 189.6 |
| 3 | survey | [c502ea89807a4ffcafa8f91840d3911a](c502ea89807a4ffcafa8f91840d3911a.md) | same | 4.644 | 121.3 |
| 4 | unit | [3a6a460599904b8293201307f04df356](3a6a460599904b8293201307f04df356.md) | same | 8.546 | 596.9 |
| 5 | pilot | [eeecb9c962ae465ba887f3f53efe1db1](eeecb9c962ae465ba887f3f53efe1db1.md) | same | 84.119 | 794.9 |
| 6 | injections | [9df86a27977b45a38850a6df5d552a2b](9df86a27977b45a38850a6df5d552a2b.md) | same | 112.533 | 782.0 |
| 7 | stats-tests | [6c0dfbdde8084de99ddfed24bec7818b](6c0dfbdde8084de99ddfed24bec7818b.md) | same | 8.308 | 597.2 |
| 8 | development | [995532ed056549cca3aee1778eaf819b](995532ed056549cca3aee1778eaf819b.md) | same | 210.300 | 672.2 |
| 9 | locked-tests | [e334b26e12dd4ef98a5796b3c9e91f14](e334b26e12dd4ef98a5796b3c9e91f14.md) | same | 24.415 | 597.3 |
| 10 | diagnostic | [1d41e50c887b4fc5a56ef54b3dd5543d](1d41e50c887b4fc5a56ef54b3dd5543d.md) | same | 211.796 | 673.6 |
| 11 | baseline/official | [20261217T074635Z-d2ccdca6da1d428f8a8d5a83d82e8677](20261217T074635Z-d2ccdca6da1d428f8a8d5a83d82e8677.md) | 62bd0c71c5e94d67bc1adc0d75163e84 | 12.021 | 188.0 |
| 12 | a1/nominal | [20261217T074651Z-13b0fe35d1814638ba3de4a450796359](20261217T074651Z-13b0fe35d1814638ba3de4a450796359.md) | 1c21ae62b879467a8a9afed329dbc092 | 9.828 | 188.3 |
| 13 | a1/affine | [20261217T074704Z-9bde92a2b3d948db91785415e869ca2c](20261217T074704Z-9bde92a2b3d948db91785415e869ca2c.md) | f0afe7d0e93c4b1ea0c579a396b10f4f | 12.567 | 187.0 |
| 14 | a1/shrink | [20261217T074723Z-a9c1a8ac9355461d8de3b8b461e1e151](20261217T074723Z-a9c1a8ac9355461d8de3b8b461e1e151.md) | 3c146129d58a464dba999758b5e7e23e | 13.215 | 188.6 |
| 15 | a1/offset | [20261217T074740Z-802feba5060448fd9d8e517fa8f87ac9](20261217T074740Z-802feba5060448fd9d8e517fa8f87ac9.md) | 79b26a6c6d06494db3f368857db44ef7 | 12.441 | 182.4 |
| 16 | a1/scale | [20261217T074756Z-ee6c741c2b0d429695df62ad5a46892b](20261217T074756Z-ee6c741c2b0d429695df62ad5a46892b.md) | 4a3499ddf61e43cdac4fd6b317a2bd0d | 11.236 | 184.1 |
| 17 | a1/extension | [20261217T074812Z-385819868b9248abb2ff365b4dd412d4](20261217T074812Z-385819868b9248abb2ff365b4dd412d4.md) | d5f328815a3249a6a8e5f9bf2fd009ce | 19.437 | 188.7 |
| 18 | decision | [2baabc80f02b41d3a7c223f01ed80117](2baabc80f02b41d3a7c223f01ed80117.md) | same | 0.078 | 16.7 |
| 19 | tables | [ecf5ef5ac1e64e24828399d7a53efa4c](ecf5ef5ac1e64e24828399d7a53efa4c.md) | same | 0.065 | 16.6 |
| 20 | figures | [f38b94b07a2941e1a989f8cd4f077dd1](f38b94b07a2941e1a989f8cd4f077dd1.md) | same | 4.087 | 96.5 |
| 21 | vectors | [30cb63cc2421463d877aa93c6fb84fa4](30cb63cc2421463d877aa93c6fb84fa4.md) | same | 4.458 | 95.9 |
| 22 | verify | [d757141faad641f8a45fbe989877b0fc](d757141faad641f8a45fbe989877b0fc.md) | same | 5.205 | 114.1 |

## Reproduction and references

The locked evaluation revision is `80a87873aa6ca800b88007419431369ea309dc4d` for every canonical spec and the diagnostic block. Design-block comparisons at `ada7f7e14877e7bae40707b1f92c5716b900f20f`, injections at `0042cfe524e37d94c32b65369f9b9ca285695ccc` and pilot at `975604d6e18518ed0cb6b448aff00eb033a5ad0b` share the inference code added at `a5c74c730f8201a2f56f167e7732c3c932eaf8d6`. See [the approval and budget](PLAN.md), [numerical design](DESIGN.md), [lock rationale](LOCK.md) and [order and aliases](lock.json).

- Use the provisioned offline Python 3.12.3 with NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. Starter commit `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`, cascade-v1 dataset revision `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, lock SHA-256 `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`. The public theory hash is in the first job note. No installed dependencies were changed.
- For an authorized reproduction in a clean provisioned A1 worktree first run the shell setup below. The chronological ledger links give every exact command, cap, full source revision and SHA-256 manifest. A fresh recorder invocation creates a new UUID. Substitute its output path for the corresponding historical path in dependent commands. Keep the two training blocks separate. The [controls script](../../approaches/a1/controls.py) regenerates all references and the 33-scale audit from theory alone. The [training script](../../approaches/a1/train.py) uses only `training(i)` for measurements. No stored arrays are needed at inference.
- For a lead replay, the runner command is `.venv/bin/python -m evaluation.run tune <spec>` in the recorded order. Do not take additional tuning looks as part of this assignment. The [aggregate audit](audit.py) reads each canonical plan and record and the locked diagnostic summary, without touching prediction rows. The canonical evaluator validates prediction digests. Every run folder stays local. To redraw the figures without any new model evaluation, point the versioned plotter at the reviewed JSON.

```bash
source env.sh
taskset -pc 0,12 $$
export TMPDIR="$PWD/scratch"
.venv/bin/python notes/a1/figures.py results/curated/a1 scratch/a1-redraw
```

[The pinned challenge](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d) provides the mirrored IPT loader, public forward model, official matcher and scoring implementation. [The dataset revision](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc) and the [assignment bibliography](GOAL.md#9-scientific-and-technical-references) give provenance and physical context. The new figures and tables are original aggregate analyses. The offline mirror had no IPT-specific redistribution notice alongside the grid files. No external figure, spectrum, theory table, row-level output or real-device panel is redistributed. Public release and any separate rights review remain with the lead.
