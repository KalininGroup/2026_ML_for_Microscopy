# When can an AFM repeat a heated scan?

[Optional eight-page supplement](supplement.pdf) · [LaTeX](supplement.tex) · [Twin and 12B evidence](evidence.json) · [13B, 14B and measured comparisons](comparisons.json) · [14C transfer](transfer.json) · [15T and 16C comparisons](clocks-restarts.json) · [17P and 18N comparisons](noisy-restarters.json) · [19S and 19C comparisons](reporting.json) · [Numerical and PDF checks](verify.py)

Separate optional methods and evidence for Microscopy Hackathon 3, Challenge 2.10. The two-page article stands on its own.

**Restart versus reference checks.** Study 18N reduced the modeled mean restart wait by 3.930 s at ±1 mK against the strongest combined physical controls. The time gain missed its target with 3 mK structured error. A separate marker experiment found that acting in time depended on the response delay. Giving up four extra seconds of specimen integration for longer pauses brought no clear benefit.

[S1 · Thermal histories and measurements](supplement.pdf#page=1) · [S2 · Exact readings](supplement.pdf#page=2) · [S3 · Bounded error](supplement.pdf#page=3) · [S4 · Sampling order](supplement.pdf#page=4) · [S5 · Timing limits](supplement.pdf#page=5) · [S6 · Detector transfer](supplement.pdf#page=6) · [S7 · Response and pauses](supplement.pdf#page=7) · [S8 · Reporting](supplement.pdf#page=8)

**Reporting decision.** The 19S eastern pair passed the original timing comparison. On a fresh panel the stronger 19C controller used the heating record and the reduced reports no longer met the target. Keep the signed rate and amplitude checks when the full trace is available. Adding the joint calculation advanced only two of 512 primary decisions.

## Offline rebuild

Use an existing TeX Live installation with pdfLaTeX, NewTX, TikZ, microtype, titlesec, booktabs and caption. The optional checker uses Python 3.10 or newer and Poppler’s `pdftotext`.

```sh
shasum -a 256 -c SHA256SUMS
sh build.sh
python3 -IBS verify.py
```

The checker independently computes path information, timing, binomial limits and counts using the included aggregates. It compares them to the printed results. Rebuilding paired bootstrap samples or checking the per-history mechanics witnesses independently requires individual records. The verifier checks the included aggregates and recorded support counts. Neither command accesses a network, runs a trial or controls equipment.

## S1 · Thermal histories and measured approaches

Both histories use a single synthetic mount, with 40 heat capacities coupled by fixed conductances. The signed expansion model converts temperature contrasts to displacement. These uninterrupted 96–256 s rasters use a separate clock from the warning studies.

**Separate measured forecast.** Janik Schaude and Tino Hausotte, [Zenodo 7318734, version 1](https://doi.org/10.5281/zenodo.7318734), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [measurement paper](https://doi.org/10.1007/s41871-022-00143-9). We extracted stage heights by local linear fits at 12,000 and 3,600 AFM counts. Their median difference in ten setup curves was added to the early crossing in the next 40 curves from this one session.

| Forecast | Current readings | Mean absolute error | Within 0.5 nm |
|---|---:|---:|---:|
| Median of three preceding offsets | 0 | 1.874 nm | 6/40 |
| Last completed offset | 0 | 1.330 nm | 8/40 |
| Current crossing plus setup median | 450 | 0.184 nm | 38/40 |
| Current crossing plus running median | 450 | 0.168 nm | 40/40 |

Setup beat carry-forward on 39/40 approaches. Its error advantage over the matched running median was −0.0159 nm [−0.0673, +0.0059]. Each of 10,000 circular resamples used eight blocks of five and reselected the lowest-error rival. These within-approach targets have no marker-slip or thermal labels.

## S2 · Study 16C, one subsequent heated scan

**Decision.** Start a 256 s program on a whole-second tick after the previous heating program has finished. An acceptable start keeps the Euclidean difference in XYZ from a cold-start repeat within 1 nm at each of 16,384 matched exposure centers, for this tick and every later tick. The first exposure is at 96.0041015625 s in the new cycle. The comparison keeps the original coordinate origin. It does not cover arbitrary repeated cycling, height error over a sloped surface or a newly zeroed frame.

### What the four-probe observer knows

The holder starts in equilibrium. The completed nonnegative, piecewise-linear heating command is known. Forty thermal eigenvectors and the relative decay rates are calibrated. A single multiplier in [0.95, 1.05] scales all rates. Source strengths and the 18 mechanical coefficients can each vary independently by 5% of their nominal magnitudes. Four carried thermometer filters update once per second. A cold measurement removes fixed additive offsets, including the simulated ±3 mK offset uncertainty. This cannot remove a new time-varying error. The assessment assumes exact readings after that correction.

1. Subtract lag with the known coefficient α using consecutive readings. A simultaneous absolute allowance ε on the baseline-subtracted channel expands to at most ε(1 + α)/(1 − α). Uncertain raw and baseline readings require an allowance for both.
2. Use command amplitude, shutdown slope and elapsed cooling to bound all 40 thermal mode magnitudes. Reconstruct the slowest two, three and four modes separately. Intersect their intervals while bounding the remaining modes through the residual matrix in S2. A nonzero mode changes by a single exponential during cooling. Ratios of current and earlier magnitude intervals constrain the shared rate. The conservative-rate ablation keeps the initial lower endpoint.
3. Project residual heat into six contrasts. These are the corner mean, corner mean minus head, left minus right support, southwest minus northeast, head minus mount, and mount minus corner mean. Sum signed terms before allowing the independent uncertainty on each expansion coefficient. The largest displacement bound over ordered mode prefixes also covers later exposure times by summation by parts. A fast-mode remainder covers terms outside the four reconstructed modes.
4. Use the earlier of this protection and the prior probe-and-command bound, carrying previous bounds forward only while unheated. An empty state or rate interval blocks release. The nominal observer has this earlier fallback by construction. Its quantitative advantage and its gain over the conservative-rate ablation are separate results.

The **mechanics benchmark** gets the true thermal state and rate but must protect all allowed mechanical maps. For a known contrast row g, the worst XYZ norm is ‖ |gA| + |g|E ‖₂ with E = 0.05|A|. Absolute values inside the norm are componentwise. A single fixed map exceeding 1 nm at the preceding tick is enough to exclude every earlier guarantee that includes all later restarts. Choosing different extremal matrices for different exposures does not imply a physically changing device. A rule allowed to take statistical risk, or given independent displacement measurements, faces another problem.

The observer matched the benchmark on every exact-reading test history. The numerical audit found an allowed mechanical failure at the preceding tick in all 4,096 cases and all 512 noiseless shift cases. The smallest primary boundary margin exceeded 9.94 × 10⁻⁷ nm. The largest discrepancy propagated from the two thermal state representations was below 9.34 × 10⁻¹³ nm. Outward decimal checks covered the evaluator's supplied modal inputs. The full observer, eigenbasis, thermal integration and physical calibration are outside that guarantee. Equality in the tested cases establishes no universal optimum.

### Waiting, error and cost

| Controller | Mean wait in seconds | Early starts / 4,096 | Valid first repeats per charged hour |
|---|---:|---:|---:|
| Command alone | 325.888 | 0 | 3.706 |
| Prior fixed clock | 414.000 | 18 | 3.383 |
| Earlier four-probe rule | 303.774 | 0 | 3.793 |
| Conservative rate | 295.624 | 0 | 3.826 |
| Four-probe observer | 290.925 | 0 | 3.845 |
| Earlier empirical northeast threshold | 293.209 | 11 | 3.825 |
| Empirical northeast decay history | 288.109 | 17 | 3.840 |
| Hybrid | 288.058 | 24 | 3.834 |
| Evaluator with true mechanics and thermal state | 282.534 | 0 | 3.879 |

The observer saved 12.849 s [12.747, 12.953] versus the fastest of four earlier sufficient rules, 4.700 s [4.620, 4.780] versus the conservative-rate ablation. It beat the latter in 3,880 cases and tied in 216. Zero failures out of 4,096 gives a one-sided exact 95% upper risk limit of 0.0731% in this modeled population. Throughput improved by 0.0520 valid pairs/h [0.0512, 0.0529] versus the earlier sufficient alternatives. The 10,000 paired bootstrap draws reselected the fastest and highest-throughput rivals separately.

Valid first repeats per hour equal 3,600 times their count divided by the total previous heating time, extra wait and 256 s repeat slots, including failed attempts. This calculation omits initial equilibration, commissioning, creating calibration data, live dispatch and recovery for repeated pairs. It measures a simulated first-repeat rate.

The empirical comparison used 512 fitting histories and 2,048 separate calibration histories. For each of twelve scores, take the minimum on every unsafe prefix. Release on a score strictly below the tenth smallest calibration minimum or the observer's release, whichever comes first. The rank controls a 1% early-start target under exchangeability. Its union bound for calibration failure is 0.04372. The hybrid uses the geometric mean of a ridge estimate and the physical observer score. It gained just 0.052 s over the empirical history rule and had seven more early starts. The hybrid superiority test failed.

| Separate shift diagnostic, same 512 irregular histories | Earlier probe and command | Conservative rate | Observer |
|---|---:|---:|---:|
| Exact baseline-corrected readings, mean wait (s) | 361.961 | 354.764 | 350.186 |
| Sinusoidal ±1 mK error, same declared allowance (s) | 365.045 | 365.045 | 365.045 |

The shift panel used irregular ramps, extreme common rates and coherent mechanical changes. Its empirical history and hybrid rules triggered early on 142 and 137 of 512 histories respectively. Only the three protected rules received the additional time-varying error test, with the same simultaneous allowance. Their mean waits tied and all three had zero failures. This illustrates one error pattern. The next section tests joint contrasts under new perturbations and on new histories.

The mathematical context includes [output admissibility](https://doi.org/10.1109/9.83532) and [interval observers](https://doi.org/10.1016/j.automatica.2016.07.043). [Marinello et al.](https://doi.org/10.1088/0957-0233/22/9/094016) provide experimental context for why stable local temperatures may coexist with position drift. These sources provide background. Their performance was outside this comparison.

## S3 · Study 18N, shared heat source under bounded reading error

**Which comparison changed?** In 16C the extra 1 mK disturbance removed the observer’s advantage on 512 irregular histories. Study 18N used fresh profiles and asked whether information from earlier lagged readings could reduce the wait. It kept the cold comparison, common coordinate frame, every matched exposure and every later restart requirement. The 1 nm tolerance and the 256 s repeat remained fixed.

| Label in the supplement | Evidence key | What determines release |
|---|---|---|
| Earlier four-probe observer | `observer16` | 16C rule with the earlier probe and command fallback |
| Combined controls | `union_control` | Earliest release of that observer, the signed command forecast and its thermometer-screened form |
| Lagged-reading rule | `shared_lag` | New joint contrasts with the inherited probe fallback |
| Revised rule | `combined` | Earlier of the combined controls and the lagged-reading rule |

All policies see the same known heating command and the four released temperature channels. A contradiction in any protected branch blocks current and later release. On consistent inputs, taking the earlier supported decision protects the same tolerance. The registered test required no premature or missing starts, no bound violation, and paired lower endpoints above 2 s saved and zero additional valid first repeats per hour against the combined controls.

### Why the time history helps

With a known carried filter, subtracting αʷ times the reading at the end of the prior program cancels the residual filter state. This avoids the division by 1 − α in a one-step inverse. The scheduled contrasts use ages 5, 15, 35, 65, 110, 180 and 280 s as they become available. The probe fallback and forward screening can use every 1 Hz reading. No reduction in measurement count follows.

Assume 36 fixed heater-contact gains, each between 0.95 and 1.05 of its nominal value. For a given common thermal rate multiplier, a terminal mode and the lagged contrasts depend linearly on that same gain vector. For d = c − Bᵀh the scalar remainder after applying h to the contrasts is dᵀs − hᵀη. Bounding it about dᵀ1 gives 0.05‖d‖₁ + |h|ᵀε. Applying the gain error bound to the difference preserves cancellation across times. If the same contact could change its gain independently at each time, this cancellation would be unsupported.

The calculation uses one weight vector per rate interval, with bounds for interior interpolation error. It keeps all compatible rates and propagates the resulting mode ranges through the mechanical envelope on S2. The independent forward control bounds future motion from the known heating history, with an optional check against measured temperatures. Its future model times contain no future sensor data. The derivation assumes the specified passive network, nonnegative heating, known lag and constant common rate multiplier. Numerical margins do not constitute end-to-end machine verification.

The error allowance must cover the entire baseline-subtracted trace at once. Independent possible errors of ±1 mK on both a later reading and the cold baseline may require a 2 mK allowance on their difference. A standard deviation is insufficient for this purpose. Hardware operation would require independent checks of these assumptions and the time needed to measure and dispatch.

### Matched results

| Heating histories and imposed readout error | N | Combined controls (s) | Lagged rule (s) | Revised rule (s) | Saved vs controls (s), 95% interval |
|---|---:|---:|---:|---:|---:|
| Standard, ±1 mK sinusoid | 1,024 | 304.206 | 300.283 | 300.276 | 3.930 [3.790, 4.078] |
| Same histories, ±3 mK structured | 1,024 | 304.498 | 304.324 | 303.385 | 1.113 [1.015, 1.214] |
| Irregular, ±1 mK sinusoid | 512 | 360.738 | 355.098 | 355.098 | 5.641 [5.445, 5.850] |
| Same histories, fixed +1 mK | 512 | 365.094 | 356.494 | 356.494 | 8.600 [8.160, 9.037] |
| Same histories, fixed −1 mK | 512 | 360.184 | 354.293 | 354.293 | 5.891 [5.717, 6.064] |

The two sets of histories are disjoint and separate from Study 16C. Perturbations on the same set are paired. For each condition, 10,000 paired bootstrap samples resampled complete histories. The 3 mK condition changed both amplitude and shape, so it cannot identify a universal noise boundary. The irregular histories also changed heater ramps, clock factors and mechanical loads.

On the primary panel the combined controls waited 13.952 s above the evaluator-only mechanics benchmark. The revised rule recovered 28.2% of that gap, leaving 10.022 s. Against the earlier 16C observer it saved 6.185 s [5.934, 6.444], recovering 38.2% of that larger gap. Neither comparison establishes optimality. The revised and lagged rules differed on only four histories and by seven seconds total. With 3 mK structured error, the other controls supplied earlier decisions on 271 histories.

The primary charge for the revised rule was 963,980 s including the previous programs and repeat slots. The modeled rate rose from 3.8082 to 3.8241 valid first repeats per hour. The extra 0.01590 [0.01523, 0.01661] represents about 0.42%. Zero observed failures on 1,024 histories gives a one-sided 95% upper limit of 0.292% under the simulation assumptions.

**Failure controls.** The old empirical decay rule crossed early on 304/1,024. Waiting two extra seconds still left 210 failures. Supplying its upper temperature envelope left 56. On the irregular histories, a +1 mK residual offset let the raw rule release 1.277 s sooner than the revised rule without failure. Switching to −1 mK produced 256 failures on the same 512 histories. The revised rule had zero failures under either sign. The offset is applied after subtracting the baseline.

The independent review reconstructed all five panel decisions, 40 contrasts, the paired bootstrap intervals, and mechanical support checks at 28,672 protected releases. The smallest recorded clearance relative to the stored bound was 0.0103 nm. It did not rerun the entire online inverse. The included checker uses aggregate summaries and recorded review results only.

## S4 · Sample ordering and added time

Read the even local marker rows out and the odd rows back. [Huo et al. (2025)](https://doi.org/10.1364/OE.564495) used the same order in optical profilometry. In the modeled path, an 89.6 nm hop takes 0.773 ms at 0.6 m/s², below the 450 µm/s speed cap. Settling and integration take 1.5 ms, leaving 1.889 ms within each 4.162 ms slot.

All four placements cost 2 s per visit. They equalize marker integration, position counts, departures, releases and specimen trace time. The projected spreads assume a known marker profile, free plane and independent height errors.

| Spacing | Delay placement | Projected spread in s², 496 sites | 465 sites |
|---|---|---:|---:|
| Wait at end | After the last reading | 174.62 | 143.71 |
| Uniform | 2 s divided by n − 1 | 678.16 | 595.47 |
| Capped | 10 ms each over 200 central intervals | 1,012.71 | 889.15 |
| Single pause | 2 s after reading 248 | 1,170.76 | 1,054.65 |

The capped path adds 10 ms to intervals ending at zero-based indices 148–347 and 133–332 on the respective visits. The largest interval is below 14.163 ms. A free height jump after a single pause removes all the added time spread once that offset is projected out. The main comparison assumes no such jumps and motion continuing through waits.

## S5 · Timing and an ideal weak-signal bound

The 8 s survey precedes the 264 s heating clock. A warm visit starts at 80 s. The later 961 marker readings require 4 s plus 4 s travel and settling per visit. All 128 specimen rows include 0.1375 s of flyback. Every attempted scan costs 272 s including failures.

| Schedule | Departure after complete rows | Trace time | Last issue | Wall time left at first response row |
|---|---|---:|---:|---:|
| 12B | 61 and 119 | 138.4 s | 255.1 s | 5.952 s |
| 13B | 62 and 108, first changes to 49 for a 144 s announcement | 138.4 s | 241.1 s | 20.577 s |
| 14B | 62 and 107, first changes to 50 for a 144 s announcement | 134.4 s | 241.1 s | 20.046 s |

The first threshold crossing must follow an affected reading within 84 s, including 0.10 s of analysis. Studies 13B and 14B also require at least 20 s until the final exposure from the first full row starting 2 s or more after issue. In 14B the last response leaves only 17.85 s of trace. The 46 ms surplus measures the margin over the required 20 s window after row alignment. A physical intervention would need separate testing.

**Weak reset bound for two visits without added waits.** Fix the contiguous 496/465 split, a 0.06 nm/s centered slope on each affected patch and one equiprobable sign. Grant an ideal detector the profile, thermal trajectory and onset, withholding only the sign and independent Gaussian errors of SD 0.25 nm. Under quiet conditions an alarm in any given onset window is a subset of any alarm in the scan. Thus the ideal detector can be given the entire 2% clean risk at each hypothetical onset separately.

For n readings at spacing δ, centered time energy is Q₀ = δ²n(n² − 1)/12. The combined separation is d = 0.06√(ΣQ₀)/0.25 over eligible visits. With standardized score Z, the likelihood ratio exp(−d²/2) cosh(dZ) increases with |Z|. The best two-sided test has power Φ(d − c) + Φ(−d − c) at c = Φ⁻¹(0.99), where Φ is the standard normal distribution function. A start without an eligible visit earns zero.

The number of eligible integer starts is at most 84 − ceil(3 + (n − 1/2)δ), using the release delay and charging analysis. For the two patch sizes this gives 78 and 79. Filling those sets forces at least 20 overlaps. Separate coverage is preferable since the sum of single-visit powers exceeds the two-visit power. The upper bound is approximately (58 × 0.8049 + 59 × 0.7140 + 20 × 0.9759)/137 = **79.1%**. This bound assumes an actual 2% clean risk on this fixed clock. A calibration target alone cannot guarantee it. Continuous ramps, altered spacing and other sensing channels change the experiment.

### Which comparisons survived?

Study 12B used 224 fitting, 640 quiet calibration and 400 test holders. Each of 352 strategies had to exceed the 629th smallest calibration maximum. The archive names the earlier Bayesian rule `weak_tilt` and the tilt-adjusted residual `unmodeled`. Counts are per 400 holders.

| 12B rule | Reversing | Persistent | Slow reset | Quiet false alerts | Lagged false alerts |
|---|---:|---:|---:|---:|---:|
| Earlier model, fixed threshold | 168 | 168 | 0 | 0 | 0 |
| Earlier model, recalibrated | 342 | 342 | 156 | 8 | 21 |
| Tilt-adjusted residual | 119 | 117 | 13 | 5 | 5 |
| Rate minus between-visit slope | 149 | 149 | 31 | 9 | 11 |
| Conditional prediction error | 325 | 325 | 134 | 7 | 12 |
| Bayesian, unknown onset | 358 | 358 | 162 | 8 | 15 |
| Same rule, two folded visits | 359 | 359 | 155 | 6 | 12 |
| Same rule, three out-and-back visits | 250 | 270 | 60 | 14 | 23 |

The 4.00 point gain over the recalibrated earlier rule [1.75, 6.50] missed the ±3 point equivalence criterion. Favorable rival cutoffs cut the gains over the other visit counts from 27 and 22 points to 7.25 and 6.25. The confirmation failed.

Study 13B used 176 fitting and 640 calibration holders, then 512 assessment holders. The largest of six 317th-smallest calibration maxima set the cutoff. On the lagged ramp, the net eight gains versus fixed 62/108 occurred among 382 holders with identical schedules but different cutoffs. The result cannot isolate timing.

## S6 · Study 14B

Eight schedules and 39 scores used only released data. All four primary conditions share the same 576 simulated holders. The slow reset affects complete visits only. The continuous ramp accumulates immediately from onset.

### Same measurements, different rules

The thermal profile (`fusion`) compares the best supported thermal fit with and without the latest rate penalty. It profiles over thermal onset and sign and marginalizes other nuisance terms. A lag weight inferred from released residuals adjusts the mean and covariance. The control `fusion_white` omits that step.

Lag is indexed by reading, including across pauses. The simulator mixes 6.5% of the preceding raw height into each reading after the first, plus a signed 0.025 nm directional term. The detector assumes 6% and 0.020 nm. Both use autoregressive noise at coefficient 0.70 with innovation SD 0.045 nm. Relaxation with elapsed time could change the comparison.

These controls are local adaptations using the same simulated observations.

- [Degenhardt, Tutsch and Dai (2021)](https://doi.org/10.1088/1361-6501/abc9f8) registered separate passes offline. In `degenhardt_bayes` a local fit estimates outgoing and return levels under shared tilt. Their difference divided by the fitted time contrast supplies the Bayesian detector’s rate.
- [Piché (2016)](https://doi.org/10.1002/acs.2571) motivates `pair_energy`. Its statistic eᵀS⁻¹e scores a height and rate prediction error vector e against the joint quiet covariance S.
- [Belikov, Shi and Su (2008)](https://doi.org/10.1109/ACC.2008.4586794) estimated lateral velocity. Our vertical observer removes thermal Z and compares the current secant and rate against its previous estimate. The joint rule scores both whitened residuals. The conditional rule scores rate given the secant. Quiet holders set the time constant and covariance.

### Same score, different placements

Action-ready warnings out of 576 using the same detector with separate calibration for each placement.

| Spacing | Reset | Reset with lag | Continuous | Continuous with lag |
|---|---:|---:|---:|---:|
| Wait at end | 267 | 225 | 228 | 193 |
| Uniform | 471 | 458 | 404 | 385 |
| Single pause | 491 | 480 | 434 | 425 |
| Capped | 491 | 484 | 435 | 423 |

Against the best end wait across all 39 scores, the gains in percentage points were 38.89 [34.90, 42.88], 42.19 [38.02, 46.18], 35.94 [31.60, 39.06] and 36.81 [32.12, 40.28]. Each of 10,000 paired bootstrap draws reselected the best rival. Ten holders on each continuous law changed first affected visit between capped spacing and the end wait, accounting for five and four net gains for the same score.

### How the limits were computed

Within each thermal family, 320 calibration holders supplied ordinary, tilted and lagged readings. Take each scan maximum and its 315th smallest value per cell. The largest of the six cutoffs applies at both visits. On independent cases each one-sided 95% upper false-alarm bound must be below 5% and each sensitivity lower bound above 80%. The continuous ramps failed.

The cutoff stress test reserves 1% error over 311 rivals and six quiet cells. The lower cutoff is the 37th largest maximum. Eight bins span the possible range. Within a shared bin each rival gets its most favorable threshold per holder. It succeeds at c when the largest premature score P and largest eligible score H satisfy P ≤ c < H. The conservative bound subtracts a 98% upper limit for reversals from a 98% lower limit for improvements. The smallest bound was 11.03 points across 39 end waits and 7.99 across 195 conventional alternatives including other visit counts. The required gain exceeded ten points. Stronger alternative spacings remain competitive.

### Study 14C · The 14B cutoff did not transfer reliably

Study 14C used 384 fresh simulated holders. Each holder appears across conditions and contributes only once to any given rate. The schedule and score combinations reused their original 14B cutoffs. The capped profile threshold remained 1.4855619804753086. Five schedules retained the 23 direct scores per schedule, a subset of 14B’s 39. The table below fixes the same profile detector across placements. Higher counts are better for affected visits and worse for quiet scans.

| Scenario | Capped | End wait | Uniform | Single pause |
|---|---:|---:|---:|---:|
| Quiet, ordinary readout | 14 | 11 | 11 | 14 |
| Quiet, fixed lag | 19 | 21 | 22 | 13 |
| Quiet, lag relaxing over time | 18 | 21 | 9 | 13 |
| Quiet, 0.05 nm timing bias | 49 | 11 | 29 | 50 |
| Reset, full motion during waits | 304 | 181 | 284 | 298 |
| Reset, half motion during waits | 217 | 181 | 206 | 216 |
| Reset, motion stops during waits | 81 | 181 | 99 | 59 |
| Continuous ramp | 276 | 151 | 261 | 282 |
| Continuous ramp with lag | 270 | 132 | 248 | 273 |

The capped profile had ordinary false warnings in 8/179 late-heating and 6/205 transfer cases. Their one-sided 95% exact upper bounds were 7.92% and 5.69%. Under the fixed lag they were 11/179 and 8/205 with limits of 9.97% and 6.93%. The required upper bound was below 5% in each family. These failures preclude a recommendation even though the observed pooled proportions are below 5%. Do not average this panel with the earlier one to clear a threshold.

For the relaxing readout, the carry and correlation coefficients are multiplied by exp(−Δ/0.010 s), with Δ the extra time between readings. The corresponding maximum family upper risk bound for the capped policy is 8.61%. The hypothetical timing bias accumulates with the fraction of additional waiting time already elapsed, centered at half the imposed range and given a random sign. With no added time between readings the corresponding effect vanishes. An abrupt step after eight rows was tested separately.

When reset motion continued through waits, the capped versus end-wait gain was 32.03 points [27.08, 36.98]. When it stopped during waits the contrast reversed to −26.04 points [−30.99, −21.09]. These are paired 95% intervals from 10,000 holder resamples for the same detector. They describe single contrasts. The response-time sensitivity also matters. Allowing 3 s to respond instead of 2 s reduced the 304 timely reset warnings to 150. No new winner was selected in this stress panel.

**How close did any control come?** Clearing a one-sided 95% sensitivity lower limit of 80% requires at least 321 of 384. Across all 115 frozen policies and 11 positive conditions the highest count was 320, on the single-pause Bayesian rule with a lagged reset. This is a descriptive maximum over repeated comparisons. No policy cleared the sensitivity criterion in any condition.

**Timing diagnostics differ.** Study 14B’s 76.83 ms includes an averaged batch term. Study 14C’s peak for the capped clock was 185.33 ms against a 100 ms limit, timed for one path and perturbation across the survey processing, warm visit, both in-scan visits and 23 direct scores. The two diagnostics answer different timing questions. The recorded 14C alert counts use the prescribed 100 ms allowance, with the computation overrun checked separately. Neither runtime predicts single-alert latency on an instrument.

## S7 · Study 15T, how quickly can the operator act?

The registered comparison used five seconds for the operator to respond after issue. Every rule paid the same 272 s, four channels, 19,267 sites, 134.4 s specimen trace and 0.10 s processing allowance. The first alert had to follow affected measurements and occur within 84 s of the hidden onset. The first full row after response needed at least 20 s of elapsed time remaining before the last specimen exposure.

The first interruption followed 62 specimen rows, changing to 50 only when the heater announcement was 144 s. For the second interruption after r rows, the return ends at 112 + 19r/16 seconds. Add 1 s, round up and add 0.10 s to obtain the issue time. The last eligible full row starts at 243.8125 s. For row 105, the issue at 238.1 s therefore permits up to 5.7125 s of response. At five seconds, 0.7125 s remains before missing the row. From that row's start, only 0.0459 s exceeds the requested 20 s of wall time.

| Second interruption and detector | Response allowance | Reset | Reset with lag | Ramp | Ramp with lag |
|---|---:|---:|---:|---:|---:|
| Row 107, profile | 2 s | 402 | 391 | 362 | 331 |
| Row 107, profile | 5 s | 157 | 155 | 146 | 139 |
| Row 107, best of 39 | 5 s | 205 | 206 | 160 | 161 |
| Row 105, profile | 5 s | 399 | 384 | 367 | 344 |
| Row 105, profile | 6 s | 160 | 155 | 146 | 140 |
| Row 104, profile | 5 or 6 s | 395 | 382 | 363 | 345 |
| Row 105, one pause with profile | 5 s | 409 | 405 | 379 | 365 |
| Row 105, one pause with best of 39 | 5 s | 421 | 419 | 379 | 365 |

The four columns are matched conditions on the same 512 new simulated holders at 0.06 nm/s. Calibration used 176 fitting holders and 512 independent quiet holders per thermal family. Each policy needed to exceed the maximum of the 505th smallest scan maxima across ten cells, crossing the two families with baseline, tilt, lag, 0.02 nm wait bias and bias with lag. The 234 combinations had separate cutoffs. First-visit scores agreed across capped schedules but thresholds could change the decision.

The closest row-107 control was Bayesian in each law. The lowest conservative lower gain was 27.23 points at calibrated thresholds and 20.68 with a favorable threshold allowance. Both passed the ten-point margin. The alarm screen passed in all ten quiet cells. Sensitivity still fell short of 80%. A single pause at row 105 had higher counts in every law without an extra restart penalty. Moving the capped visit to row 104 preserved a second chance after a six-second response, at the cost of missing additional late reset onsets. All non-five-second results rescore the same alerts. The test measured available time, with no automatic correction, successful intervention or hardware validation.

### Study 17P · Longer pauses did not justify their cost

On 512 new simulated holders, the four-second central pause after row count 103 was compared with 78 two-second alternatives at row count 104. A six-second response was required. Total wall time remained 272 s. The longer pauses reduced specimen trace from 134.4 to 130.4 s.

| Motion at 0.06 nm/s | Four-second rule | Strongest two-second rival | Gain in points, 95% paired interval |
|---|---:|---:|---:|
| Reset | 397 | 405 | −1.56 [−4.30, +0.98] |
| Reset with lag | 395 | 407 | −2.34 [−5.27, +0.39] |
| Ramp | 361 | 354 | +1.37 [−0.59, +3.32] |
| Ramp with lag | 357 | 347 | +1.95 [−0.39, +4.10] |

The same 512 holders supply all four comparisons. Every interval includes zero and excludes the requested ten-point improvement. With motion interrupted during the inserted wait, the four-second rule detected only 7/512 reset faults. This is a separate diagnostic. No measured image-quality change or hardware benefit was established.

## S8 · How much thermometer data should reach the controller?

The restart criterion stays at 1 nm across the next raster and all later whole-second waits. All four thermometer filters keep updating at 1 Hz. The experiments count reported scalar values and elapsed time. They establish no reduction in installed sensors, power, dose or laboratory cost.

### Which reports were available?

- **Cooling schedule.** Each selected probe sends its cold baseline and the readings at shutdown and 5, 15, 35, 65, 110, 180 and 280 seconds afterward, only up to release. Northeast alone can report at most nine values, the two eastern probes at most 18. On the primary 19S panel the eastern pair saved 12.219 s [11.588, 12.852] against the simpler gain check using the same channels and reporting schedule.
- **Split schedule in 19C.** Let P be the last heater maximum and H the final program tick. Use the baseline and eight epochs P/4, P/2, 3P/4, P, (P+H)/2, H, H+15 and H+64. Epochs are rounded to integer seconds with ties to even. The schedule requires a known program or local buffering. The thermometer operator has access only to the selected channels at the reported times.
- **Full record.** In 19S each of four probes reported one cold baseline and all cooling ticks, including shutdown. This gives 4(w+2) scalar values at wait w. In 19C heating history was also available, so the count was 4(1+H+w), with the cold tick counted once. The 19S reference takes the earliest valid release among all 15 nonempty channel sets, their simple controls, the previous 18N method and the signed command rule. The 19C reference can choose the earliest of the full-history policy and all its reduced-report alternatives. Its primary mean wait was 298.244 s.

### Same eastern cooling schedule, different comparisons

| Study and simulated history | N | Mean extra wait, s | Upper mean, s | P95, s | Delay test |
|---|---:|---:|---:|---:|---|
| 19S regular 1 mK | 512 | 0.541 | 0.613 | 2 | Pass |
| 19S regular 3 mK | 512 | 2.268 | 2.516 | 8 | Fail |
| 19S irregular 1 mK | 256 | 1.453 | 1.535 | 2 | Pass |
| 19C regular 1 mK | 512 | 4.531 | 4.695 | 8 | Fail |
| 19C regular 3 mK | 512 | 8.248 | 8.658 | 16 | Fail |
| 19C irregular 1 mK | 256 | 3.195 | 3.422 | 7 | Fail |
| 19C irregular 3 mK | 256 | 6.754 | 7.566 | 18 | Fail |

The regular 1 mK condition was primary in both studies. Each study drew 512 fresh regular and 256 fresh irregular instrument histories. Multiple error waveforms on the same histories are paired stress checks. The irregular 3 mK case used coherent positive drift. Do not pool those presentations. The 19S northeast-only proposal also passed on regular 1 mK but missed on irregular 1 mK, with 2.008 s mean extra wait, 2.172 s upper and P95 of 4 s.

Require zero early or missing starts, no contradictions, no violations of the mechanical check, a 97.5th percentile of the paired bootstrap mean deficit strictly below 2 s and a nearest-rank P95 of individual deficits at most 5 s. Each panel used 10,000 paired whole-history resamples. In the archived 19C file the contrast is seconds saved by candidate versus reference. To report delay, reverse the sign of the mean and use the negative of the **lower** saved-time endpoint as the upper delay endpoint. None of the four sparse schedules met both delay criteria on any 19C panel.

### Why retain the simple physical controls?

The controller contrasts a reading with the reading at the last heater maximum on the same probe. Nonnegative weights proportional to the two nominal rises keep the sum of their magnitudes at most one. The implementation floors the denominator for negligible rises. It bounds the signed difference of response rows before applying the source-gain uncertainty and interpolation allowances. This discards incompatible thermal rates without dividing by a noisy measurement. The first thermal mode has one sign. Its source amplitude is a weighted average of the fixed contact gains. Individual readings constrain its upper endpoint while the faster modes and mechanical errors remain bounded.

The simple signed rate and amplitude rule (`single`) took 298.266 s on average. The earliest protected release across 18N and the simple rules (`control`) averaged 298.252 s, saving 4.141 s [3.963, 4.311] over 18N on the same panel. The earlier four-channel 18N rule had averaged 302.393 s here. The joint source and clock fit (`direct`) took 305.479 s with its own fallback. Linear programming proposes weights. The model must independently enclose each resulting contrast. Adding the joint fit (`complete`) saved 0.0039 s [0, 0.0098] over `control`. This advanced two starts by one second each and tied 510. The lower endpoints for wait saved and valid repeats per hour were both zero. The test required more than 2 s and a positive rate increase, respectively.

No simulated release failed the physical check. The comparison does not prove universal optimality. A separate witness search found stronger lower limits on 88 of the first 96 irregular 3 mK histories only. It removed 98 s of an original 786 s gap in that subset, leaving 688 s unexplained. A failed witness search cannot establish that no earlier release was possible. The scores depend on the bounded-error and fixed-calibration assumptions on S2–S3.

## Provenance

The JSON files hold aggregate extracts and fingerprints. Each digest below identifies a separate completion manifest. The released 15T and 16C summaries and reviewer counts are in [clocks-restarts.json](clocks-restarts.json). Studies 17P and 18N use [noisy-restarters.json](noisy-restarters.json). The 19S and 19C panels, contrasts and signed summary fingerprints are in [reporting.json](reporting.json). Public-information rules never receive the reference thermal states or evaluator-only release times.

| Evidence | SHA-256 of the original completion manifest |
|---|---|
| Study 12B | `95304079dbd32f10f09393d4070008c3d59e5cc77c239ee0f0fc41bd1c7ed0e2` |
| Study 13B | `f4b41dfb4e7c6e4dd7c947162dbf62ec54137e3998b1cef9f442cb4ae5410957` |
| Study 14B | `f2d3d99086e42c60e4ddc19dea1f61e0fd4d5f55646eaf3645dd2a989e49bde5` |
| Study 14C | `7a4b62ac25e3101e8c4c23738d9b6b22d8bc7ec488d5f6de4f21d8e6c3e771e8` |
| Study 15T | `16fe5524154c6f71db326aa1bed608ce0b2d29a5284c57606b139f0b1d718932` |
| Study 16C | `46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257` |
| Study 17P | `aacb55d709f1c45ea22f106a4fb452ebfb35975316798304e7c7b8e0bc4633f7` |
| Study 18N | `c1fca621715eaf16a1981bcb01f0f66de287d04300b4775259c3943f1973ceeb` |
| Study 19S | `b1af58f45b69f1344af8f35356b2373f87c2f0c967e970c154059e82b4b8d394` |
| Study 19C | `36ab762afb48f955884c65e25043c1a264d1029c3298507918da84e93a5ec12c` |
| Measured replay | `b292fceb3e2475a4ba2c7ad4e8d7ec7a64fb0f737f066b93546e035eb0fc94ee` |

The 14C chronology audit checked 115 transferred thresholds and 8,656 unaffected score prefixes. The completion digests in its independent receipt match the 14B and 14C fingerprints above. All results are conditional on their calibration and simulator assumptions.

The 14B audit initially expected 21 rows from the preceding seven-law comparison. Its checker was corrected to use 18 rows for six positive laws and three reporting strata. Trial code, thresholds and outcomes stayed fixed. The audit then reconciled all 312 cutoffs, 1,866 nominal pairs, 9,952 bin tests and 54 group comparisons.
