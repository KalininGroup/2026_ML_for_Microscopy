# Study 15 · Can a model of accumulated reference motion improve XYZ prediction?

**Primary decision.** On the fixed 62/108 two-visit clock use `fixed/integrated` at both decisions. The new controller always retains the measured X and Y positions. It considers accumulated movement, bounded returning motion and the previous velocity-only explanations alongside the same signed thermal hypotheses. The warning does not control this primary estimator. Coupling the warning to a switch is secondary. Freeze the sources, measurement rules, priors, thresholds, gates and new seeds before any draw. Preserve all earlier failures.

## Design

Use 320 independent new holders, 160 severe late on the original mount and 160 early on the transfer mount. Use the distinct master and bootstrap seeds in `ops.json`. Keep programme, announcement, thermal trajectory, motion onset, signs, sensor errors, noise and marker geometry paired across each holder's counterfactuals. No previous evaluation array, test-driven tuning or threshold recalibration is permitted.

Retain the 13D laws. The primary panel equally weights continuous 0.12 nm/s ramps and reversing triangular motion, each with and without detector lag. The quiet panel equally weights ordinary quiet, transverse tilt and quiet lag. Include both 0.06 nm/s ramps and the distinct visit-centered persistent disturbance. Report both families and individual laws. Use equal family weights. The holder is the independent unit. A prevalence sensitivity mixes full-speed cases at 1%, 5%, 10%, 25% and 50% with equal parts clean and quiet lag. These are assumptions, not estimates of laboratory prevalence.

Both triangular acquisition paths use a warm marker at 80 s and complementary 16/15-line returns after 62 and 108 complete specimen lines. Conditional changes only the first pause to 49 lines at a public 144 s announcement. Every attempt costs 272 s and 19,267 addresses, including all failures and holds. This covers a 961-point survey, 961 warm readings, 496 and 465 in-scan marker readings, 16,384 planned specimen addresses and all prior travel, release and settling charges. The four lagged temperature channels run concurrently. Neither the operator nor the forecast receives the holder, unknown event, simulated law or truth.

The exclusive thermometer cutoffs are 179 and 241 s. Issue by 179.1 and 241.1 s, then allow two seconds for response. Forecast the next 20 wall seconds from zero-based rows 65 and 111 at 181.283266 and 243.281250 s. Score 2,107 actual exposure centers per question. Freeze future temperatures at the most recent available value. Independently compute the original 13B Bayesian warning on each released prefix, using the strictly greater-than cutoffs 1.5914525133804835 for conditional and 1.8190108709631787 for fixed. No future validity flags. Account for contemporaneous detector cost on branches using it. Preserve the 100 ms software deadline and all validity flags.

## Comparisons

Keep all 12 unchanged 13D controls on each clock. These include always using the rates, positions alone, model averaging, robust filtering, the previous slip model, fixed marker subsets, both warning-driven methods and both matching delayed methods. Add three controls on each clock. `xy_only` retains warm XYZ and rate, then X and Y only. `broad_z` permits an independent large height and speed error at each return. `uncoupled` keeps the new component weights and all marginal covariance blocks but zeros only the added displacement–rate cross-block.

The primary comparison reselects the highest-yield policy among **30 controls**, the 24 unchanged opponents and six new controls. Report separately the 15 fixed-clock controls, 12 fixed originals, all 24 originals, and each direct fixed control. Exclude every version of integrated, alert_integrated and terminal_integrated from these pools. Compare the two integrated clocks separately. No switching to the strongest experimental arm after assessment.

The secondary `fixed/alert_integrated` begins with model_average and switches to integrated at the first warning. The terminal counterpart waits until decision two to use the same alarm history. At decision one it equals model_average. At decision two both warning policies must agree. Compare the secondary policy directly with unconditional integrated and with deferred switching, outside the pooled controls.

## Locked grading and gates

Hash all observations, true trajectories, predictions, clocks and timing before grading. Linearly interpolate the true physical XYZ and hold forecast values at integer ticks. Count a forecast as usable only when valid with axial RMS ≤1 nm and Euclidean XYZ RMS ≤12 nm. Record failed attempts as zero successes. Exclude −1 invalid sentinels only from descriptive raw error summaries. Keep capped losses, both queries' reversals, tail errors and 0.2 and 0.5 nm axial sensitivities.

Sum the two successful windows per holder and multiply by 3,600/272 for good forecasts per paid hour. Use 10,000 paired whole-holder bootstrap resamples, stratified to preserve 160 holders per family, keeping every query, law, clock and policy together. Reselect the best comparator in each draw. Report 2.5th and 97.5th percentiles. A material gain means ≥0.50 good windows/h with lower endpoint strictly positive.

Require all of the following for full-speed advantage.

1. All forecasts and detector reads valid, all charged software calls ≤100 ms. No exclusion of difficult holders.
2. Material full-speed gain versus the strongest of 30. In each full-speed law and in each family's pooled full-speed panel lose at most 0.25/h against the corresponding strongest control.
3. Quiet-panel paired lower endpoint ≥−0.50/h and point losses ≤0.25/h in each quiet law and each family's quiet panel against the strongest of 30.
4. Separately against fixed/model_average and fixed/slip_model, count each quiet holder losing any previously good window, even if the other window improves. Require the one-sided exact 95% binomial upper limit below 5% in each of 12 reference-by-family-by-law cells. Report new extreme failures, defined by invalidity, Z RMS >2 nm or XYZ RMS >24 nm.

For a half-speed extension require the primary result, material half-speed gain and no individual half-speed loss greater than 0.25/h. Attribute an advantage to coupling or to the fixed clock only with the primary result and a material gain in the corresponding direct comparison. The secondary switching claim requires software validity, its own safeguards 2–4, material gains over both unconditional and deferred integrated, and one-sided exact 95% false-warning upper limits below 5% in all six fixed-clock negative cells. Count failed or late detector reads as false warnings there. The independent primary does not use a threshold.

For the stronger simulated-use recommendation require full-speed advantage and ≥80% usable windows on every full-speed law. On windows with an affected marker, also require ≥90% with valid paired Z-command difference RMS ≤0.20 nm and ≥80% meeting that requirement and both absolute forecasts. Match the same quiet lag when applicable, otherwise clean. This is a disturbance proxy on an identical underlying stage. It does not establish actual image fidelity, hardware safety or saved scans. All isolated subgroup rankings and unprotected sensitivities remain descriptive.

One parent-launched, one-use, guarded, nice-19 CPU process on one thread. Cap at 790 core CPU seconds within 1,000 total and 1,500 s wall time. Preserve the active cutoff, 110 GiB storage floor, 25% usage reserve and all inherited machine checks. No retry, external service, spending, hardware operation, upload or publication.
