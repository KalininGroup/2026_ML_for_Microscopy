# PARALLAX × MICRA | Phase 4 control review

## Scope and design

The study used the local EDMORE TEM twin and the unmodified MLM3 evaluator. All seeds 1–60 are reused development data. Development and instrument diagnosis used 1–30, selection used 31–40, and the locked comparison used 41–60. The original five-skill replay at 4–6 used the approved portable raster and the original particle finder. The two vision checksums remained fixed. No generation, paid service, private evaluation scene or physical microscope was used.

The baseline height failure reproduced in task order. At +0.5421 µm the original estimator returned a spurious near-random peak and rejected it. The small residual had left little usable phase contrast at the commanded zero defocus. A controlled fixed-height probe at +0.5722 µm rejected four of four zero-defocus measurements and accepted eight of eight at ±8 µm defocus. The implied errors for the accepted measurements were below 0.038 µm. Changing tilt without changing focus was insufficient. The height correction algorithm therefore changes the information in the image before accepting a new estimate. It does not lower the 12-point confidence gate.

See SOURCE_AUDIT.md for the pre-implementation review, SCIENTIFIC_BACKGROUND.md for equations, assumptions and sources, and FAILURE_ANALYSIS.md for individual diagnoses.

## Algorithms and selection

**Height.** The axis projection replaces the sign of the vector length with the actual axial component. All candidate estimators use actual sine separation, validated pitch, transverse and range gates, a peak-to-background statistic and a distinct runner-up requirement. The existing calibration is specific to this simulator. Differences between the new confidence scale and the original global z-score preclude interpreting their numerical ratio as an improvement.

| Height screen on 4–6 | Clean | Mean calls | Mean s | Worst µm |
|---|---:|---:|---:|---:|
| A, increase tilt only | 2/3 | 3.33 | 2.37 | 0.557 |
| B, robust multi-pair fit | 3/3 | 6.67 | 4.37 | 0.023 |
| C, amplitude-weighted correlation | 3/3 | 3.33 | 2.37 | 0.027 |
| D, defocused start and verification | 3/3 | 4.00 | 2.83 | 0.028 |
| E, phase-based selective retry | 3/3 | 3.33 | 2.40 | 0.025 |
| E2, scale reserve and verification | 3/3 | 4.00 | 2.83 | 0.023 |

These short screens are diagnostic. E2 was selected after the E scale-bias stress failure. It tries ±4 mrad at nominal focus, then ±6 mrad at −8 µm, then ±5 mrad at +8 µm only if needed. A valid small estimate can stop without motion. Verification uses ±18 mrad at −8 µm when the correction is small or the calibration reserve is inadequate. It restores objective defocus and rolls back Z on a failed subsequent measurement. The separate 1–10 and 11–30 development runs and 31–40 selection run yielded 40/40 clean passes. Verification has a cost, particularly for low initial signal. E2 took six acquisitions in the repeated 4–6 boundary case. A three-separation robust fit did not warrant its extra routine acquisitions.

**C2 aperture.** A six-point ascending sweep estimates a background-relative threshold and rejects terminally clipped discs. The chosen estimator uses coordinate medians of separated pairwise slopes. Approaching each intensity from below is retained. The original gain is used with a bounded step and total travel, one retry after recentering at a wider field, and an explicit convergence requirement. Vendor aperture or beam command errors trigger rollback and propagate. There is no autofocus dependency in this task. A failed beam-centering command is not silently bypassed. The mock verifies recovery of initial beam shift and aperture position. The IRLS alternative also passed 6/6 in development with a slightly smaller mean residual, 0.000624 versus 0.000647. That small screen did not establish enough advantage for extra fitting complexity. The median path was tested on 31–40 and passed all ten, with worst residual 0.00140. Varying synthetic response gain by 10% left a predictable first-step error. Re-observation is important. There is no proof of gain invariance.

**Focus.** All planners use the same cropped contrast metric. Fixed budgets 9 and 11 each passed 3/6 on 1–6. The 13-frame and revised 15-frame searches passed 6/6, with worst residuals 18.45 and 3.89 nm. The adaptive planner keeps the seven-point coarse grid and four refinement measurements. It reuses the current minimum, measures ±80 nm and extends one more step on a descending side only. It fits a parabola to the actual, potentially unequal neighbours and rejects unbracketed, flat, duplicate or corrupted samples. It used 13.7 frames on average in selection, passing 10/10 with a worst residual of 8.33 nm. The 13-frame schedule was faster but reached 13.67 nm in the same selection group. A separate quantitative uncertainty interval from a single noisy focus curve was not justified. The adaptive choice prioritizes margin over the last fraction of a second.

## Locked comparison

Each arm ran independently in a fresh twin with the same ascending order. No parameter was changed after locking. The score is the official per-task success rate divided by one plus mean time over 300 seconds. The evaluator uses tenths of a second per trial. It can award credit after an exception. Mean, median, P95 and maximum latency, residuals, summed timed skill seconds, wall times, acquisitions, moves and exceptions are provided for each run in results/candidate_comparison.csv.

| Task and arm | Official | Clean | Calls | Mean s | Mean absolute residual | Worst | Task score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Height original | 20/20 | 18/20 | 3.80 | 2.640 | 0.05774 µm | 0.46339 µm | 0.991277 |
| Height E2 | 20/20 | 20/20 | 3.40 | 2.395 | 0.02809 µm | 0.12857 µm | 0.992080 |
| C2 original | 20/20 | 20/20 | 20.00 | 4.860 | 0.000483 | 0.001414 | 0.984058 |
| C2 median | 20/20 | 20/20 | 12.00 | 3.090 | 0.000658 | 0.001273 | 0.989805 |
| Focus original | 20/20 | 20/20 | 15.00 | 2.765 | 8.30 nm | 39.89 nm | 0.990868 |
| Focus adaptive | 20/20 | 20/20 | 13.85 | 2.680 | 4.50 nm | 7.78 nm | 0.991146 |

The original height checks on 45 and 46 earned credit despite exceptions at 0.1483 and 0.4634 µm. E2 withheld movement on the first after a reliable small estimate and ended the second at 0.0032 µm. Height P95 runtime rose from 2.91 to 3.14 seconds. Its worst trial took 3.8 seconds. Mean C2 error increased by about 0.000175, 1.75% of the allowed tolerance. Its worst case stayed below 13% of that tolerance. Focus median error actually rose from 3.91 to 4.75 nm while the worst error decreased.

### Paired differences

The table reports candidate minus original, with 95% percentile intervals over 10,000 resamples of seed pairs. Residual units are the native units above.

| Task | Mean Δ s [interval] | Mean Δ absolute error [interval] |
|---|---:|---:|
| Height | −0.245 [−0.605, +0.165] | −0.02965 [−0.07757, −0.00351] |
| C2 | −1.770 [−1.805, −1.735] | +0.000175 [+0.000073, +0.000277] |
| Focus | −0.085 [−0.130, −0.040] | −3.80 [−8.72, +0.35] |

The clearest timing change is C2. The height interval includes zero and the focus time difference is small relative to hardware variation. The focus mean-error interval crosses zero. The empirical worst-case comparison is more encouraging than a general claim of improved precision. Pairing controls the seed order, not camera noise or the starting Z after earlier corrections. All intervals are descriptive. The isolated control arms used 585 versus 776 total camera calls and 163.3 versus 205.3 timed skill seconds. These totals are resource accounting only. No overall score is constructed from isolated tasks.

## Actual five-task runs

Each row used a new simulator and all five skills in the challenge order. The combined rows contain exactly the files in integrated_skills/. The aggregate below is the arithmetic mean of the four complete combined scores. It does not substitute isolated scores.

| Group | Focus | Height | C2 | Particles | Raster | Official overall | Clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1–3 | 0.99130 | 0.98977 | 0.98945 | 0.95959 | 0.98135 | 0.982292 | 15/15 |
| 4–6 | 0.99152 | 0.98988 | 0.98901 | 0.95410 | 0.97826 | 0.980553 | 15/15 |
| 7–9 | 0.99184 | 0.98869 | 0.98803 | 0.94093 | 0.97794 | 0.977487 | 15/15 |
| 10–12 | 0.99097 | 0.98977 | 0.98782 | 0.94667 | 0.98007 | 0.979061 | 15/15 |

All 60 checks passed without exceptions. Mean full-run score was 0.979848. The four runs used 402 explicit skill camera calls and 375.0 seconds of summed timed skill execution. Elapsed evaluation time was 411.4 seconds, excluding twin startup and shutdown. Peak absolute errors were 0.06688 µm, 0.001411 aperture units and 5.94 nm. Raster error never exceeded 3.02%. Particle detection was closest to failing on seed 10. Of 150 reference particles, 66 matched 69 detections. F1 was 0.60274 against the 0.60 cutoff. The vision code was not changed.

### Single replacements and execution history

| Five-skill session on 4–6 | Score | Clean | Height outcome on 6 |
|---|---:|---:|---|
| Original controls | 0.915983 | 14/15 | Exception at +0.5421 µm |
| E2 only | 0.979692 | 15/15 | +0.5390 → +0.0100 µm |
| Shorter C2 only | 0.916013 | 14/15 | Exception at +0.5432 µm |
| Adaptive focus only | 0.915304 | 14/15 | Exception at +0.5457 µm |
| All three | 0.980553 | 15/15 | +0.5429 → +0.0109 µm |

The combined run rejected the initial peak (7.11, runner-up ratio 1.019). Its second pair, −8 µm objective offset at nominal ±6 mrad, produced a peak score of 389.48 and shift of (+0.181, −1.911) pixels. The controller moved −531.9 nm. A third pair estimated a remaining correction of −3.3 nm, below the uncertainty-aware stopping bound. The grader measured +10.94 nm. This is evidence for resolving the original failure under its observed conditions.

A control change can affect subsequent images. The original raster reference totals were 222, 249 and 256. With E2 alone they changed to 233, 222 and 230. With all three they were 233, 222 and 231. The aperture-only and focus-only replacements retained the original totals. A change in final Z changes the frame through lateral coupling. Other contributors include drift, tilt-command history and the sequence of simulator random draws. The swaps establish an association with the height intervention and do not isolate a single source of the later frame changes. No vision task failed in these runs. See results/state_comparison.csv.

## Rejected experiments and diagnostics

All short-screen implementations, locked releases, source hashes, failed or credited calls, raw outputs, logs and synthetic fixtures remain available. There are 49 captured evaluation sessions with 492 grader records, including 23 invalid observer attempts retained for audit. The 12 contrast-probe pairs are additional measurements, not scored trials. One of 34 single-observation stress probes deliberately exposed an unacceptable calibration bias. E2 addressed it in the separate closed-loop mock grid. The diagnostic module classifies observations without changing skills or invoking a model. See DECISION.md for the release choice and LIMITATIONS.md for the constraints on interpretation.
