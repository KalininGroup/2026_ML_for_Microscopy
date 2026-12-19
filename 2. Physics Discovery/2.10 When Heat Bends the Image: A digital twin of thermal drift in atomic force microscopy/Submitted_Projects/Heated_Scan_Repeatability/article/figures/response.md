# Independent review · Five seconds to act

**The timing change passed its relative test against the previous clock.** Moving the second marker interruption from row 107 to row 105 gained 34.8–40.4 percentage points of actionable warnings in simulation when the operator needed five seconds to respond. Every method used 272 seconds, 19,267 measured addresses, four thermometers and 134.4 seconds of specimen trace. No physical intervention was tested.

The full operating criterion failed. Sensitivity ranged from 67.2% to 77.9%, below the required 80%. The study did not establish row 105 as the best schedule, or the nominated thermal profile as the best estimator.

## Primary comparison on 512 fresh simulated holders

Each row uses the same paired holders. All four motion laws have speed magnitude 0.06 nm/s. The leading row-107 rival in each nominal comparison was the Bayesian detector, selected from 39 scores.

| Disturbance | Row 105 | Best row 107 | Gain in points [95% paired bootstrap] | Worst conservative lower bound with favorable rival cutoffs |
|---|---:|---:|---:|---:|
| Contact-specific | 399 | 205 | +37.89 [32.42, 43.16] | +23.49 |
| Contact-specific with lag | 384 | 206 | +34.77 [29.10, 40.23] | +20.68 |
| Continuous ramp | 367 | 160 | +40.43 [35.55, 44.92] | +28.04 |
| Continuous with lag | 344 | 161 | +35.74 [30.86, 40.23] | +24.06 |

The most restrictive exact lower limit across the calibrated row-107 alternatives was +27.23 points. With the favorable cutoff envelope this fell to +20.68 points, still above the ten-point requirement. Alternative spacing on the same clock and row 104 remained competitive. A single central pause at row 105 returned 421, 419, 379 and 365 successes with its strongest score per law, exceeding the nominee on every law. Those individual rankings are descriptive.

## Why response time changes the result

With the same fusion score, the first-look values matched exactly across rows 104, 105 and 107. Each path had its own calibrated cutoff, which changed up to three first-look crossings per law. The practical effect came primarily from the response deadline.

| Second visit and response | Contact-specific | Contact + lag | Continuous | Continuous + lag |
|---|---:|---:|---:|---:|
| Row 107, 2 seconds | 402 | 391 | 362 | 331 |
| Row 107, 5 seconds | 157 | 155 | 146 | 139 |
| Row 105, 5 seconds | 399 | 384 | 367 | 344 |
| Row 105, 6 seconds | 160 | 155 | 146 | 140 |
| Row 104, 6 seconds | 395 | 382 | 363 | 345 |

At row 107 the second alert can issue at 241.1 s. Adding five seconds and rounding to a complete row leaves only 17.67 s until the last specimen sample. At row 105 the alert can issue at 238.1 s. After five seconds it still leaves 20.046 s, just enough to pass. That clock loses its last usable visit if response exceeds 5.7125 s. The row-104 control permits 6.7125 s. See TIMING.md for the exact arithmetic.

At two seconds, row 105 gained between −7 and +13 detections relative to row 107 under the same score. At five seconds, the old clock forfeited 192–245 otherwise timely detections per law. Moving earlier also has a cost. On 11 of the 512 holders the fault began too late to affect a complete contact under row 105. Those misses stayed in the denominator.

## Risks and scope

All ten quiet-condition limits passed. Total false warnings were 1, 1, 3, 4 and 7 of 512 under nominal, tilt, lag, timing bias, and bias with lag. The largest one-sided 95% upper limit was 3.55%, from four of 255 late-heating holders under combined bias and lag. There were no invalid fits. The largest timing diagnostic was 19.75 ms. Neither the assumed delay to respond nor end-to-end hardware latency was measured.

The review checked the 505th-smallest quiet rank in 2,340 method-condition cells, 96 response comparisons, 932 paired nominal tests, 7,456 active rival bins and 28 group comparisons. It reconstructed all 12 retained predictor fits and verified 196,608 quiet calibration scores and 147,456 saved-path assessment scores. No trial was repeated. See receipt.json, threshold_review.json, comparison.json and audit.log.
