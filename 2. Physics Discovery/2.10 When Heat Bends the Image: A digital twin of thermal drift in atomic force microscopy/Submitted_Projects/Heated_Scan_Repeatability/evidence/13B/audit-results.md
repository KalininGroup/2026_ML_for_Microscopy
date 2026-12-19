# Study 13B · Independent statistical audit

**The calculation passed review. The nominated detector did not meet the joint operating requirement.** It kept false warnings low in all six negative cells. It warned in time on 81.6–82.4% of the 512 simulated holders under each primary disturbance. Each one-sided 95% sensitivity lower bound fell below the required 80%. No registered group-level claim of superiority passed.

## Operational results

An alert needed an affected reading, a first crossing within 84 s of onset after charging 0.1 s of computation, and at least 20 s before the final specimen exposure at the next complete row after a two-second response. Every holder stayed in the denominator, including missed and premature alarms.

| Co-primary condition | Action-ready / 512 | Observed rate | Exact lower limit | Median delay on successes | Issued at last visit |
|---|---:|---:|---:|---:|---:|
| Linear ramp | 418 | 81.64% | 78.59% | 41.1 s | 233 |
| Reversing sweep | 422 | 82.42% | 79.42% | 41.1 s | 241 |
| Ramp with lag | 419 | 81.84% | 78.80% | 41.1 s | 239 |
| Sweep with lag | 421 | 82.23% | 79.21% | 39.1 s | 239 |

Every co-primary condition involved the same 512 holders. The final visit left 20.577 s of wall time after the response allowance, just 0.577 s beyond the gate. A real intervention was not tested. For the slower 0.06 nm/s calendar ramp, action-ready detections dropped to 90/512 without lag and 108/512 with lag. The earlier visit-centered persistent law gave 442/512.

| Quiet case | Late heating, 248 holders | Other holder, 264 holders |
|---|---:|---:|
| No perturbation | 1 false, 1.90% upper bound | 0 false, 1.13% upper bound |
| Added tilt | 1 false, 1.90% upper bound | 0 false, 1.13% upper bound |
| Detector lag | 3 false, 3.10% upper bound | 2 false, 2.37% upper bound |

The largest one-sided upper limit was 3.10%, below 5%. The 13.67 ms maximum sum of recorded timing components passed the 100 ms screen. None of the fitting, calibration or assessment records failed a fit. The timing check includes an average batch term and does not certify hardware latency.

## Comparison with alternative schedules

| Condition | Nominee | Best fixed cutoff at another visit count | Best fixed two-visit control | Best other overall |
|---|---:|---:|---:|---:|
| Ramp | 418 | 296 | 428 | 431 |
| Sweep | 422 | 290 | 421 | 425 |
| Ramp with lag | 419 | 297 | 426 | 426 |
| Sweep with lag | 421 | 290 | 410 | 412 |

At the registered thresholds, the lowest bootstrap and conservative exact gain limits against the one-, three- and four-visit menu were 18.95 and 16.97 percentage points respectively. Both cleared 10 points. In the more favorable threshold stress test, the conservative lower limit reached −2.42 points on the sweep. These hypothetical bounds give each rival its best threshold within one bin on each holder. They are not measured performance of an implementable adaptive detector. The narrower one-visit opportunity bound was cleared on all four primary laws under the assumed onset distribution. Neither incremental benefit from the specific two-visit design nor a unique best method was established.

**Timing attribution.** For the 382 holders whose announcements were not 144 s, the two paths had identical first rows and their Bayesian scores agreed within 10⁻⁹. Their cutoffs differed. The conditional cutoff of 1.59145 versus 1.81901 for fixed [62,108] produced net gains of 3, 8, 8 and 6 cases in table order. Among the other 130 holders both the schedule and threshold differed, giving −2, +8, 0 and +13 cases. All eight net gains for the ramp with lag occurred in the identical-schedule subgroup. These paired observations do not identify a pure timing effect.

## Reproducibility

The separate verifier checked 176 fitting holders, 320 clean calibration holders per family and 512 assessment holders. It reproduced the fourth-highest calibration maximum in each negative cell and the shared maximum across all six. The conservative rank was 36th descending, giving a summed binomial tail of 0.00941 over the 259 alternatives and six cells. All 8,288 registered positive bin comparisons, 1,813 nominal paired comparisons and 42 group summaries reconciled. The audit reconstructed 21 quiet-only regression fits, 161,280 calibration scores and 122,880 saved-path test scores with maximum absolute discrepancy below 1.4 × 10⁻¹². The independent process used 2.80 CPU seconds and did not run another trial.

See THEORY.md for the single-visit bound and risk assumptions. Source and completion digests and independently checked results are in receipt.json, operation.json and comparison.json.
