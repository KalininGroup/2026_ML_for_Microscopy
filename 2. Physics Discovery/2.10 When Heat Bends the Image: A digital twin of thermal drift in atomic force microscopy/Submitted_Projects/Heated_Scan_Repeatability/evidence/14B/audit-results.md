# Study 14B · Independent statistical review

**The numerical audit passed. Redistributing two seconds within each marker read substantially improved warnings over waiting the same two seconds at the end.** That relative result survived all 39 paid-tail controls and the favorable cutoff stress test. The nominee missed its absolute sensitivity target for continuous drift. Neither a unique timing advantage nor a unique detector advantage was demonstrated.

## Matched timing experiment

The capped design inserts 10 ms into 200 central intervals per visit. Both schedules use two visits, the same marker sites and release times, 19,267 total addresses, 272 seconds and 134.4 s of specimen trace time. The strongest paid-tail score is selected separately for each of the four primary laws. Each row uses the same 576 simulated holders.

| Imposed motion at 0.06 nm/s | Capped | Best paid tail | Difference in percentage points [paired 95% interval] | Worst lower bound after cutoff stress |
|---|---:|---:|---:|---:|
| Resets by visit | 491 | 267 | +38.89 [34.90, 42.88] | +11.03 |
| Resets with lag | 484 | 241 | +42.19 [38.02, 46.18] | +16.43 |
| Continuous ramp | 435 | 228 | +35.94 [31.60, 39.06] | +12.95 |
| Continuous with lag | 423 | 211 | +36.81 [32.12, 40.28] | +14.06 |

The most restrictive nominal paired exact lower limit was +30.61 points. At the same calibrated scoring procedure, the paid-tail version of fusion alone produced 267, 225, 228 and 193 timely warnings. Despite equal releases, an interior wait measures a longer interval than an idle tail. The first affected visit changed for 10 of 576 holders on each continuous law and for none on the reset laws. The net same-score advantage among those 10 was five and four warnings, respectively. This small difference in initial exposure opportunity does not explain the much larger aggregate gain.

## How broadly does the advantage hold?

The earlier two-visit clock and the single complete-patch control also lost by more than ten points even at the most favorable registered threshold bounds, with minimum lower limits of +10.25 and +18.42 points. Their specimen trace budgets were 138.4 and 142.4 s. The capped design uses less trace time. It cannot claim a gain at equal specimen dwell against them.

Across all 195 ordinary schedule/score pairings, the minimum nominal bootstrap and conservative exact lower limits were +28.65 and +27.34 points. Granting alternatives their favorable threshold bins reduced the worst exact bound to +7.99 points. The three-visit ramp-profile rival limited this claim under continuous lag. The registered ten-point criterion consequently passed at the calibrated operating points only. The favorable analysis covered 311 rivals, six negative cells and eight threshold bins without selecting cutoffs from positive labels.

The strongest uniformly spaced controls trailed by 20, 24, 31 and 37 cases. These differences missed the ten-point margin. A single central pause scored 504 and 494 on the two reset laws with the earlier Bayesian score. The lag-agnostic profile on the capped clock reached 431 on the lagged continuous law, compared with 423 for the nominee. The data do not establish that capped spacing is uniquely best, or that modeling lag always helps.

## Reliability and limits

The six quiet cells passed. Under late heat the baseline, added tilt and detector lag generated 5, 5 and 8 false warnings among 294 holders. Under transfer the corresponding counts were 2, 2 and 3 among 282. The largest one-sided 95% upper limit was 4.856%. No fit failed. The maximum timing-component diagnostic was 76.83 ms, below the 100 ms allowance. It includes an averaged batch term and does not guarantee hardware latency.

Sensitivity reached 85.24% and 84.03% on reset motion, with one-sided lower limits of 82.59% and 81.30%. The two continuous cases reached 75.52% and 73.44%, with lower limits of 72.39% and 70.24%. The joint 80% rule failed. Every claim requiring that full rule therefore failed, even where the separate relative comparison passed.

More than half of the timely warnings on each primary law used the last visit. After the two-second response allowance, the next complete row left 20.046 s before the last sample, a margin of just 46 ms over the assumed 20-second floor. Actual intervention effectiveness remains untested. The study did not measure physical accuracy, wear or added throughput.

## Verification

The independent reviewer reconstructed 1,392 holder identities across 176 fitting, 640 calibration and 576 assessment records. It checked 312 cutoffs, 1,866 nominal comparisons, 9,952 bin tests, 54 grouped comparisons and 16 prefix-model fits. The 163,840 quiet regression and observer calibration scores and 165,888 saved-path assessment scores reconciled to within 2.4 × 10⁻¹².

The initial checker retained a 21-row expectation from the previous seven-law study. Study 14B contains six positive laws, so the final checker derives the required 18 rows from the signed design. The original code and failure log remain under first_check. No decision logic, outcome, threshold or trial was changed. See AMENDMENT.md, operation.json, comparison.json and receipt.json.
