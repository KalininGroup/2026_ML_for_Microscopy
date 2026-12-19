# Independent review · Calibrating a simulated AFM marker warning

**The calibration guarantee and the numerical audit passed. The detector gave up sensitivity to meet the false-warning requirement.** The new cutoff of 2.0135403 passed all ten quiet-condition limits. The earlier 14B cutoff of 1.485562 failed all five late-heat limits on the same test holders. Neither cutoff established the required absolute sensitivity on all six movement laws.

## What the guarantee covers

For each method the review reproduced the 505th smallest scan maximum within each of ten prespecified quiet distributions, then verified that the highest of those ten cutoffs was used everywhere. For cap2/fusion the binding case was late heating with both timing bias and lag. Seven of its 512 calibration scores exceeded the shared cutoff. All calibration fits were valid.

The exact per-cell failure bound was 0.0000103089207. The union bound across 1,950 method-condition combinations is 0.0201023954. Thus over repeated calibration banks the probability of issuing any incorrect claim of at most 5% false warnings is bounded by **2.011%** for this fixed simulation menu. This number is distinct from the observed false-warning rate. The argument is conditional on the fitted model and the specified simulated populations. It gives no assurance for untested bias amplitudes, time laws or real instruments.

## The tradeoff on 640 fresh holders

Each row is a separate intervention on the same holders. The old cutoff was applied to the same new score histories. Counts must not be added across laws.

| Quiet condition | Old false warnings | New false warnings | Prevented |
|---|---:|---:|---:|
| Nominal | 17 | 3 | 14 |
| Static tilt | 17 | 3 | 14 |
| Correlated lag | 21 | 3 | 18 |
| Timing bias | 19 | 8 | 11 |
| Bias with lag | 23 | 9 | 14 |

The worst one-sided 95% upper limit across the ten independent-assessment cells fell from 7.19% to 4.11%. Both worst cases were the late-heating condition with bias and lag, with 15 versus 7 false warnings among 317 holders. The other family contained 323 holders.

| Motion at 0.06 nm/s | Old actionable | New actionable | Newly gained / lost | New with 3 s response | Best paid tail |
|---|---:|---:|---:|---:|---:|
| Resets by visit | 548 | 514 | 4 / 38 | 229 | 277 |
| Resets with lag | 546 | 503 | 5 / 48 | 223 | 232 |
| Continuous | 469 | 415 | 3 / 57 | 186 | 208 |
| Continuous with lag | 459 | 403 | 4 / 60 | 176 | 179 |
| Resets with bias | 542 | 505 | 3 / 40 | 223 | 277 |
| Continuous with bias and lag | 457 | 401 | 2 / 58 | 168 | 179 |

Fewer premature alerts allowed a small number of later warnings to qualify. Net losses were 34–56 detections per 640. Even the most favorable law had a 95% lower sensitivity limit of 77.55%, short of 80%. With two seconds to respond, the last issue leaves 20.046 seconds after the next complete row begins. A three-second response moves that row from 111 to 112, leaving 18.858 seconds and disqualifying every last-visit warning under the 20-second rule.

## Matched controls

Compared with the best of 39 rules on the paid-tail schedule, capped spacing gained 32.34–42.34 percentage points at nominal thresholds. Both schedules spend 272 seconds, use 19,267 addresses and retain 134.4 seconds of specimen trace. The lowest paired bootstrap and exact lower limits across laws were 28.59 and 27.52 points. The favorable threshold envelope lowered the worst conservative bound to 5.72 points on continuous motion. The separate nominal relative advantage passed. Threshold-robust superiority and the full operating requirement failed. Alternative spacing and other scores on the same schedule were also competitive.

## Verification scope

The reviewer verified 176 fitting, 1,024 calibration and 640 assessment holders. The distinct quiet controls were paired within each holder. The two controls without internal waiting had identical observation hashes when timing bias was added. All 1,950 component cutoffs, 1,164 paired nominal comparisons, 9,312 active threshold-bin checks and 42 grouped contrasts reconciled. No fit failed. The maximum aggregate component timing diagnostic was 50.69 ms under the 100 ms allowance. No hardware latency or intervention was measured. The review took 2.83 CPU seconds and used no new simulations.

See MATHEMATICS.md for the risk argument, calibration.csv for component thresholds and threshold_review.json for the paired old/new, response and family results. The signed study and verifier references appear in receipt.json.
