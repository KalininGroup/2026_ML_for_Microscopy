# Timing, cost and causality review for Studies 13A and 13B

**The independent chronology audit passed. The registered 13B operational gate failed.** The candidate correctly warned in time on 81.6–82.4% of holders under the four primary motion laws. The registered one-sided lower bounds were 78.6–79.4%, below 80%. False-alarm and timing checks passed. All positive variants share the same 512 holders. Do not add their denominators.

## When action is still possible

An alarm is the first strict crossing, including premature ones. For a usable warning, the affected observation must have been released and the alarm issued within 84 s of onset. The issue time includes 0.10 s for computation. After a further 2 s to respond, action starts at the first complete row whose start time is at or beyond that instant. Row numbers start at zero. The operational criterion requires at least 20 s from this row start to the final specimen sample. If no full row remains, row index 128 and lead −1 preclude credit.

| Clock | Issue (s) | First row for action | Elapsed time left (s) | Trace dwell left (s) | Remaining addresses |
|---|---:|---:|---:|---:|---:|
| First visit, 144 s announcement | 163.1 | 52 | 98.419 | 82.175 | 9,728 |
| First visit, other announcements | 179.1 | 65 | 82.575 | 68.119 | 8,064 |
| Second visit, every announcement | 241.1 | 111 | 20.577 | 18.381 | 2,176 |
| Previous schedule, final visit | 255.1 | 123 | 5.952 | 5.406 | 640 |

The nominal budget is 272 s and 19,267 addresses on every arm. Each interlaced return plan covers all 961 reference addresses exactly once. The two-visit plan allows 138.4 s of actual specimen trace dwell. One, three and four visits allow 142.4, 134.4 and 130.4 s respectively. The simulator generates marker reads on this schedule. It does not execute a physical intervention or demonstrate its benefit.

| 13B primary law | Ready / 512 | First / last look | Ready on first affected look | No warning / premature / late | Median delay among ready (s) |
|---|---:|---:|---:|---:|---:|
| Ramp | 418 | 185 / 233 | 410 | 50 / 0 / 44 | 41.1 |
| Sweep | 422 | 181 / 241 | 413 | 35 / 0 / 55 | 41.1 |
| Ramp with lag | 419 | 180 / 239 | 410 | 42 / 1 / 50 | 41.1 |
| Sweep with lag | 421 | 182 / 239 | 415 | 34 / 1 / 56 | 39.1 |

The conditional clock offered at least one actionable opportunity for all 512 holders. Only the last look was available to 263. Both looks were available to 38. Every last-look success met the elapsed-time rule but had less than 20 seconds of specimen integration left. If 20 s of actual tracing were essential, only the first-look totals would remain. The older two-visit schedule offered an actionable opportunity to 268 holders. For the unlagged ramp, 406 older-schedule warnings were timely and only 192 had the required lead. Both fixed early two-visit alternatives and the tested three- and four-visit policies also offered all 512 holders a viable window.

## What explains the comparison

Only the public 144 s announcement moves the first conditional visit. For 382 other holders the fixed row-62 and conditional paths shared the same observations and all fourteen non-learned scores. Their independent calibration cutoffs for the same Bayesian score were 1.81901 and 1.59145. In primary-law order the conditional policy gained 3, 8, 8 and 6 ready warnings on these identical paths. On 130 changed paths its net differences were −2, +8, 0 and +13. Against the fixed row-49 control, which matches the conditional path for those same 130 holders, cutoff differences alone added 30, 24, 38 and 31. Gains cannot be attributed to timing alone.

The exploratory 13A screen already had this pattern. On 70 of 96 unchanged paths the corresponding differences were +4, +6, +6 and +5. On the 26 changed paths they were +2, +3, +1 and +4. The cohorts were kept separate.

## Causal limits and checks

For a single complete 961-address visit beginning its excursion at b, release is r = ceil(b + 9). The earliest eligible integer onset is r − 83, accounting for processing. The last marker pixel is at b + 6 − 2/961, so a continuous disturbance must start by r − 4. Of 137 equally likely integer start times, at most 80 can work. A visit-centered disturbance requires onset by the first sample at b + 2 + 2/961, limiting coverage to 77. The row-88 single visit reaches both population bounds. These limits assume one complete read, no other independent fault channel and a start time chosen independently of the hidden fault.

The four primary laws begin in absolute time and include five partial overlaps on the selected clock. The secondary persistent rate starts on the first wholly eligible patch. No isolated pulse law was registered in 13B. The two 0.06 nm/s controls in 13B are continuous ramps. In development the unlagged slow law was instead visit-centered.

The audit matched all 20,076 pre-motion prefixes to their appropriate quiet baseline, including 8,896 before the actual thermal bend and 6,920 before its public announcement time. Ramp and sweep scores agree before the first physical reversal. This verifies the observed invariances. It does not identify the unknown thermal pole. No policy receives its value, actual event time, family or reference onset. No pre-release information leak was found. The inherited score name `weak_tilt` denotes the prior Bayesian score, and `unmodeled` denotes the simple plane residual.

13A audit · 13B audit · Paired timing breakdown · Exact row schedules

The two audits used about 2.13 CPU s. All 51,200 13B path–law cases passed the timing checks. The retained raw subset consists of three holders, 300 acquisitions and 930 marker visits. The largest waveform discrepancy was below 7.2 × 10⁻¹⁵ nm. The prior feature reconstruction agreed within 3.2 × 10⁻¹⁴ and all twelve exported model scores within 3.6 × 10⁻¹⁴. The independent audit used the registered action cutoffs and did not refit, redraw or recalibrate.
