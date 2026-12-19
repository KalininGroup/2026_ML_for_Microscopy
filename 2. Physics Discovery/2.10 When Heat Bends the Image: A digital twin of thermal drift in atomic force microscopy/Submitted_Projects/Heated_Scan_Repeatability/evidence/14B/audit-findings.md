# Study 14B clock and observation audit

**The timing and charge records agree with the registered implementation. The absolute operational gate failed.** Three negative regimes and component timing passed their screens. The continuous 0.06 nm/s ramp and its lagged counterpart fell short of 80% sensitivity. Results below use the same 576 simulated holders for each disturbance.

## What the 20.046 seconds mean

The final issue is at 241.1 s. Two seconds to respond takes the clock to 243.1 s, after row 110 began at 242.625 s. Row 111 starts at 243.8125 s, leaving 20.0458984375 s until the final specimen sample at 263.8583984375 s. This leaves **17.85 s of trace dwell**, 17 complete lines and 2,176 specimen addresses. An additional response delay beyond 0.7125 s would miss row 111. Row 112 leaves only 18.8583984375 s. The 45.9 ms margin concerns the elapsed-time criterion, not the available response jitter.

| Simulated motion | Ready | First issue | Last issue | One-sided 95% sensitivity lower limit |
|---|---:|---:|---:|---:|
| Visit-centered | 491 | 214 | 277 | 82.6% |
| Visit-centered, lagged | 484 | 213 | 271 | 81.3% |
| Continuous ramp | 435 | 186 | 249 | 72.4% |
| Continuous ramp, lagged | 423 | 187 | 236 | 70.2% |

All last-look warnings meet the wall-clock rule. A requirement for 20 seconds of specimen integration would instead retain only first-look warnings. These are modeled opportunities. The scanner did not perform an intervention.

## Where the extra time went

The capped, single-pause, uniform-spacing and tail-wait arms share the paid mask, address order, start, release, row clock, 134.4 s of trace dwell and 23.3408 µm within-marker travel. Total elapsed time is 272 s for 19,267 addresses. Each uses 961 interlaced positions split 496 then 465. Each pays 2 s of additional elapsed time per visit. Relative to ordinary two-visit clocks this debits four specimen trace seconds, reducing dwell from 138.4 to 134.4 s. The raw sensor model does not simulate a resulting specimen image-quality change.

| Placement | Time between first and last marker samples (s) | Longest gap (ms) | Fusion cutoff | Ready, in table order above |
|---|---|---:|---:|---|
| Capped | 4.060 / 3.931 | 14.162 | 1.486 | 491 / 484 / 435 / 423 |
| Single central pause | 4.060 / 3.931 | 2,004.162 | 1.540 | 491 / 480 / 434 / 425 |
| Uniform | 4.060 / 3.931 | 8.473 | 1.662 | 471 / 458 / 404 / 385 |
| Tail wait | 2.060 / 1.931 | 4.162 | 2.232 | 267 / 225 / 228 / 193 |

Capping inserts 10 ms at exactly 200 interior intervals per visit. For independent equal-variance noise, the sum of centered squared sampling times over both reads rises from 321.33 to 1,922.17 s² compared with the tail wait. This ideal duration effect does not account for thermal uncertainty or correlated noise. Each policy has a separately calibrated cutoff. The single central pause remains competitive. These records support an interior-spacing advantage over the paid tail under the registered conditions. They do not establish a uniquely superior placement or a distinct fusion benefit.

## Chronology and scope

- The first visit follows row break 62, or 50 for public announcement 144 s only. The second follows row break 107. A marker release includes the return, settling and one second to release. Only previously released observations and thermometer indices strictly below the decision tick enter each score. The first crossing is final even when premature.
- A centered disturbance applies to every fully post-onset visit. Each visit resets around its own midpoint. No isolated one-visit pulse is in this panel. At 0.06 nm/s the two-second interior extension adds 0.12 nm of end-to-end signal. The continuous ramp instead starts in absolute time and includes partial contacts. Capped reads overlapped 18 onsets, versus eight on the shorter sampled span before a tail wait. The lag model depends on sample order and does not model arbitrary relaxation during a long pause.
- All 312 policies used the maximum of six condition-specific 315th order statistics from 320 holders per family, with three quiet regimes paired within each holder, followed by strict greater-than crossings. Family and onset are unavailable to the detector. The archive replay confirmed 13,882 pre-fault score prefixes including 5,812 before thermal bending. For three retained holders, all 216 streams checked against their digests and the injected sample differences agreed within 5.33 × 10⁻¹⁵ nm.
- The one-complete-visit ceiling follows from integer onset and the release rule. At integer release r, timeliness requires onset at or after r−83. A continuous disturbance must start by r−4 because the last exposure precedes r−3. This allows at most 80 of 137 onset times. The bound assumes no other informative channel and no intermediate release.

Independent receipt · Read-only audit · Study sensitivity · Registered decisions

Source inspection and observational arithmetic used 0.37 CPU s for the audit. No trajectory generation, model fitting or trial execution. Statistical intervals above come from the signed study report.
