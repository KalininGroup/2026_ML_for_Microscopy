# Study 14C · Independent check of the frozen 14B warning

**All eleven operating screens failed.** A warning can justify an independent check of the marker. The simulation provides no clearance to rely on the marker or to correct a scan automatically. The main decision depends on whether motion continues through the added waiting time, whether that waiting time introduces a height bias, and how quickly the operator can respond.

## Transfer and censoring

All 115 cutoffs matched the original 14B values exactly, including 1.4855619804753086 for cap2/fusion. Five clocks and 23 non-refitted scores transferred from the earlier eight clocks and 39 scores. The public thermal prior and relevant score implementations matched. The new assessment has **384 independent simulated holders**, with 179 severe late and 205 transfer early. All 18 states are paired within each holder. There were no invalid fits. A premature first crossing cannot be replaced by a later one. Every missed or late attempt remains in the denominator.

| Simulated motion at 0.06 nm/s | 14B ready / 576 | 14C ready / 384 | No alarm / premature / late | 14C lower 95% | Ready at 3 s |
|---|---:|---:|---:|---:|---:|
| Visit-centered | 491 | 304 | 13 / 7 / 60 | 75.46% | 150 |
| Visit-centered with lag | 484 | 297 | 16 / 9 / 62 | 73.55% | 144 |
| Continuous | 435 | 276 | 42 / 7 / 59 | 67.85% | 145 |
| Continuous with lag | 423 | 270 | 51 / 9 / 54 | 66.24% | 140 |

The absolute count threshold for the one-sided lower bound to exceed 80% was 321/384. No transferred policy reached it for any of the eleven positive scenarios. The paired cap-minus-tail differences remain meaningful within their simulated laws. On the continuous lagged ramp the cap won 140 cases and lost two, for 270 versus 132 actionable warnings. Different cohorts and sample sizes preclude attributing the change from 14B to one factor.

## Fixed warning risk

The required upper limit is below 5% in **each** family. This permits at most three alarms in the severe family and four in transfer. The seven negative conditions are alternatives on the same holders. They do not specify a frequency mixture. Across them 69 distinct holders had at least one false alert.

| Negative condition | Severe late / 179 | Transfer early / 205 | Worst upper 95% |
|---|---:|---:|---:|
| Quiet | 8 | 6 | 7.92% |
| Detector lag | 11 | 8 | 9.97% |
| Lag relaxing over added wait | 9 | 9 | 8.61% |
| 0.02 nm accumulated wait bias | 10 | 9 | 9.29% |
| 0.05 nm accumulated wait bias | 25 | 24 | 18.96% |
| 0.05 nm centered step on every path | 29 | 31 | 21.43% |
| Restart after an interval over 50 ms | 8 | 6 | 7.92% |

For comparison the 14B upper limits were 3.54% under quiet conditions and 4.86% with lag. The 14C cap sees no restart-only perturbation because its longest interval is 14.162 ms. The single long pause does receive it and rises from 14 to 49 false alarms out of 384. A common centered step after eight lines affects every path. It raises the cap to 60 false alarms and leaves 278 actionable signals, falling to 146 at 3 s. The stop-only result cannot establish immunity to a step caused by some other mechanism.

## Operator limits

- At 2 s and 2.5 s, the last actionable row starts at 243.8125 s and leaves 20.0459 s of elapsed scan time. At 3 s, row 112 leaves only 18.8584 s. Every second-look success loses credit. A perfect first-look warning could cover at most 225/384 visit-centered or 232/384 continuous cases. No cutoff can overcome that timing limit on this clock.
- The capped count fell from 304 to 217 to 81 as the simulated motion accumulated for all, half or none of the added idle time. The simpler paid tail wait held at 181. Without motion during the wait the cap lost 108 paired cases and gained eight. The no-hold clock kept 152 and returned four seconds of specimen dwell. Neither fallback met the registered reliability criterion.
- The recorded peak for cap2 was **185.33 ms**, above the 100 ms screen and an independent reason to withhold deployment. Study 14C timed a full scorer invocation over both visits and all 23 scores. Study 14B reported component maxima and an averaged batch cost. These are different measurements. A 185 ms single-warning latency was not established. The published hit counts use the fixed 100 ms allowance and the overrun blocks the operating screen separately.

## Verification scope

Verification code · Receipt · Feasibility counts · Registered 14C protocol

Verified the design and result hash chains, 115 threshold transfers, family assignments, 8,656 unaffected prefixes, 180 archived measurement streams on two retained holders, first crossings, all three response windows, paired count differences and one-sided 95% exact limits by direct binomial inversion. Largest retained signal discrepancy was 2.46 × 10⁻¹⁴ nm or less. The audit used approximately 0.42 CPU seconds with no new draws, score fitting, policy selection or trial reruns. I did not regenerate the paired bootstrap intervals.
