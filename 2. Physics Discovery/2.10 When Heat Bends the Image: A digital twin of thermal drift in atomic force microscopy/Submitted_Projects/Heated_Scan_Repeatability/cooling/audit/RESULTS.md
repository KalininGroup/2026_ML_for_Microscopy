# Study 16C · Independent audit of restart timing

**The physics-based observer passed its registered comparison. The risk-calibrated hybrid failed its comparison.** With exact, baseline-corrected thermometer histories, the observer chose the earliest whole second compatible with the mechanical uncertainty box on all 4,096 assessment profiles. The same equality held on 512 separate, noiseless stress profiles. This is a numerical result for the specified simulation.

## What the observer gained

A restart had to keep the maximum repeated-versus-cold XYZ discrepancy within 1 nm at all 16,384 matched exposures and every later whole-second restart. The first exposure occurs 96.0041015625 s after restart. The preceding heat cycle, waiting time and a 256 s repeat slot all count, including failures and deferrals.

| Rule | Mean wait, s | Early or missing /4,096 | Valid first repeats/h |
|---|---:|---:|---:|
| Earlier four-probe rule or its combination with command history | 303.774 | 0 | 3.793 |
| New observer without clock tightening | 295.624 | 0 | 3.826 |
| **New observer** | **290.925** | **0** | **3.845** |
| Prior empirical NE threshold | 293.209 | 11 | 3.825 |
| Calibrated NE decay with command history | 288.109 | 17 | 3.840 |
| Calibrated hybrid | 288.058 | 24 | 3.834 |
| Privileged oracle with actual thermal and mechanical parameters | 282.534 | 0 | 3.879 |

The observer saved **12.849 seconds** [12.747, 12.953] against the fastest earlier sufficient rule, releasing sooner on all 4,096 profiles. Throughput increased by 0.0520 valid pairs/h [0.0512, 0.0529]. Against the simpler new observer without clock tightening, the gain was **4.700 seconds** [4.620, 4.780], below five seconds. Zero observed failures gives a one-sided 95% binomial upper limit of 0.0731% under the simulated assessment distribution.

## Why the mechanical limit matters

The four thermometers observe temperature. Eighteen signed mechanical coefficients can independently differ by ±5% without changing those readings. Even a controller given the true thermal state and cooling rate must allow every admissible mechanical response if it promises the same box-wide bound. The observer matched that controller's earliest release on every tested exact-reading history. Knowing the actual mechanics as well would allow an average **8.391 seconds** less waiting. Neither privileged reference was available to the observer.

We recalculated every recorded thermal terminal state by integrating the piecewise-linear commands by parts with a different generalized eigensolver. At every accepted release, summation by parts over all modal prefixes bounded every later error for the whole mechanical box. One second earlier, an explicit allowed coefficient choice put the first exposure above 1 nm on every profile. The smallest recorded clearance on either side of the boundary was 9.94 × 10⁻⁷ nm or greater. The largest propagated discrepancy between the two numerical representations was below 9.34 × 10⁻¹³ nm. This checks numerical consistency, without validating the physical parameters of a real apparatus.

## What failed

- **Hybrid superiority.** Each empirical rule received the earlier of its own trigger and the same observer release. The hybrid saved only 0.052 s [0.043, 0.060] against the strongest calibrated rival, the simple NE decay-history rule. It failed seven more times and lost 0.00638 valid pairs/h [0.00166, 0.01311]. Its simultaneous assessment upper risk of 0.979% was within 1%, but it missed the required time, failure-count and throughput comparisons.
- **Distribution shift.** On the 512 irregular histories with extreme clock and coherent load shifts, the observer had no failures. The hybrid had 137, and the simple decay-history control had 142. These failures were small threshold crossings, up to one second early. The original statistical risk guarantee assumes exchangeability.
- **Sensor error.** With a separate bounded 1 mK disturbance on those same 512 histories, the protected observer and earlier combined rule each averaged 365.045 s without failure. The timing gain disappeared. Only the protected rules were evaluated under this extra perturbation. This result does not establish a universal noise limit or a laboratory throughput gain.

## Verification scope

The audit checked the source and record hashes, disjoint index ranges, all twelve thresholds against stored unsafe-prefix minima, 143,360 assessment and 19,456 stress score entries, all 55,296 fallback identities, release counts, time charges and risk limits. The calibration used rank ten out of 2,048 across twelve rules. The exact union-bound probability of failing that tolerance calibration is at most 0.04372. The original 10,000 paired resamples reselected the fastest wait and highest throughput separately. Intervals are pointwise bootstrap percentiles conditional on setup and calibration.

Source review found no use of hidden assessment parameters or oracle times in the online decisions. The full command is known before cooldown. Measured differences and clock bounds use current or earlier readings. The fit uses 512 setup histories, and calibration precedes assessment. We did not retrain, regenerate input histories or tune any cutoff. All reported waits stayed within the cap. The comparison helper checks overflow on clipped waits, which alone would be ineffective. The final hybrid gate separately checks unclipped waits, so this did not affect the verdict.
