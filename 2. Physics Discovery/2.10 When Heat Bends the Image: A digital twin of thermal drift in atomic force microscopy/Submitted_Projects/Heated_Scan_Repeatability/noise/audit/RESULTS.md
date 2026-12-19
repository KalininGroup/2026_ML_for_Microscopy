# 18N · Independent audit of bounded-error restart timing

**The 1 mK comparison passed. The 3 mK timing criterion failed.** On 1,024 simulated histories, the new rule saved **3.930 seconds** per restart [3.790, 4.078] against the strongest matched physical control. It issued 921 earlier authorizations, tied 103 and issued none later. Both rules had zero premature or missing releases. The gain was modest in wall time, from 3.8082 to 3.8241 valid first repeats per hour, or about **0.42%**.

The control takes the earliest independently sufficient release on **each** history from the previous observer, screened forward calculation and signed command-only forecast. The candidate adds signed contrasts of lagged readings that share a fixed heat source. Taking the minimum makes a later release impossible. The meaningful test was whether the paired lower limits exceeded two seconds saved and zero additional valid repeats per hour.

| Simulated input and error after baseline subtraction | Profiles | Mean wait, control → combined (s) | Seconds saved [95%] | Additional valid pairs/h [95%] | Gate |
|---|---:|---:|---:|---:|---|
| Original histories, 1 mK oscillation | 1,024 | 304.206 → 300.276 | 3.930 [3.790, 4.078] | 0.01590 [0.01523, 0.01661] | Pass |
| Same histories, 3 mK structured error | 1,024 | 304.498 → 303.385 | 1.113 [1.015, 1.214] | 0.00449 [0.00408, 0.00492] | Fail |
| Irregular histories, 1 mK oscillation | 512 | 360.738 → 355.098 | 5.641 [5.445, 5.850] | 0.02271 [0.02177, 0.02368] | Pass |
| Same irregular histories, +1 mK offset | 512 | 365.094 → 356.494 | 8.600 [8.160, 9.037] | 0.03441 [0.03257, 0.03629] | Pass |
| Same irregular histories, −1 mK offset | 512 | 360.184 → 354.293 | 5.891 [5.717, 6.064] | 0.02375 [0.02289, 0.02463] | Pass |

## Which part changed the decision?

The lagged-reading rule with its own probe fallback already matched the combined decision on **1,020/1,024** primary profiles. The other controls saved just seven seconds total across the remaining four. At 3 mK, those controls supplied the earlier decision in 271 cases. On all three irregular-history panels the lagged-reading rule alone matched every combined decision.

Relative to the older 16C observer, the primary saving was 6.185 s [5.934, 6.444]. That recovered 38.2% of the older rule's available gap to the evaluator-only mechanical limit. Against the stronger matched control the recovered fraction was **28.2%**. The combined rule still waited an average of 10.022 s beyond that limit and did not match it on any primary profile. No claim of optimality follows.

## When fast empirical triggers fail

The previous empirical decay rule started 12.788 s sooner on average in the primary panel, but failed 304 times. Adding two seconds reduced that to 210 failures. Adding 1 mK to its input before forecasting still left 56 failures. The older NE threshold failed 34 times. None of these has a uniform guarantee under the new disturbances.

Noise direction matters. On irregular histories the empirical decay rule beat the combined rule by 1.277 s with a constant +1 mK offset and had no failures. With −1 mK it failed 256/512 times, including after adding two seconds to its wait. The combined rule had no failures in either case. Changing only this offset sign moved the mean combined wait by 2.201 s and the empirical decay wait by 16.635 s. These are deterministic sensitivity checks. The two primary noise patterns differ in shape and amplitude, and the irregular histories also change thermal rates and mechanical loads. The study cannot isolate a universal noise threshold.

## Independent checks and limits

The audit reproduced all five decisions, all 40 registered contrasts, their original 10,000 whole-profile paired resamples per panel, and the full time charges. The 1,024 ordinary and 512 irregular histories are distinct. Repeated perturbations use those same histories. We did not pool them. Intervals are descriptive. Zero failures in the primary panel gives a one-sided 95% upper risk of 0.292% for the tested episode population, not a hardware assurance.

For all 28,672 protected releases, independently reconstructed mechanical bounds covered the true thermal response across the entire allowed mechanical coefficient box. The smallest clearance to the stored bound was 0.0103 nm. This checks the sampled histories and disturbances. It does not measure physical sensor accuracy. The claim requires a known cold baseline, bounded total error after subtraction, a fixed calibrated heat source and lag model, and a common mechanical frame. Independent 1 mK errors on both cold and later readings can require a 2 mK allowance.

[Verification method](METHODS.md) · [All timing comparisons](effects.csv) · [Release support checks](supports.csv) · [Paired perturbations](noise_pairs.csv) · [Audit receipt](receipt.json)
