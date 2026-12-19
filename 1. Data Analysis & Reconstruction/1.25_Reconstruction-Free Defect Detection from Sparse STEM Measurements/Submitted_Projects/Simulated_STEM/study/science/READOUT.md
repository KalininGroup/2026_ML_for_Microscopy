# Can the decision rule ever return one defect?

**Check that the calibration permits the answer the scientist needs.** A reader can put a vacancy first in the list and still be unable to report it correctly. In one [held simulation](../evidence/recovery/README.md), the completion-first reader with Max96 ranked the correct site first in 360 of 384 single-vacancy views. **Zero of 192 fields passed** the required precision and recall on both views. A threshold explained why.

## A check before using a ranked list

The package's [Continuous decision](../core/emseek/policy.py) compares the ranked site scores from one reader to a sorted reference table. On each of 128 simulated intact fields, take the larger score at each of 150 ranks across native and noisy views. Pool these 19,200 values. For a new reading, let B(k) be the number of reference values at least as large as its kth highest score. Evaluate

    R(k) = 128 k / (1 + B(k)),    k = 1, …, 150.

Return the longest prefix whose endpoint has R(k) strictly greater than the calibrated gate G. Return no calls if none qualify. Ties with the gate fail. An unsupported fit is a separate withdrawal. The default threshold is the largest response across both views and every rank of 48 further blanks. Every fraction and reader is calibrated separately. The bundled settings remain unchanged.

**Necessary count condition.** Since B(k) is nonnegative, R(k) ≤ 128 k. To pass on n ≥ 1 actual defects, a list must contain at least ceil(3n/4) entries because each entry can recover at most one site. It must contain at most floor(10n/9) entries because at most n can be correct and precision must reach 90%. Combining these inequalities with the strict gate and 150-site cap gives

    max(ceil(3n/4), floor(G/128) + 1)  ≤  k  ≤  min(150, floor(10n/9)).

If this interval is empty, success is impossible for that hypothetical burden. If the interval is nonempty, matching, noise and the longer eligible prefixes can still cause failure. This is a structural check for this rule, not a way to select a cutoff from assessment labels. It does not apply to an unrelated CNN or to a separately calibrated fallback.

For one vacancy, the only acceptable length is one. **At G = 128, even a top score above every reference value gives R(1) = 128, which does not pass.** That is the gate that arose for completion-first Max96 in the [recovered calibration](../evidence/recovery/gates.csv). For G below 128, a singleton is possible by this inequality but remains unverified in any new application.

From the package root, compare `python -IB run.py gates --inspect-gate 128` with `python -IB run.py gates --fraction 20`. The first checks the hypothetical boundary. The second inspects the shipped settings. Neither changes a threshold.

## Does a more permissive rule help?

**The confirmation study.** In [564 simulated fields](data/confirmation/summary.csv), 60 parents contained one vacancy. On their noisy views, direct Continuous found 32 sites in 34 inspections. Completion found 26 in 26. Forcing the first candidate instead found 46 and 48 in 60 inspections each. Forcing ten found 58 for both but cost 600 inspections each. At least one proposal on every valid blank makes such a policy unsuitable for detecting whether defects are present. Distinguish a search for a known defect from an alarm for an unknown field.

**The 20-bank study.** A bank is a fresh set of blank fields used to choose thresholds. Each of 20 banks used 128 reference blanks and 96 development blanks, with the first 48 forming a cheaper subset. The same 140 positive and 288 intact fields were assessed with every bank. At 20% sampling the default direct setup met the observed limit of 14 intact incidents in 17/20 banks, missing the target of 18. Extending to 96 raised this to 19/20 but lowered mean noisy recall from 88.9% to 85.7%. [Aggregate rates](data/blanks20/summary.csv)

**The 40-bank study.** Each of 40 new setups used a different set of 128 reference and 96 development blanks. All used one common test panel of 420 intact and 280 positive fields. A blank incident means a call or withdrawal in either view. The observed 5% limit permits 21 incidents per bank. To place a one-sided 95% exact upper bound at or below 5%, only 13 are allowed. Test-set reuse means the denominator is 420 distinct intact parents.

| Direct cutoff rule | Setup fields | Banks with ≤21 incidents | Banks with ≤13 incidents | Noisy precision | Noisy recall |
|---|---:|---:|---:|---:|---:|
| Maximum of 48 | 176 | 36/40 | 33/40 | 98.36% | 87.80% |
| Maximum of 62 | 190 | 36/40 | 34/40 | 98.46% | 87.41% |
| Maximum of 96 | 224 | 40/40 | 38/40 | 98.98% | 85.60% |
| Second highest of 96 | 224 | 39/40 | 38/40 | 98.62% | 87.90% |

[Setup variation](data/blanks/variation.csv) · [Signal and false calls](data/blanks/benchmark.csv) · [Paired alternatives](data/blanks/paired.csv) · [Singleton counts](data/blanks/band_comparisons.csv)

- At equal cost, using the second highest instead of the maximum of 96 improved noisy recall by **2.30 points [1.33, 3.36]**. Across repeated applications this added 14,909 hits and 2,304 false calls. It met the prespecified point-gain criterion. The lower endpoint does not prove a two-point population gain.
- Against the maximum of 62, the same rule gained **0.48 points [−0.78, 1.70]** and required 34 extra fields or 7,130,310 addresses. The gain missed the separate one-point criterion. These paired ranges resampled the calibration banks and shared parents within burden groups together, using 10,000 replicates.
- At the same second-highest setting, completion had higher noisy recall, 89.47% versus 87.90%, with 618 additional false calls over all 40 applications. Direct passed 631 of 1,600 single-vacancy field applications versus 390 for maximum 96. Those are repeated decisions on 40 distinct one-vacancy fields. The result depends on calibration.

## The final short-list attempt

[One new setup](../evidence/recovery/counts.csv) assessed 384 fields with 1–4 defects, 48 with 149 and 288 intact. All 720 parents used 209,715 addresses and paired digital stresses. Margin4 could propose one to four candidates only for a silent valid reading. It calibrated the search over ranks and both views with 192 extra blanks. The separate [execution record](../evidence/recovery/README.md) describes the interrupted capture and blind continuation.

| Rule | Setup blanks | Single /192 | 1–4 /384 | Dense /48 | Intact incidents /288 |
|---|---:|---:|---:|---:|---:|
| Direct Max96 | 224 | 81 | 140 | 48 | 2 |
| Direct Margin4 | 416 | 84 | 152 | 48 | 11 |
| Direct Second96 | 224 | 100 | 194 | 48 | 5 |
| Completed Max96 | 224 | 0 | 44 | 47 | 0 |
| Completed Peak1 | 416 | 117 | 161 | 47 | 5 |
| Completed Raw416 | 416 | 124 | 204 | 0 | 7 |

**Do not promote Margin4.** Twelve additional successful low-burden fields fell short of twenty. The observed intact fraction was 3.82%, yet the one-sided upper limit was 6.24%. The 61 additional hits and 50 additional false calls across the full panel lost 139 hit equivalents at a cost of four. The higher-scoring sparse alternative Raw416 failed every dense field. These comparisons share a single calibration bank. Independent test sites and blank controls are required before adopting a new rule.

## Operator boundary

Use a compatible detector and independently calibrated specimen family. Check native sampling, contrast, unit convention and registration, retain withheld fields, and measure review capacity. If the camera, distortion, drift or specimen falls outside the tested conditions, withhold quantitative interpretation. Treat an empty list as no call at this operating point. Do not infer vacancy absence, elemental identity, safe exposure or performance on a new instrument.
