# Statistical review · sparse STEM

**At the same 209,715 measured positions per field, direct processing used 34.7% less software time after both implementations were optimized.** Both optimized paths met the illustrative 100 ms target on every timed invocation. Choosing a reader still depends on the cost of a missed site, the number of inspections available and whether a field might contain just one vacancy.

## Matched speed, accuracy and transfer

These are separate studies. Timing results describe one host. All reported accuracy data below come from simulations.

| Evidence | Direct | Completion first | What the comparison supports |
|---|---:|---:|---|
| [48 fresh simulated fields](science/data/timing/contrasts.csv), median of parent-level software times | 38.83 ms | 59.51 ms | 20.68 ms difference of medians [20.42, 20.96] |
| [564 simulated fields](science/data/confirmation/contrasts.csv), pooled F1 with continuous calibration | 0.97135 | 0.96694 | +0.442 F1 percentage points [0.365, 0.518] |
| [21 reused EMSeek fields](science/data/emseek/summary.csv), same physical readers, pooled recall | 28.6% | 19.1% | Neither reached the required precision and recall on both views in any field |

**Speed.** Each of 48 parent fields contributed a native and a noise-perturbed view. Each view ran four times per implementation in balanced order. Eight direct fallbacks were charged. All 768 paired software checks matched the corresponding reference, including ranks, calls and measured-pixel preservation. The optimized p95 values were 44.42 and 65.53 ms. The 20.68 ms estimate subtracts the two medians. The median of within-parent differences was 20.74 ms. The paired bootstrap kept all eight calls to a given reader together within each parent. The resulting intervals reflect this host, software and workload. With an additional serial acquisition time of exactly one second, the estimated end-to-end saving falls to 1.95%. No hardware speedup or dose reduction was measured.

**Accuracy.** The 564-field panel used 420 affected and 144 intact parents. The prespecified ±1 F1-point equivalence check applied to the pooled result. Separate native and noisy differences were −0.259 and +1.228 points. Do not extend the equivalence statement to every condition. The direct rule found 737 more target appearances and made 350 extra false calls across the two correlated views. At 150 inspections per view, completion found 34 more. On fields with at most four defects, direct passed only 60/120. Those fields contributed 460 of 48,600 target appearances, so they have little weight in pooled F1. [Counts by burden](science/data/confirmation/summary.csv)

**Transfer.** EMSeek's 21 assessment fields had prior roles. Their underlying simulation families have not been verified as independent. The direct physical detector proposed 1,908 inspections across paired views and matched 1,790 of 6,266 annotated appearances. Completion proposed 1,297 and matched 1,197. At an equal capacity of 40 calls they tied. At 150, completion found 37 more. Both detectors used thresholds from another simulator. The separate CNN results must be attributed to their own training and threshold history. A fresh synthetic change in image formation that retains the same crystal generator can probe sensitivity but cannot establish transfer to new specimens.

## When the alarm hides a correct ranking

On the [720-parent recovery comparison](evidence/recovery/README.md), completed Max96 placed the true singleton first in **360/384 views** (192 native and 168 noisy), yet no singleton parent met the field-level target on both views. This apparent contradiction has a precise explanation.

The calibration uses a rank statistic R(k) = 128k/(1 + reference count). A candidate list may end only where R(k) strictly exceeds its [calibrated threshold](evidence/recovery/gates.csv). Here the threshold was 128. At rank one, R(1) can never exceed 128. A silent list misses the vacancy and a list of at least two has precision at most 50% when only one true vacancy exists. Neither can meet 90% precision and 75% recall. This impossibility concerns this particular gate. It does not make the top candidate trustworthy when defect presence is unknown. Check whether the calibrated rule can express a singleton before interpreting silence.

The proposed direct Margin4 fallback raised successes on one-to-four-defect parents from 140 to 152 of 384, +3.125 points [1.56, 4.95]. It fell short of 20 extra successes. Across all 720 fields it gained 61 hits for 50 extra false inspections. At a cost of four correct matches per false inspection this is a loss of 139 units. The extra 192 setup fields cost 40,265,280 sampled positions. Margin4 produced 11 incidents on 288 intact parents, 3.82% observed with an exact one-sided 95% upper limit of 6.24%, failing the 5% requirement. [Paired effects](evidence/recovery/paired.csv) · [Frozen decision](evidence/recovery/decision.json)

**Do not promote a control after looking at its results.** The [26 policies](evidence/recovery/counts.csv) share the same parents. Direct Second96 achieved 194/384 sparse successes, 48/48 dense successes and five intact incidents. Completed Raw416 achieved 204/384 but 0/48 dense. The reported intact limits are pointwise. For illustration, at n=288 an individual one-sided 95% test against 5% allows at most eight incidents. Dividing the error allowance across all 26 policy choices would allow only four. This post-hoc sensitivity check leaves the original decision unchanged. Any newly selected policy would need independent confirmation.

## Calibration uncertainty and verification

In a [separate repeated calibration](science/data/blanks/benchmark.csv), forty disjoint setup banks shared the same 420 intact and 280 affected test parents. The second-highest development statistic raised direct noisy recall by 2.295 points [1.33, 3.36] versus the maximum of the same 96 blanks. It recovered 372.7 more sites per panel and added 57.6 false inspections. Against the cheaper 62-blank maximum, the gain was 0.484 points [−0.78, 1.70]. The 34 extra blanks did not establish an advantage. The ranges resample setup banks and shared parents by burden together. The forty reuses of a field do not supply forty independent specimens.

The separate internal audit verified signed counts, paired contrasts, timing identities, exact binomial cutoffs and frozen decisions, including 468 summary rows and 130 contrasts in the new recovery study. Printed resampling endpoints were checked for the intended claim without rerunning field-level sampling. After interruption, 407 saved assessment pairs were retained, 313 missing pairs supplied and a single complete evaluation performed. The partial inventory was first hashed after interruption. Unsaved in-flight work cannot be ruled out. No evaluation labels or thresholds were used to select a new detector.
