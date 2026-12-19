# When to withhold a precision claim

**A reported SD is a marginal scale for one estimate.** A user who needs a complete column must check simultaneous coverage. A user who needs a specific tolerance must check that property against that tolerance and its calibration evidence. Neither a successful fit nor a “well” label can substitute for those checks.

## What failed on 63 columns

![Individual properties are covered 95.3% of the time, while all 52 are inside together on only 41.3% of simulated columns. A false tight claim affected 13 of 63 columns.](figures/reliability63.png)

The full correction's reported ±2 SD intervals covered 3,122/3,276 properties but only 26/63 complete instruments. For the three updated coordinates, 54/63 heights, 54/63 gains and 59/63 rotations were inside, a total of 167/189. Individual properties within an instrument are dependent. Do not interpret these as thousands of independent trials or extrapolate a product of marginal hit rates.

The median absolute axial error was 0.181 mm. The 95th percentile was 1.631 mm, the maximum 4.499 mm and three errors exceeded 2 mm. Two solutions reached a parameter bound. All 63 optional updates produced results, including recovery of one original gun-fit failure. A different 40-instrument panel included three fallbacks and two other errors above 5 mm. The absence of such a miss in the newest panel cannot rule one out in future.

A **tight claim** in the audit requires a *two-SD half-width* no larger than 0.10 prior SD. It is false if the absolute error exceeds that fixed tolerance. This is distinct from a miss of an even narrower interval and from the organizer's *one-SD* class threshold. The corresponding tolerances are 0.2 mm, 0.001 mT per unit drive and 0.5° for position, gain and rotation, respectively.

| Full correction on the 63-column panel | Tight claims | False at the fixed tolerance |
|---|---:|---:|
| Gun deflector axial position | 0 | 0 |
| Gun deflector gain | 62 | 4 |
| Gun deflector rotation | 63 | 3 |
| Other 49 properties combined | 2,172 | 8 |
| Entire report | 2,297 | 15 |

False claims affected **13 instruments**. The displacement model had 18 false claims among 2,295. The paired comparison removed four but created one. The rule against introducing a newly false declaration therefore failed. The original solver had ten among 2,204. Report gains in axial estimation separately from failures in rotation and gain precision.

[Counts by property](../evidence/recovery/assessment/properties.csv) · [Whole reports](../evidence/recovery/assessment/summary.csv) · [Paired changes](../evidence/recovery/assessment/adverse.csv) · [Chart values](data/reliability63.csv).

## How the widths are made

For each gun property and policy, let u be a local SD from the fit and e the signed prediction error, in prior units. Eight folds of four training columns provided out-of-fold errors. Fit a = RMS(e/u) and b = RMS(e), then use

    reported SD = √(((a u)² + b²)/2).

Local position and gain scales derive from the inverse fitted normal matrix. Rotation's local input is fixed at 0.02 prior SD, so all successful rotations receive the same fitted uncertainty, about 0.223°. That single number cannot distinguish a good rotation from a failed precision claim. Neither recomputing it at higher display precision nor applying a common cutoff solves this limitation.

The [independent map audit](../evidence/identifiability/README.md) found 2,193/3,276 exact agreements with the public reference for the full method, 2,194 for displacement and 2,195 for the original. The nominal reference and tested acquisition designs differ. This tally does not measure correctness of the physical parameters or predict the jury result.

## Historical test of joint calibration

The following is an earlier, separate **39 calibration plus 40 test** comparison. With a fixed family of properties and fixed shape, each calibration instrument receives one score, the largest absolute error divided by that coordinate's proposed half-width. Multiply the shape by the 36th smallest of 39 scores. Under exchangeability this gives at least 36/40 marginal coverage for a whole new draw averaged over calibration samples. It gives no guarantee conditional on a particular instrument or a selected winning shape. The three-property rectangles were calibrated separately from the 52-property rectangles.

![The raw marginal bands covered all 52 properties on 22 of 40 corrected columns. Both calibrated shapes covered 36 of 40, with a wider revised shape.](figures/precision.png)

On the 40 test instruments the corrected marginal bands covered 1,996/2,080 individual properties and 22/40 whole columns. Both calibrated shapes in the figure reached 36/40 whole columns. The exact descriptive 95% binomial interval for 36/40 is 76.3–97.2%. Mean half-width was 0.188755 prior SD for the earlier shape and 0.261734 for the revised adaptive shape, **38.7% wider**. Its paired width advantage was −0.072980 [−0.115621, −0.042234], also negative when recalibrating in the resamples. A claim of improved joint calibration failed. These secondary rectangles do not replace the SDs in the competition output.

The older raw comparison also shows the failure behind a favorable mean. False tight declarations rose from 5/1,408 to 10/1,456. Six of the corrected false claims were gun properties, three gain and three rotation. None concerned height. A separate count argument implies that one height error over 5 mm occurred under a “coarse” classification with SD below 1 mm. The other was unresolved. These are post hoc diagnoses.

[Raw and calibrated coverage](data/precision.csv) · [Width differences](data/source/joint40_widths.csv) · [Coordinate aggregates](data/source/joint40_properties.csv) · [Reported count constraints](data/reported.csv).

## Why changing widths can hurt the score

This is a **retrospective algebraic check** for fixed point estimates. It supplies no recommended width. In prior SD units, widening s to t costs each already-covered entry D = (t−s)/[(1+s)(1+t)] in interval reward. Each miss can gain at most 19(t−s)/[(1+t)(1+20t−19s)], attained at absolute error 2t. Thus a group with common initial width can improve only when its previous coverage is below 0.95(1+s)/(1+t). The bounded reciprocal gives little incentive to repair a distant miss.

Among 37 successful historical corrections there were 34 covered rotations. A common increase to t = 0.10 would require previous coverage below 90.22%, while 34/37 is already 91.89%. It raises aggregate rotation coverage from 37/40 to 38/40 yet lowers the numerical score. This does not demonstrate that the current widths are honest enough for a new situation. The [arithmetic check](verify.py) also uses the two distant rotation misses and their aggregate lower bound to verify the stricter conclusion for **every** common increase in this group. Selective widening using a second observable was never validated by this argument.

## Practical refusal boundary

- If an input does not meet the [supported simulation contract](../INPUTS.md), stop the offline comparison. A returned fallback or numerical boundary is a reason for review.
- When a decision depends on simultaneous accuracy, seek a separately validated joint region for the relevant population. Do not treat marginal ±2 SD bands as whole-instrument clearance.
- When the accuracy of a single coordinate matters, require corroboration at the needed tolerance. The tight-claim audit found no tight gun-position statements on the 63-column study. No study here authorizes hardware adjustment.

<details>
<summary>Post hoc derivation of the common-width result</summary>

In the historical [rank-36 tables](data/precision.csv), the corrected local and standardized all-property rules each cover [38 of 40 rotations](data/source/joint40_properties.csv). Each multiplies the same reported SD by a constant specific to rotation. The standardized half-width on a successful fit exceeds 0.24967 prior SD after allowing for rounding. Both remaining misses therefore exceed b = 0.24967. The successful SD is at most s = 0.044552. All three fallbacks were already covered.

Divide every potential benefit by D. One unrestricted miss can gain at most A(t) = 19(1+s)/(1+20t−19s). Before t reaches b/2, each of the two distant misses can gain at most B(t) = 19(1+s)(1+t)/[(1+10b−19s)(1+10b−19t)] because it lies outside both intervals. The sum A+2B is convex in t up to b/2. Its two endpoint limits are 19+38r² and 57r, where r = (1+s)/(1+10b−19s). These increase with s and are both below 25 at the stated upper limit. Above b/2 the bound 3A starts at 57r and decreases.

Thus all three misses together gain less than 25D while the 34 covered entries lose 34D. Multiplying by 0.4/(40 × 52) gives the full-score loss. At t = 0.10 the sharper bound [34−A(t)−2B(t)]D/5,200 exceeds 0.00013424. This is an arithmetic result for the earlier sample. It neither endorses narrow intervals on future instruments nor justifies changing the fitted uncertainties to optimize a test score.

</details>
