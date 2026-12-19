# Statistical review · trustworthy holography

**A lower information threshold recovered useful readings at the default setting but stopped too soon on a brighter simulation.** The learned temporal correction improved reconstruction on changing fields. The calibrated reporting test is a separate decision, and none of its 24 procedures qualified across all four populations.

## Regional reporting under variable conditions

The [eight-condition table](science/eight-conditions.csv) combines 2,400 independent simulated histories from each condition. Pairing is by history across methods. The shared estimator combines aligned, weighted waves before extracting phase. Compact spent 398,944 frames, quadratic logistic forecasting spent 460,992, and power projection spent 407,680. Savings were 13.46% against quadratic and 2.14% against projection. Comparing the full workflow to the adjusted starter gave 14.61%. [Paired intervals](science/data/matched/bootstrap.csv) keep the policy and cutoffs fixed.

| Method | Reports / 19,200 | Wrong / reports | Covered / reports | Mean full width, mrad | All-attempt phase RMSE, mrad | All-attempt gradient RMSE, mrad/pixel |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 16-pair arithmetic | 19,200 | 3,352 / 19,200 | 18,939 / 19,200 | 178.11 | 93.25 | 32.07 |
| Quadratic logistic | 8,016 | 2 / 8,016 | 8,014 / 8,016 | 60 | 40.47 | 9.29 |
| Compact | 8,002 | 2 / 8,002 | 8,000 / 8,002 | 60 | 77.18 | 22.83 |

A wide interval can cover truth despite a large point error. The arithmetic control estimates its width from the data. Both forecasts use a fixed ±30 mrad tolerance band. Their coverage counts therefore equal the number of reports within tolerance. For each attempted field, root-mean-square errors use its terminal map, including maps from declined fields. The table reports the mean across fields. [Issued-only errors](science/ACQUISITION.md) use a different denominator. The [training and cutoff audit](science/FORECASTS.md) describes what was selected before this evaluation.

## Scalar reading · what does another pair buy?

The target is the right-minus-left mean phase in two fixed rectangles. Each observation buys an object and a matched reference exposure, including refused attempts. An error above 30 mrad is wrong. An error above 20 mrad is vulnerable under an assumed extra discrepancy of up to 10 mrad. The latter calculation needs external support for that bound.

The [seven-setting study](evidence/recovery/README.md) used 600 fresh histories per setting, 4,200 total. The 25 methods shared the same underlying histories and could observe only the frames paid for by their own policies. Every paired comparison keeps an entire history together. The default setting and the six public demonstration settings are distinct. The generator has stationary phase and independent counts. It does not demonstrate drift control on a microscope.

| Default simulation, 30 counts, visibility 0.35 | Reports /600 | Wrong | Vulnerable | Frames |
|---|---:|---:|---:|---:|
| Starter decision | 543 | 8 | 26 | 16,864 |
| Wait for information 64 | 0 | 0 | 0 | 19,200 |
| Projection at information 48 | 600 | 0 | 19 | 19,200 |
| Fixed 16-pair arithmetic, pooled or weighted, each | 600 | 0 | 19 | 19,200 |

The default information scale is approximately pairs × counts × visibility², or **58.8** at 16 pairs. All 600 histories cleared 48 at the last look and none cleared 64. The lower rule passed its prespecified availability comparison with waiting at 64. Conditional risk for a rule issuing nothing is undefined. The three fixed 16-pair controls matched projection at 48 on report count, wrong count, vulnerability and frame cost. There was no demonstrated frame saving over a qualifying fixed estimator. Relative to the starter decision, the lower rule produced 65 more correct readings, +10.83 percentage points [8.33, 13.33], for 2,336 more frames. This availability improvement follows from the physical information criterion. No trained forecast is required to explain it.

**Why brightness changes the decision.** At 50 counts and the same visibility, eight pairs give approximately 49 information units. Every history crossed 48 at eight pairs. The lower gate made five nominally wrong readings and 30 vulnerable readings among 600. The latter observed fraction is exactly 5%, yet its one-sided 95% upper limit is 6.72%, failing the required 5% bound. Waiting for 64 took 16 pairs, with zero wrong and six vulnerable. The contrast supports checking the stopping look and the reference assumptions before adopting a lower threshold. Across the six demonstration settings, projection at 48 saved 40.91% of frames versus waiting at 48. The reliability failure blocks a combined economic win. [Counts](evidence/recovery/aggregates/summary.csv) · [Crossing times](evidence/recovery/aggregates/information.csv) · [Decision](evidence/recovery/aggregates/decision.json)

**Coverage has two meanings here.** The starter and arithmetic procedures use statistical intervals. The weighted and pooled procedures report a fixed tolerance of ±30 mrad. Their empirical in-band frequency is not evidence that they estimated uncertainty better. The pointwise exact limits for the default projection are 0.50% upper nominal error and 4.61% upper vulnerability. They concern the specified setting and separate endpoints, without a simultaneous guarantee over every procedure and condition.

## Initial map · what did learning add?

The full-map experiments charge 16 object and 16 reference frames to every method. A valid map must satisfy the phase and derivative limits everywhere in the 112² interior. The fixed limits are 80 mrad and 16 mrad per pixel in each derivative, with a reserve for a separately supported horizontal reference slope. A complete valid map is determined against simulated truth. It does not grant the analyst permission to display it.

| Valid changing maps | Linear temporal correction | Unchanged learned adaptive correction |
|---|---:|---:|
| [First panel](science/data/phase/summary.csv), 1,600 histories | 615 | 824 |
| [Fresh second panel](science/data/repeat/summary.csv), 1,600 histories | 566 | 780 |
| [Four-law follow-up](science/data/display/maps.csv), 960 changing histories | 388 | 489 |

The panels use disjoint evaluation histories under the same two transient laws and share the original fitted coefficients. These are consistent results under those laws. They do not provide independent training replications or evidence for arbitrary motion. On the first stationary panel the correction increased mean normalized error by 3.78% over weighted averaging, exceeding the 2% allowance. On the second panel a proposed automatic switch recovered five static maps and lost 51 changing maps. In the later four-law mix, adding a favorable starter population reversed the average. The switch gained 45 on the starter and lost 21 across the three propagated laws, a net 24 extra valid maps out of 1,920. The correct choice depends on what an experimenter can independently establish about the sample. No deployed model may use hidden population identity.

## Reliable area · how many tiles can be shown?

[The fresh display study](science/data/display/summary.csv) fitted twelve ranking models on 640 histories, used 2,560 independent calibration histories and tested 1,920 more. Each 16² tile is nested in a parent map. One error on a shown pixel spoils the entire display. The ordered calibration starts with four of 49 tiles and stops on the first failed size. The per-procedure tail allowance was 0.05/24. At each step every law had to qualify. Each of the 24 procedures failed on rapid change at the first step, with 20–37 failures out of 640 against at most 16 allowed. All therefore withheld every test field. Useful area was zero and conditional risk undefined.

The [forced 13-tile exercise](science/data/display/sensitivity.csv) exposes the danger of averaging across settings. The proposed adaptive ranker produced 81 failures among 1,920 attempts (4.22%), but 52/480 under rapid change and 28/480 for sharper fronts. Those results cannot reinstate a disqualified display. Without independent registration, timing, sign and reference support, withhold quantitative interpretation of a measured map. Experimental pairs can reveal sensitivity to reference choice without supplying known initial phase.

## Independent checks and recovery

A separate internal review verified 225 scalar summary rows, 216 contrasts, 864 interval point estimates and 332 stop groups, plus the map and display count identities. Bootstrap ranges resampled whole histories within setting. The review checked reported endpoints and count identities without reopening case data. Fields called `gained_robust` and `missed_robust` count only cases issued on one side. Use the [robust rate contrast](evidence/recovery/aggregates/intervals.csv) for the total change including common reports.

The scalar run stopped after decisions and timings were fixed. Recovery retained 108 complete grade batches and supplied the remaining 312. The partial-prefix digest was first created after interruption. Terminal map hashes were checked against preserved counts. No measurement, threshold or issued decision was regenerated. [Verification method](evidence/recovery/METHODS.md)
