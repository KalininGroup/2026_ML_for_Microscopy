# Reading the results

The instrument recorded complete cycles first. All reductions happened offline. Each row is one cycle in acquisition order. We compare force at the original reading positions. The algorithms can return a force–distance plot if you supply the corresponding position array. Sampling order alone cannot tell us the separation between tip and sample.

## Deciding whether a curve was recovered

[metrics.py](../afm/metrics.py) computes four errors in nanonewtons. A curve passes if all four stay at or below their limits.

| Error | Limit | What it catches |
|---|---:|---|
| Root mean square of point differences | 0.15 | A mismatch spread along the curve |
| Largest absolute point difference | 0.50 | One short, large excursion |
| Absolute difference between the two maximum forces | 0.10 | A missed maximum even when the average error is low |
| Absolute difference between the two second-half minima | 0.10 | A missed feature during withdrawal |

Each extremum is found separately on the original and the reconstruction. Its position may move. The last two checks compare values only. The first two use the whole cycle, including retained readings. Percentages refer to curves, never the fraction of individual points recovered exactly.

The thresholds are provisional engineering choices. The two 0.10 nN limits give extra weight to the features we wanted to preserve. They have no independent noise-floor or instrument certification. The [paired table](../results/paired.csv) varies one tolerance to show how the choice matters. In the row labelled `all`, count the pixels passing all four limits. In a numeric row, count only those within that late-minimum tolerance in nN. Adding `both` and `adaptive_only` gives the adaptive pass count. Add `both` and `uniform_only` for the uniform count. Each row totals 65,536.

## One forward SBS polymer map

[Map protocol](../afm/benchmark.py) · [Selection and fit](../afm/sampling.py) · [Results](../results/map.csv)

We sampled one complete pilot curve per scan line in each direction, giving 512 examples. For any forward pixel in this set, a second fit used adjacent pilot positions to exclude that pixel. The two fits share the same scan. Nearby pixels can be similar, so 65,536 pixels do not constitute 65,536 independent experiments.

1. Count where maxima and late minima occur on training curves. For each feature, rank positions up to 99% cumulative coverage. This builds a candidate list. A smaller reading budget can retain fewer positions.
2. Try several caps on the number of reserved positions. Fill the remaining budget one position at a time, choosing the largest expected drop in total prediction variance. Choose the cap with the fewest failures in four training folds, breaking ties by summed RMS error.
3. Fit linear regression using a truncated singular value decomposition of the centered retained readings. Keep up to 64 components at 75 readings and up to 32 otherwise. Restore the observed values exactly after prediction.

The same pattern applies across test curves in each fit. This avoids inspecting a missing value to decide whether to keep it. The original uniform comparator starts at position zero. At 30 readings the mean absolute error in the late minimum fell from 0.0545 to 0.0235 nN. The late minimum can be positive. It is a reproducible signal feature, separate from a calibrated adhesion measurement.

### Comparing all uniform starts

The [offset table](../results/offsets.csv) records each possible starting position for every evenly spaced pattern. For example, with a stride of five, start 0 keeps columns 0, 5, 10 and so on. Start 1 keeps columns 1, 6, 11 and so on. The README compares against the highest observed uniform pass rate at each budget. This gives uniform sampling its most favourable comparison in this scan. Dot positions are staggered vertically for legibility. Only horizontal position encodes rate.

The [paired counts](../results/paired.csv) and percentage reductions in mean absolute error refer to start 0. The offset table contains means, medians and 90th and 95th percentiles of absolute errors in nN. The columns beginning with `hidden_` pool only predicted readings. Which points are hidden depends on the pattern. The maximum and dip columns compare the same features for all 65,536 pixels. A zero error can occur when a retained reading is the extremum in both curves. Hidden errors and whole-curve pass rates answer different questions.

### Tighter error limits

For the same 20 kHz SBS forward map, we kept 50 of 150 readings. We fixed the sampling positions and predictions for each method, then multiplied all four tolerances by the same factor. Each curve had to satisfy all four inequalities at once. We compared guided sampling with the highest pass rate among uniform starts 0, 1 and 2 at each factor.

| Factor | RMS (nN) | Largest miss (nN) | Maximum force error (nN) | Late minimum error (nN) |
|---:|---:|---:|---:|---:|
| 1.00 | 0.15 | 0.50 | 0.10 | 0.10 |
| 0.75 | 0.1125 | 0.375 | 0.075 | 0.075 |
| 0.50 | 0.075 | 0.25 | 0.05 | 0.05 |

The [counts](../results/thresholds.csv) show how sensitive the comparison is to our choice of limits on this scan. They cannot establish an instrument noise floor or determine which tolerances a particular experiment requires.

## Six within-scan comparisons

[Counts by scan](../results/within_scan.csv) · [Neural controls](../afm/baselines.py)

For each 20 kHz SBS recording, fit on 512 complete local examples and evaluate 512 other curves. Keep 75 of 150 points. Adaptive sampling gets one pattern per fit. Uniform methods use both alternating starting positions on the same test curves. Average the two trials per curve. The residual network learns corrections to a filled curve. The variational network compresses the inputs into a 32-dimensional representation. These results describe the tested settings only.

## Five scans for storage

[Training](../afm/sparse.py) · [Encoder and decoder](../afm/compression.py) · [Bytes by scan and seed](../results/storage.csv)

Four SEBS polymer recordings (20, 40, 60 and 80 kHz) and one silicon recording (60 kHz) contributed both scan directions. Each scan had a separate model. During training we divided 512 pilot curves into groups with complementary masks. Half of each curve was visible. Different pairs of readings appear together, allowing us to estimate their covariance. We refined that estimate with 15 expectation-maximization updates, then selected positions around the extrema and by uncertainty reduction. A regularized linear prediction uses the covariance between visible and missing positions.

We compressed the retained values using SZ3 with a 0.099 nN absolute bound. We decoded those values before predicting the rest. If any limit failed, the encoder stored the original row too. This offline test includes pilot rows in the size and quality totals. These rates measure compression performance on the recorded scan.

Sum the bytes across five scans per seed, then average over seeds 114, 217 and 399. One MB is one million bytes. The original is the 16-bit deflection channel. Sizes include the replacement packet and full corrections. Shared baseline, calibration, validity information and free motion remain external. Invalid rows are stored but excluded from scoring. The mean error at predicted positions divides summed absolute error by the number of predicted readings on compressed rows only. Storing corrected rows can erase the savings on difficult data.

## Holding out one frequency

[Models](../afm/transfer.py) · [Frequency tests](../results/transfer.csv) · [Mean curves](../results/mean_curves.csv) · [Medians](../results/properties.csv)

For each SEBS frequency use only the other three scans to train. Cycle lengths were 150, 74, 50 and 38. For the alternating test, the target supplies half the readings plus settings. Test both offsets on each valid curve. The two networks learn a correction to a smooth estimate. Both see nearby readings, phase and frequency. The guided version adds probe travel, contact shapes inspired by Hertz theory, relaxation and resonance features. These are approximate predictors. No modulus was fitted. We average two seeds. Guidance improved the neural comparison at all four frequencies. At 20 kHz, simpler spectral predictors did better.

In a separate test with no target force readings, we tried seven predictors of the mean profile per frequency. Each was compared with the measured mean. The 28 cases share four scans. For individual properties, compute each feature per curve, take its scan median and fit a straight line versus frequency to three medians. Predict the fourth, rotate and average the four absolute errors. A constant 5 nN prediction gave 0.167 nN mean absolute error for maximum force. One scan per frequency and changes in drive amplitude limit interpretation. Neither experiment demonstrates generalization to a new material.
