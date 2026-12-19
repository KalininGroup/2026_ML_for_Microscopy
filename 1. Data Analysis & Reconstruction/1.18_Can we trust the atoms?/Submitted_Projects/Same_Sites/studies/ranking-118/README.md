# Does a label-free score rank surviving spacings by their error?

17 December 2026 · Rohitdutt Pujari · challenge 1.18 · [protocol](PROTOCOL.md) hashed before the held-out frames were scored for this outcome ([lock](protocol.lock.json))

The challenge lead suggested this test. Take the spacings that are still measurable after the starter's smoothing, drop the least trusted first, and plot the error of what remains against the share retained. Compare a continuous score with a simple baseline, the lower starter confidence of the two endpoints.

**Result.** Read plainly, as the error of real spacings against the share retained (panel b), the named baseline does not rank at all and the evidence score ranks weakly. Counting false spacings as errors (panel a, the registered primary outcome), the evidence score beats the named baseline and misses the rule against the cutoff margin. That lead comes from removing false spacings and depends on the loss given to them: with a 1 px cap it would miss the 5% rule.

A check made afterwards found that nearest-neighbour spacings read short on these frames, by about 0.6 px after smoothing, because the nearest neighbour is the one that noise made shortest.

![Error of retained spacings against the share retained](curves.png)

## What was measured

Zhang et al., 500 HAADF frames of SrTiO₃, 17 held-out blocks of 25 frames. In each block five frames are test frames and the mean of the other 20 gives the reference. The error of a spacing is the absolute difference between its length after smoothing and the distance between the same two columns in that mean, in pixels of 15.625 pm. A spacing with an endpoint that is no column in the mean is false. It has no reference and takes a loss of 2 px, the cap for every spacing.

| Raw nearest-neighbour spacings, 85 test frames | Count |
|---|---:|
| Measurable after smoothing, real | 3475 |
| Measurable after smoothing, false | 1083 |
| Lost after smoothing, real | 1386 |
| Lost after smoothing, false | 13,517 |
| Excluded, truth undefined at an endpoint | 13,042 |

Smoothing keeps 71.5% of the real spacings. Of the 4558 spacings it leaves measurable, 23.8% are false. The lost spacings are the subject of [repeat-118](../repeat-118/README.md) and do not enter the curves.

## Primary outcome

Area under the curve (AURC): the mean loss of the retained spacings, averaged over every share retained. Lower is better. Intervals are 95%, from 10,000 resamples of blocks.

| Ranking | AURC, px | Loss at 80% retained | Gain |
|---|---:|---:|---:|
| No ranking | 1.121 | 1.121 | 0 |
| Lower endpoint confidence | 0.922 [0.886, 0.962] | 0.941 | 0.34 |
| Cutoff margin | 0.888 [0.848, 0.934] | 0.901 | 0.40 |
| **Evidence score** | **0.852** [0.821, 0.892] | 0.903 | 0.46 |
| Shipped tool score | 0.980 [0.935, 1.049] | 0.996 | 0.24 |
| Perfect ranking | 0.543 | 0.901 | 1 |

Gain is the share of the distance from no ranking to perfect ranking.

- **Against the lower endpoint confidence: rule met.** Evidence is lower by 0.069 px [0.049, 0.092], which is 7.5% of the baseline. The rule asked for 5% with the interval clear of zero.
- **Against the cutoff margin: rule missed.** Evidence is lower by 0.036 px [0.020, 0.051], which is 4.0%. The interval excludes zero and the difference is below the 5% the rule asked for.

## Where the gain comes from

Every curve falls from 1.12 px at full coverage to about 0.9 px near 80% and is then nearly flat. The first fifth removed is mostly false spacings. At 80% retained the evidence score (0.903 px) and the margin (0.901 px) are level with a perfect ranking (0.901 px), which by then has removed only false spacings. Below 80% the scores have little left to say.

On the 3475 real spacings alone the mean error is 0.859 px (13.4 pm), the median 0.779 px. The protocol says the loss for real spacings is the error itself. The locked code also caps it at 2 px there, which lowers the mean to 0.847 px. The table uses the code as locked.

| Ranking, real spacings only | AURC, px | Gain |
|---|---:|---:|
| No ranking | 0.847 | 0 |
| Lower endpoint confidence | 0.852 | −0.01 [−0.07, 0.04] |
| Cutoff margin | 0.837 | 0.02 [−0.03, 0.07] |
| Evidence score | 0.802 | 0.100 [0.068, 0.132] |
| Perfect ranking | 0.401 | 1 |

The protocol said evidence ranks precision if its gain is at least 0.10 with the interval above zero. The gain is 0.1004, so the rule is met at its edge and no more than that. The bar of 0.10 was set at the development value of 0.103. In plain terms, dropping half of the real spacings lowers their mean error from 0.847 to 0.804 px. The two simple baselines do not rank precision at all.

## Checks made after scoring

These were not in the protocol. [posthoc.py](posthoc.py) and [offset.py](offset.py) produce them.

- **Error uncapped, as the protocol words it.** 134 of the 3475 real spacings have an error above 2 px. Without the cap the evidence gain is 0.107 [0.074, 0.140], confidence −0.01 and the margin 0.03.
- **Nearest-neighbour spacings read short.** The signed difference between smoothed and reference spacing has a mean of −0.76 px and a standard deviation of 0.70 px on the held-out blocks. On the development blocks, measuring every detected lattice neighbour of a column gives a mean of +0.01 px after smoothing and +0.04 px raw. Taking only the nearest gives −0.57 px and −0.93 px. So the offset is a selection effect of the nearest-neighbour rule on noisy frames. Smoothing reduces it and does not remove it.
- **Offset removed.** With the error measured from each block's median signed difference, the mean error of real spacings is 0.554 px (8.6 pm). The evidence gain falls to 0.076 [0.038, 0.123], below the 0.10 bar. The margin reaches 0.049 [0.009, 0.091] and confidence 0.01 [−0.04, 0.06].

Taken together: the evidence score ranks the precision of real spacings a little, the size of that ranking depends on how the error is defined, and it should not be called robust.

## Checks that were registered

- **Cap of 1 px and 3 px.** Evidence stays ahead of confidence by 3.5% and 10.0%, and of the margin by 2.0% and 4.8%. The conclusion against confidence depends on the cap: at 1 px it would miss the 5% rule.
- **Binary form** (false, or error above 1.5 px; 34.7% of spacings). Area under the ROC curve: evidence 0.859, margin 0.834, confidence 0.786, shipped tool 0.735.
- **Vasudevan and Duscher, one block, no interval.** 250 measurable spacings, 15 false. AURC 0.634 for evidence, 0.658 for confidence and 0.658 for the margin. Real spacings only: gain 0.09 for evidence and about zero for both baselines.

## Limits

- The held-out blocks are not blind. They were scored twice before for a different outcome, and the evidence score was designed on this series.
- One series carries the result and one block of a second series agrees in direction. Both are bulk SrTiO₃. Particles, interfaces and defects were not tested.
- The reference is the mean of 20 noisy frames. Scan distortion within a single frame counts as error here, and no score built from local intensity can see it.
- The registered error includes the nearest-neighbour offset described above. It was found after scoring.
- The cap and the 2 px loss for a false spacing are choices. The registered sensitivity check shows how far they move the result.
- Nothing here says the score should be used to filter measurements on a new instrument. It says what the score can and cannot separate on these frames.

## Reproduce

```
python -E -B verify.py
```

checks the lock and rebuilds `results.json` byte for byte from `rows.json`. To score the frames again, set `ZHANG118` and `VASUDEVAN118` as in [repeat-118](../repeat-118/README.md) and run `python -E -B run.py`, then `python -E -B analyze.py`. `python -E -B figure.py` redraws the figure. In panel b the dashed line is the uncapped mean error, 0.859 px. Development rows from blocks 1 and 2 are in `dev_rows.json`.
