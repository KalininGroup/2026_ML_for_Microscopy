# How odd must a point be before we check it?

**A lower threshold confirms more of the hidden regions, but it also calls many more points elsewhere novelty. The map
error hardly changes. 2.5 is a reasonable choice when weak regions matter; the code keeps 3.**

The loop checks a point when its value is more than 3 standard deviations from the model's prediction. Example: the
model predicts 1.0 with a standard deviation of 0.1. With threshold 3 the loop checks values above 1.3 or below 0.7;
with threshold 2, above 1.2 or below 0.8. We ran thresholds from 2 to 4 and changed nothing else.

![Regions confirmed and novelty calls elsewhere, for each threshold](../results/threshold.png)

400 new runs per threshold (100 for each of the four strategies), 50 measurements per run, 5% of them with an added
artifact. Bars in the figure and ± in the table: one standard error, with the seed as the unit.

| Threshold | Regions confirmed: given / conducting / insulating, of 400 runs | Novelty calls outside the regions | Extra measurements per run (neighbours and repeats) | Follow-ups per run | Map error | Change against threshold 3 |
|---|---|---|---|---|---|---|
| 2 | 160 / 59 / 46 | 425 | 7.6 | 6.0 | 0.940 | -0.012 ± 0.006 |
| 2.5 | 151 / 52 / 40 | 219 | 6.0 | 4.2 | 0.950 | -0.002 ± 0.003 |
| **3 (used)** | 142 / 46 / 28 | 141 | 5.1 | 3.3 | 0.952 | - |
| 3.5 | 123 / 33 / 20 | 91 | 4.4 | 2.5 | 0.955 | +0.003 ± 0.003 |
| 4 | 121 / 27 / 13 | 61 | 4.0 | 2.1 | 0.955 | +0.003 ± 0.003 |

- **2.5 instead of 3:** 243 confirmed regions instead of 216, for about two more measurements per run (one for
  checking, one for follow-ups). Novelty calls elsewhere go from 141 to 219.
- **2 instead of 3:** 265 confirmed regions, but three times as many novelty calls elsewhere. The map error depends on
  the strategy: worse with random (+0.027 ± 0.008), better with ucb (-0.080 ± 0.022), little change with the other two.
- **Above 3:** 1.5 (3.5) or 2.3 (4) measurements per run saved, but only 176 or 161 confirmed regions.
- **The threshold is not the main limit.** Threshold 3 measured the conducting region in 168 of 400 runs and the
  insulating one in 184; the loop cannot confirm a region it never reaches. Even threshold 2 confirmed the
  conducting region in only 59 of the 163 runs that reached it.

## What the new runs say about the checks

At threshold 3 the checks caught 990 of the 1,076 added artifacts (92%) and discarded 3 of 18,924 normal curves. Our
first 80 runs gave 173 of 180 (96%) and none. The new runs are five times as many, so the README now uses them. All
three discarded curves are the same pixel, (35, 27), whose recorded current falls before it shoots up. Its first reading had an added
artifact; the second was the real curve, and the shape check flagged it.

## Limits

- A novelty call outside the three regions is not always wrong: the recorded sample has real variation of its own,
  and nobody has labelled it.
- One recorded sample. The best threshold can be different on another one.
- We show every threshold we ran. We did not change the default, so the README's and the other documents' numbers
  still hold.

## Reproduce

From the repository root, with Python 3.13, NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1 and mexpsimu 0.1.1 (with other
versions a few uncertainty runs choose other pixels):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/threshold_sweep.py
python scripts/report_threshold.py
```

[Raw results](../results/threshold.csv): one row per checked run. Seeds 0-19 are the runs we used while building the
checks (an earlier table of the README); they give that table again at threshold 3 and are only a check of the
code. The tables here and in the README use seeds 100-199, chosen before we ran them.
