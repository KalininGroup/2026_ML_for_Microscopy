# Three hard questions about the four checks

**1. The closest earlier method catches 20-21% of our artifacts, against 92%, because it does not look at the shape of a curve.
2. Against bad readings with a normal shape our checks are weak: 17% caught. The earlier method catches more of them.
3. Measuring again still helps when repeats vary by 20%.**

Same 400 new scans as the README's table (seeds 100-199, four strategies, 50 measurements). `src/novelty.py` was not changed.

## 1. The closest earlier method

[Ahmed, Bukkapatnam, Botcha and Ding](https://arxiv.org/abs/2112.00600) (first posted in 2021) ask our question for manufacturing
experiments: is a surprising reading a discovery or a bad reading? We found their paper on Dec 16, after building our checks.

| Step | Ahmed et al. | Ours |
|---|---|---|
| What is odd? | A reading outside the model's 95% interval (1.96 standard deviations) | A reading more than 3 standard deviations off, **or a curve with a wrong shape** |
| First reaction | Measure one point close by | Measure one or two neighbours |
| The new point is odd too | Keep both, go on measuring there until nothing surprises | Keep both, measure four more points around it |
| The new point is normal | Throw the first reading away | **Measure the first point again**; throw it away only if it does not repeat |
| A tip that stays weak | Not covered; they name drift as a limit | **Go back to two earlier points** |
| What is tested | How good the map is, against other ways to choose the next point | **How many added artifacts are caught and how many real readings are lost**, and the map |

We wrote their rule into our loop (`surprise_rule` in `scripts/robustness.py`) and gave it the same artifacts, with their limit and with ours:

| Method | Artifacts caught, of 1,076 | Artifacts called novelty | Real readings thrown away, of 18,924 | Region confirmations | Map error | Against the four checks (± SE) |
|---|---|---|---|---|---|---|
| Their rule, limit 1.96 | 228 (21%) | 91 | 394 | 268 | 0.988 | +0.037 ± 0.011 |
| Their rule, limit 3 | 215 (20%) | 51 | 173 | 190 | 0.984 | +0.032 ± 0.010 |
| **Four checks** | 990 (92%) | 33 | 3 | 216 | 0.952 | - |

- Most of the difference is the shape check. A spike or a noise burst hardly moves the number we map, so a rule that only sees this
  number cannot notice it.
- The second difference is measuring again: it is the reason why we throw away 3 real readings and not more than a hundred.
- With the limit 1.96 their rule confirms more regions than we do (268 against 216).

This is our version of one part of their method, not their program. Two things differ: they take a small random step, we take the
nearest free pixel; and they always go to the point furthest from all others (our "spread"), while this table averages over four strategies.
With "spread" alone the picture is the same: 19% and 18% caught against 91%. Their paper never claims to find artifacts of these kinds.

## 2. A bad reading with a normal shape

We wrote the shape check knowing our four kinds of artifact. So we tried a fifth kind that it cannot see: one reading in which the whole curve
is multiplied by a random factor between 0.05 and 0.3, as if the tip had touched badly once. Again 5% of the readings.

| Method | Caught, of 1,060 | Called novelty | Real readings thrown away, of 18,940 | Map error | Against the four checks (± SE) |
|---|---|---|---|---|---|
| No checks | 0 | 0 | 0 | 1.010 | +0.034 ± 0.005 |
| Student-t weights | 966 (91%) | 0 | 1,874 | 0.928 | -0.048 ± 0.010 |
| Their rule, limit 1.96 | 430 (41%) | 91 | 385 | 0.968 | -0.007 ± 0.005 |
| Their rule, limit 3 | 290 (27%) | 35 | 138 | 0.984 | +0.008 ± 0.005 |
| **Four checks** | **175 (17%)** | 74 | 10 | 0.976 | - |

- **The 92% holds only for the four kinds of artifact we wrote the shape check for.** Of five other kinds that do change the shape we caught 38%
  ([regions and new kinds](regions-and-new-kinds.md)). Here only the surprise check can notice anything, and three standard
  deviations are a lot: with 50 readings the model is not sure enough to be surprised by most of these.
- The checks still throw away few real readings, and the map is a little better than without them.
- For the map, the Student-t weights are better here. They give little weight to 1,874 real readings, and they cannot say what is new.

For the Student-t weights, "caught" and "thrown away" count readings with less than half of the full weight, as in [simpler-methods.md](simpler-methods.md).

## 3. Repeats that vary

The simulator replays recorded curves, so a second reading is exactly the first one. A real microscope never does that. Here every reading is
multiplied by its own random factor with a typical size of 5%, 20% or 40%.

| Variation of every reading | Real lone points | of them still thrown away after measuring again | All real readings thrown away, of 18,924 | Artifacts caught, of 1,076 | Map error |
|---|---|---|---|---|---|
| none | 163 | 0 | 3 | 990 (92%) | 0.952 |
| 5% | 172 | 0 | 3 | 989 (92%) | 0.946 |
| 20% | 164 | 9 | 26 | 995 (92%) | 0.969 |
| 40% | 147 | 20 | 34 | 1,002 (93%) | 1.017 |

A "real lone point" is a real reading whose neighbours did not agree with it. Without the second reading all of them would be thrown away.
The README's 180 is the same idea counted in separate runs without this step, so the numbers differ a little.

## Limits

- One recorded sample and simulated artifacts. We chose the factor 0.05-0.3 and the sizes 5%, 20% and 40% ourselves.
- Section 3 assumes that the first voltage sweep does not change the sample. In some materials it does; then a real point may not repeat.

## Reproduce

From the repository root, with the package versions in [threshold.md](threshold.md) (about five minutes with eight workers):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/robustness.py --workers 8
python scripts/robustness.py --report
```

[Raw results](../results/robustness.csv): one row per scan and method. The script also prints one table per strategy. Seeds 0-19 were only used to
see that everything runs. "Four checks" in section 1 repeats the numbers of the README.
