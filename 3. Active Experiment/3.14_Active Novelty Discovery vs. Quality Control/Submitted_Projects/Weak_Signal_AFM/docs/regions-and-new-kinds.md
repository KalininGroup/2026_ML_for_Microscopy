# Where our map is better, and artifacts we did not plan for

**1. Inside the three regions we look for, our checks give the lowest map error. The robust model, whose map is slightly better overall, gives the
highest one there: it smooths away what is new.
2. The 92% holds for the four kinds of artifact we wrote the shape check for. Of five other kinds we catch 38%.
3. Our checks and the robust model together are no clear win.**

Same 400 scans as the README's table (seeds 100-199, four strategies, 50 measurements), and 400 more with seeds nobody had used
(200-299). `src/novelty.py` was not changed. We fixed the five kinds and the way to measure the error before we saw a result, and tuned nothing.

## 1. The map error inside the three regions

A model that gives little weight to odd readings (Student-t weights, no checks) has a slightly lower map error than our checks
([simpler methods](simpler-methods.md)). But it gave little weight to half of the real readings in the three regions. Example: everyone in a class
gets 60 points and one student gets 100. A model that takes the 100 for a mistake is right about the class on average and wrong about that student.

So we split the map: the 107 pixels inside the three regions (7% of the map) and the rest. All errors are divided by the spread of the whole true map.

| Method | Inside the regions, seeds 100-199 | seeds 200-299 | Outside, seeds 100-199 | seeds 200-299 | Whole map, seeds 100-199 | seeds 200-299 |
|---|---|---|---|---|---|---|
| No checks | 2.630 | 2.533 | 0.777 | 0.814 | 1.040 | 1.055 |
| Student-t weights | 2.842 | 2.835 | **0.524** | **0.538** | **0.932** | **0.942** |
| **Four checks** | **2.291** | **2.285** | 0.725 | 0.715 | 0.952 | 0.944 |

- **Inside the regions our error is lower** than with the Student-t weights by 0.551 ± 0.020 (seeds 200-299: 0.550 ± 0.021) and lower than without
  checks by 0.339 ± 0.031 (0.248 ± 0.022).
- **Outside the regions the Student-t weights are clearly better.** Most of the map is outside, so they also win slightly on the whole map.
- **All three errors inside the regions are large.** With 50 of 2,500 curves no method draws the regions well. Ours only loses less of them.
- There are two reasons: our loop measures more real readings in the regions (1,939 against 1,204), because it asks the neighbours and follows up,
  and it threw none of them away. The Student-t weights gave little weight to 617 of 1,204.

The order of the three methods is the same with every strategy, but the difference is much smaller with uncertainty and ucb:

| Strategy | No checks | Student-t weights | Four checks |
|---|---|---|---|
| random | 2.446 | 2.718 | 1.972 |
| spread | 2.505 | 2.931 | 1.906 |
| uncertainty | 2.919 | 3.034 | 2.780 |
| ucb | 2.650 | 2.686 | 2.505 |

## 2. Five kinds of artifact we did not plan for

We wrote the shape check knowing four kinds: spike, flat top, lost contact and noise burst. These five are new to it. Again 5% of the readings:

- **Contact lost midway:** from a random voltage on, only noise is left.
- **Gain step:** from a random voltage on, the current is 10% to 50% of what it should be.
- **Telegraph noise:** the current flips between the true value and 30% to 70% of it, every 3 to 10 points.
- **Hum:** a wave on top of the curve, 10% to 30% of its highest current.
- **Leak:** a current that grows in a straight line on top of the curve, at the end 0.5 to 2 times its highest current.

| Method | Caught, of 1,160 | Real readings thrown away | Contact lost midway, of 268 | Gain step, of 256 | Telegraph noise, of 224 | Hum, of 200 | Leak, of 212 |
|---|---|---|---|---|---|---|---|
| Student-t weights | 754 (65%) | 1,759 | 268 | 224 | 82 | 14 | 166 |
| Rule of Ahmed et al., limit 1.96 | 310 (27%) | 379 | 177 | 75 | 12 | 4 | 42 |
| Rule of Ahmed et al., limit 3 | 263 (23%) | 152 | 186 | 47 | 3 | 0 | 27 |
| **Four checks** | **443 (38%)** | **3** | 206 | 39 | 54 | 127 | 17 |

- **The 92% does not carry over to other artifacts.** With the unused seeds the result is the same: 356 of 916 (39%).
- A gain step and a leak leave a smooth, rising curve, so the shape check sees nothing wrong.
- The checks still throw away almost no real reading (3 here, 4 with the unused seeds), and the map error is still lower than without checks (0.950
  against 1.038).
- The rule of Ahmed et al. with the limit 1.96 confirms more regions than we do (260 against 214), but it throws away 379 real readings, 55 of them in
  the regions.
- On a real microscope, the shape check should be written again for the artifacts of that microscope.

For the Student-t weights, "caught" and "thrown away" count readings with less than half of the full weight, as in [simpler-methods.md](simpler-methods.md).

## Our checks and the robust model together

The scan, its measurements and its decisions stay as they are; only the final map is made with Student-t weights. We tried it with and without keeping
the full weight of the readings that the checks had confirmed. Seeds 100-199; the differences are against the four checks alone:

| Artifacts | Final map | Error inside the regions | Error of the whole map |
|---|---|---|---|
| The four kinds | Student-t weights | +0.211 ± 0.017 | -0.010 ± 0.006 |
| The four kinds | Student-t, confirmed readings kept | +0.137 ± 0.018 | +0.003 ± 0.005 |
| Bad readings with a normal shape | Student-t weights | +0.153 ± 0.019 | -0.050 ± 0.008 |
| Bad readings with a normal shape | Student-t, confirmed readings kept | +0.086 ± 0.019 | -0.040 ± 0.008 |
| The five new kinds | Student-t weights | +0.181 ± 0.016 | -0.027 ± 0.007 |
| The five new kinds | Student-t, confirmed readings kept | +0.121 ± 0.017 | -0.009 ± 0.006 |

With artifacts that our checks miss, the whole map gets better, but the regions always get worse. We keep the four checks as they are.

## Limits

- One recorded sample. Two of the three regions are our own, and we made up the five new kinds and their sizes.
- A real reading outside the three regions can also be something new; nobody has labelled the sample.
- Our Student-t model is simpler than the published ones, and we did not tune it. A better one may lose less of the regions.

## Reproduce

From the repository root, with the package versions in [threshold.md](threshold.md) (about eight minutes with eight workers):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/regions_and_new_kinds.py --workers 8
python scripts/regions_and_new_kinds.py --report
```

[Raw results](../results/regions-and-new-kinds.csv): one row per scan and method. The script also prints the tables for the unused seeds. Seeds 0-4 were
only used to see that everything runs.
