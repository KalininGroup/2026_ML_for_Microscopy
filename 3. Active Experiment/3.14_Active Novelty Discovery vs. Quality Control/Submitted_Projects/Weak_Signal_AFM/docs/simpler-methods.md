# Do the four checks earn their measurements?

**For the map alone, no. A model that gives little weight to odd readings makes an equally good map without any check or extra
measurement. The checks are worth their cost for the question of challenge 3.14: they say which odd point is new and which is
an artifact, they confirm regions, and they throw away almost no normal curve.**

We ran the same 400 new scans (seeds 100-199, four strategies, 50 measurements, the same added artifacts) with simpler methods:

- **Shape check only.** A curve with a wrong shape is left out. Nobody asks the neighbours and nothing is measured again.
- **Student-t and Huber weights.** No checks. The model predicts every reading from the others. The further a reading is from
  that prediction, the less weight it gets, and the model is fitted again (four rounds). Example: a reading 8 standard deviations
  away gets the weight 0.07 (Student-t) or 0.17 (Huber). We used the usual textbook values and did not tune them. The idea is not ours: see
  [Martinez-Cantin et al.](https://arxiv.org/abs/1707.05729) for Student-t and [Algikar and Mili](https://arxiv.org/abs/2301.07858) for
  Huber. Our version is simpler than theirs.

| Method | Artifacts caught, of 1,076 | Normal curves thrown away | Real readings lost in the three regions | Regions confirmed (given / conducting / insulating) | Extra measurements per scan | Map error | Against the four checks (± SE) |
|---|---|---|---|---|---|---|---|
| No checks | 0 | 0 | 0 | - | 0 | 1.040 | +0.088 ± 0.012 |
| Shape check only | 1,068 (99%) | 111 | 0 | - | 0 | 0.969 | +0.017 ± 0.009 |
| Huber weights | 458 (43%) | 1,177 | 520 of 1,269 | - | 0 | 0.955 | +0.003 ± 0.011 |
| Student-t weights | 547 (51%) | 1,858 | 617 of 1,204 | - | 0 | 0.932 | -0.020 ± 0.011 |
| **Four checks** | 990 (92%) | 3 | 0 of 1,939 | 142 / 46 / 28 | 5.1 | 0.952 | - |

The two weighted models do not throw readings away. In their rows, "caught" and "lost" count the readings with less than half of the full weight.

## What we learned

- **The neighbours and the second reading do three things.** Compared with the shape check alone they save normal curves (111 → 3), confirm
  216 regions instead of none, and put more real readings inside the three regions (1,344 → 1,939).
- **They also cost something.** About 5 of 50 measurements go to checking, 78 fewer artifacts are caught (1,068 → 990), and the insulating
  region is reached a little less often (198 → 184 of 400 scans).
- **Their effect on the map depends on the strategy.** The map error of the four checks is lower with spread (by 0.048 ± 0.010) and ucb
  (by 0.050 ± 0.025), about the same with random, and higher with uncertainty (by 0.020 ± 0.008).
- **The Student-t model has the lowest map error** but the difference to our checks is small (0.020 ± 0.011, less than two standard errors).
  It gives little weight to half of the real readings in the regions (with spread 260 of 272): to this model, something new
  looks the same as an artifact. It suits someone who only needs the map.
- **Inside the three regions the Student-t map is the worst of all:** its error there is 2.84, against 2.63 without checks and 2.29 with the four
  checks ([regions and new kinds](regions-and-new-kinds.md)).

## Another voltage range

We map the mean current from 1.0 to 1.25 V. 85 of the 2,500 recorded curves shoot up after about 1.1 V, inside this range. We repeated the
comparison with 0.8 to 1.05 V, below the jump. The result is the same: 994 of 1,076 artifacts caught (92%), no normal curve
thrown away, 133 / 48 / 22 regions confirmed, and a map error 0.068 ± 0.012 lower than without checks (0.974 against 1.042). The
map errors of the two ranges cannot be compared directly, because each range has its own true map.

## Limits

- One recorded sample, and our own simulated artifacts. A spike or a noise burst hardly changes the number we map
  ([details](isolation-forest.md)), so on this data the map error mostly shows how a method handles lost contact.
- We wrote the shape check knowing the four kinds of artifact. The weighted models know nothing about them. With a fifth kind that keeps the
  normal shape, the Student-t weights do better than our checks ([robustness.md](robustness.md)).
- A weighted model together with our checks is no clear win: [regions and new kinds](regions-and-new-kinds.md#our-checks-and-the-robust-model-together).

## Reproduce

From the repository root, with the package versions in [threshold.md](threshold.md):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/simpler_methods.py
python scripts/simpler_methods.py --report
```

[Raw results](../results/simpler.csv): one row per scan and method. The script also prints one table per strategy. Seeds 0-19 were only
used to see that everything runs. "No checks" and "four checks" repeat the numbers of the README.
