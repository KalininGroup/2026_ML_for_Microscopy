# Our checks against an isolation forest

**A standard outlier detector catches more of the added artifacts when we give it our own shape numbers (98% against
92%), but it throws away 359 real readings where our four checks throw away 3. On the raw curves it works
badly: it catches 55% and throws away three quarters of the readings in the regions we want to find. The map error does
not tell the methods apart.**

An isolation forest gives every curve a score for how easy it is to separate from the others. Example: 49 curves rise
smoothly and one has a spike. A few random cuts separate the spike curve, so it gets a high score. A curve from our
hidden region with 20 times the current is also easy to separate, and the forest cannot say which of the two is the
error. Our checks ask the neighbours and measure again.

The idea comes from Bulanadi et al. ([arXiv 2508.20254](https://arxiv.org/abs/2508.20254), see the
[Valency log](valency-log.md)). They use the score to choose where to measure next. We use it to throw curves away, so
this is not a test of their method.

![Artifacts caught against real readings thrown away](../results/isolation.png)

## The comparison

Both methods get the same 400 new scans (100 for each of the four strategies): the same starting points, 50 measurements per
scan, and an artifact of the same kind at the same measurement. The forest looks at the 50 curves after the scan, throws some away,
and we make the map again from the rest. Our checks work during the scan and pay for their extra measurements from the same 50.

We chose what the forest sees and its limit on the 80 old scans (seeds 0-19) only. The rule: catch as many artifacts as our
checks did there (173 of 180) and throw away as few real readings as possible. That gave our four shape numbers (trend, points at the
maximum, noise, largest jump) and a limit of 0.614; scikit-learn's automatic limit is 0.5.

| Method, on the 400 new scans | Artifacts caught, of 1,076 | Real readings thrown away, of 18,924 | of them in one of the three regions, of 1,334 | Map error | Against our checks (± SE) |
|---|---|---|---|---|---|
| No checks | 0 | 0 | 0 | 1.040 | +0.088 ± 0.012 |
| Forest, raw curve, automatic limit | 591 (55%) | 3,103 | 997 | 0.942 | -0.010 ± 0.010 |
| Forest, logarithm of the curve, automatic limit | 661 (61%) | 3,373 | 915 | 0.979 | +0.027 ± 0.012 |
| Forest, curve divided by its range, automatic limit | 829 (77%) | 2,637 | 161 | 1.003 | +0.051 ± 0.012 |
| Forest, our shape numbers, automatic limit | 1,076 (100%) | 1,603 | 133 | 0.983 | +0.031 ± 0.010 |
| **Forest, our shape numbers, chosen limit** | 1,058 (98%) | 359 | 15 | 0.958 | +0.006 ± 0.009 |
| Our shape check alone, after the scan | 1,068 (99%) | 110 | 0 | 0.955 | +0.003 ± 0.009 |
| **Our four checks** | 990 (92%) | 3 | 0 | 0.952 | - |
| Removing exactly the added artifacts (uses the answer) | 1,076 (100%) | 0 | 0 | 0.954 | +0.002 ± 0.009 |

A real reading is a recorded curve without an added artifact. The three regions are the given spot and the
two we hid. Our four checks made 18,924 real readings too, at partly other pixels. The script also prints the forest with a fixed share (the top 5% of each scan) and with the shape numbers plus the current.

## What we learned

- **The raw curve is the wrong input.** There the forest mostly sees how large the current is. A spike or a noise burst hardly changes that,
  but a hidden region does: with the automatic limit the forest throws away 997 of the 1,334 real readings in the three regions.
- **With our shape numbers the forest is a good artifact detector.** At the same number of artifacts as our checks (993, with the limit
  set on the new scans themselves, which helps the forest) it still throws away 229 real readings.
- **What it loses are mostly rare recorded curves.** 273 of its 359 are curves that shoot up after about 1.1 V; 85 of the 2,500
  recorded curves do. 110 of the 273 are one pixel, (35, 27): its current falls before it shoots up, and it is the only recorded curve our
  shape check flags. We do not know whether these curves are a real effect or an error in the recording; a detector that throws
  them away never lets us find out.
- **Our shape check alone catches more than our four checks** (1,068 against 990). The other checks keep a point when they are not sure, and
  some of those are artifacts. In return real readings are not lost (3 instead of 110; all 110 are that one pixel) and a region can be
  confirmed as novelty, which neither the forest nor the shape check can do. Inside the loop the shape check alone does about the same
  ([simpler methods](simpler-methods.md)).
- **The map error does not separate the methods.** Even removing exactly the added artifacts gives 0.954. One reason: the number we map
  (the logarithm of the current) differs by 0.29 between pixels (SD), and a spike changes it by 0.00, a noise burst by 0.03
  and a flat top by 0.23 (medians). Only lost contact changes it a lot (2.32). The difference to the forest depends on
  the strategy: with spread our checks are better than the forest (by 0.053 ± 0.010); with the other three the difference is within about two
  standard errors.

## Limits

- The artifacts are our own simulation, and we wrote the shape numbers knowing the four kinds. An artifact of another kind could
  look normal to both methods.
- The shape check's thresholds were set on the same 2,500 recorded curves. That helps our checks.
- The forest ran after the scan, so artifacts could still mislead the choice of the next point. We did not try it inside the loop.
- We tried five inputs and one detector, on one sample. Another detector or input could do better.

## Reproduce

From the repository root, with Python 3.13, NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1 and mexpsimu 0.1.1:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/isolation_baseline.py
python scripts/isolation_baseline.py --report
```

[Raw results](../results/isolation.csv): one row per scan and input. Use the same package versions as for
[the threshold sweep](threshold.md), because our checks' numbers come from its file. With scikit-learn 1.10.0 some
uncertainty scans choose other pixels; a full run there chose the same setting and gave 1,058 caught and 362 thrown away.
