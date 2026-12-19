# Confidence feasibility check

For a fixed detector at one native law, with n issued maps and k wrong among them, use the one-sided Clopper–Pearson upper endpoint with upper tail 0.0125. A single method must qualify in all four native groups. At a target wrong fraction of 0.05, the smallest possible n is the first integer for which the probability of at most k errors in n independent trials is at most 0.0125. Monotonicity gives the same criterion as inverting the beta quantile. This matters more than the 20% useful threshold at 320 attempts per group.

| Errors | Minimum issued | Fraction of 320 |
|---:|---:|---:|
| 0 | 86 | 26.9% |
| 1 | 125 | 39.1% |
| 2 | 160 | 50.0% |
| 3 | 192 | 60.0% |
| 4 | 222 | 69.4% |

The limits assume independent synthetic parents within each law and fixed fitting and calibration. If the law is unknown or the distribution changes, this calculation does not guarantee safety. Other point estimators or data-dependent method selection need their own risk accounting.
