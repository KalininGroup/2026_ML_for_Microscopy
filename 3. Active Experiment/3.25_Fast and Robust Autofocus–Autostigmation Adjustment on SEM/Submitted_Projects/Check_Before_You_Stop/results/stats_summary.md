# Statistics: line search + verified stop (strict) vs line search and RL

Per-volume success, 10000 bootstrap resamples over volumes (seed 0). RL values: Zhang et al., in preparation.

## 5-fold CV

| Budget | Line search | Ours [95% CI] | Ours - line search [95% CI] | Better/worse/tied | Wilcoxon p | RL | Ours - RL [95% CI] |
|---|---|---|---|---|---|---|---|
| 50 | 0.787 | 0.869 [0.785, 0.938] | +0.082 [-0.029, +0.184] | 18/2/20 | 0.014 | 0.805 | +0.064 [-0.020, +0.133] |
| 25 | 0.128 | 0.657 [0.584, 0.729] | +0.529 [+0.463, +0.593] | 39/1/0 | 3.6e-12 | 0.661 | -0.004 [-0.077, +0.068] |

## Session split

| Budget | Line search | Ours [95% CI] | Ours - line search [95% CI] | Better/worse/tied | Wilcoxon p | RL | Ours - RL [95% CI] |
|---|---|---|---|---|---|---|---|
| 50 | 0.787 | 0.869 [0.786, 0.938] | +0.082 [-0.027, +0.184] | 18/2/20 | 0.014 | 0.730 | +0.139 [+0.056, +0.208] |
| 25 | 0.128 | 0.657 [0.584, 0.729] | +0.529 [+0.460, +0.595] | 39/1/0 | 3.6e-12 | 0.594 | +0.063 [-0.010, +0.135] |

Note: means are over volumes; the README session table averages over the 7 sessions, as the preprint does.
