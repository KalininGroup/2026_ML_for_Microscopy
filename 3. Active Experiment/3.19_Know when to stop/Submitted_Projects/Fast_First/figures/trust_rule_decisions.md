# Our method: decisions per region

Alexander's policies (scripts/save_trust_results.py, step 9), run with his own functions by
scripts/plots_trust_rule.py. Every number is from a held-out specimen; all settings, N and D
were picked on the other two specimens. The warning lights come from the fast photo only.

- Trust rule (step 6): one region at a time; buy the slow photo if nudge > N or disagree > D.
- Worry order (step 8b): worry = max(nudge, disagree); the K most worrying regions of each
  specimen get the slow photo (the 4 regions of a specimen are ranked together).

Fast = darkness only on the fast BSE photo (step 2). Slow = darkness + smoothness on the slow
BSE photo (step 3). Errors in pp; a decision cell shows the error of the answer that policy kept.

| Region | Nudge | Disagree | Worry (rank) | Fast error | Slow error | Trust rule | Worry 1 | Worry 2 | Worry 3 |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| AsCast_Detail_Nital | 2.6 | 33.7 | 33.7 (1) | 48.4 | 2.1 | **slow** (2.1) | **slow** (2.1) | **slow** (2.1) | **slow** (2.1) |
| AsCast_Detail_Vilella | 9.8 | 2.5 | 9.8 (3) | 0.1 | 10.6 | **slow** (10.6) | fast (0.1) | fast (0.1) | **slow** (10.6) |
| AsCast_Overview_Nital | 4.8 | 0.5 | 4.8 (4) | 6.7 | 4.6 | fast (6.7) | fast (6.7) | fast (6.7) | fast (6.7) |
| AsCast_Overview_Vilella | 7.2 | 15.0 | 15.0 (2) | 10.1 | 2.9 | fast (10.1) | fast (10.1) | **slow** (2.9) | **slow** (2.9) |
| Q980_0h_WC_Detail_Nital | 10.0 | 10.0 | 10.0 (3) | 8.2 | 3.0 | fast (8.2) | fast (8.2) | fast (8.2) | **slow** (3.0) |
| Q980_0h_WC_Detail_Vilella | 7.9 | 11.0 | 11.0 (2) | 7.8 | 3.1 | fast (7.8) | fast (7.8) | **slow** (3.1) | **slow** (3.1) |
| Q980_0h_WC_Overview_Nital | 24.1 | 6.9 | 24.1 (1) | 23.7 | 13.0 | **slow** (13.0) | **slow** (13.0) | **slow** (13.0) | **slow** (13.0) |
| Q980_0h_WC_Overview_Vilella | 8.3 | 2.6 | 8.3 (4) | 1.0 | 2.1 | fast (1.0) | fast (1.0) | fast (1.0) | fast (1.0) |
| Q980_9h_AC_Detail_Nital | 1.9 | 22.0 | 22.0 (2) | 1.0 | 4.7 | **slow** (4.7) | fast (1.0) | **slow** (4.7) | **slow** (4.7) |
| Q980_9h_AC_Detail_Vilella | 6.9 | 15.7 | 15.7 (4) | 3.8 | 1.4 | **slow** (1.4) | fast (3.8) | fast (3.8) | fast (3.8) |
| Q980_9h_AC_Overview_Nital | 3.5 | 30.5 | 30.5 (1) | 3.1 | 4.1 | **slow** (4.1) | **slow** (4.1) | **slow** (4.1) | **slow** (4.1) |
| Q980_9h_AC_Overview_Vilella | 3.3 | 20.6 | 20.6 (3) | 5.6 | 2.7 | **slow** (2.7) | fast (5.6) | fast (5.6) | **slow** (2.7) |

Trust rule limits, picked on the two training specimens (at most half of their regions may get the slow photo):

| Held-out specimen | N (nudge) | D (disagree) | Slow photos |
|---|---:|---:|---:|
| AsCast | 7.5 | 25 | 2 of 4 |
| Q980_0h_WC | 10 | 15 | 1 of 4 |
| Q980_9h_AC | 10 | 10 | 4 of 4 |

Averages (MAE in pp, per specimen then over the 3 specimens; every region accepted):

| Policy | Slow photos | MAE | Random, same photos: exact average | Random: seeds 0-19 (min-max) | Best possible (uses the answers) |
|---|---:|---:|---:|---:|---:|
| Always fast | 0 of 12 | 9.95 | – | – | – |
| Worry order, 1 per specimen | 3 of 12 | 5.29 | 8.59 | 5.97-10.24 | 4.96 |
| Worry order, 2 per specimen | 6 of 12 | 4.61 | 7.24 | 4.99-9.26 | 3.73 |
| Trust rule (one region at a time) | 7 of 12 | 6.03 | 7.61 | 5.05-9.71 | 4.55 |
| Worry order, 3 per specimen | 9 of 12 | 4.81 | 5.88 | 4.24-8.50 | 3.24 |
| Always slow | 12 of 12 | 4.52 | – | – | – |

Bar to beat (training-mean guess): 14.26 pp.
Made by scripts/plots_trust_rule.py. Do not edit by hand; rerun the script.
