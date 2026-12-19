## Per seed (mean ± SD over 5 seeds; held-out MAE in pp)

| Arm | Selection score (training only) | BSE low | BSE low + SE low | All four views | v2 stop rule @5 | v2 stop rule @10 | Spearman bound vs error |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 (scratch U-Net) | 11.09 | 25.8 ± 12.1 | 8.1 ± 1.3 | 6.3 ± 1.8 | 0/60 (0 wrong) | 11/60 (2 wrong) | 0.2 ± 0.1 |
| v4 A (MicroNet) | 10.09 | 10.2 ± 2.7 | 8.0 ± 1.2 | 7.8 ± 1.7 | 10/60 (5 wrong) | 38/60 (9 wrong) | 0.3 ± 0.1 |
| v4 B (ImageNet→MicroNet) | 9.26 | 5.1 ± 0.7 | 7.5 ± 1.1 | 13.8 ± 3.6 | 33/60 (5 wrong) | 49/60 (1 wrong) | 0.6 ± 0.1 |
| v4 C (MicroNet + shift pack), selected | 9.14 | 12.7 ± 4.7 | 6.5 ± 1.4 | 5.6 ± 1.8 | 7/60 (0 wrong) | 38/60 (3 wrong) | 0.5 ± 0.1 |

## 5-seed ensemble with the v4 decision layer (exact DP, lambda = 0.01; held-out)

| Arm | BSE low + SE low | All four | tau (pp) per fold | Spearman seed SD vs error | Accepted @5 | Accepted @7.5 | Accepted @10 (wrong, MAE of accepted, cost) |
|---|---:|---:|---|---:|---:|---:|---|
| v2 (scratch U-Net) | 7.0 | 5.8 | 3.0, 7.5, 7.7 | 0.52 | 0/12 (0) | 1/12 (1) | 2/12 (1, 10.1 pp, 1.3×) |
| v4 A (MicroNet) | 7.5 | 6.8 | 2.7, 5.4, 6.3 | 0.55 | 0/12 (0) | 1/12 (1) | 5/12 (0, 5.0 pp, 1.5×) |
| v4 B (ImageNet→MicroNet) | 7.4 | 11.0 | 3.0, 4.7, 5.1 | 0.64 | 0/12 (0) | 5/12 (0) | 9/12 (0, 2.9 pp, 1.5×) |
| v4 C (MicroNet + shift pack), selected | 5.7 | 5.0 | 2.0, 4.3, 4.7 | 0.71 | 0/12 (0) | 3/12 (0) | 5/12 (0, 1.0 pp, 1.6×) |
