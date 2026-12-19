Ensemble of 5 runs. Training mean (starter): 14.26 pp.

| Arm | MAE (pp) | Cost (× BSE low) | Random seeds 0–19 |
|---|---:|---:|---|
| fixed: bse_low | 8.7 | 1.0 |  |
| fixed: bse_low+se_low | 7.5 | 2.0 |  |
| fixed: bse_low+bse_high | 9.4 | 26.0 |  |
| fixed: bse_low+bse_high+se_low+se_high | 6.8 | 52.0 |  |
| random SE low on 1/4 | 8.6 | 1.2 | SD 1.0, range 6.7–10.2 |
| informed SE low on 1/4 (highest seed SD) | 7.9 | 1.2 | better than 15/20 random draws |
| random SE low on 2/4 | 8.6 | 1.5 | SD 1.1, range 6.6–11.1 |
| informed SE low on 2/4 (highest seed SD) | 6.6 | 1.5 | better than 20/20 random draws |
| random SE low on 3/4 | 7.8 | 1.8 | SD 1.0, range 6.0–9.9 |
| informed SE low on 3/4 (highest seed SD) | 7.4 | 1.7 | better than 13/20 random draws |
| random BSE high on 2/4 (starter arm) | 9.1 | 13.5 | SD 1.2, range 7.4–10.8 |
