Ensemble of 25 runs. Training mean (starter): 14.26 pp.

| Arm | MAE (pp) | Cost (× BSE low) | Random seeds 0–19 |
|---|---:|---:|---|
| fixed: bse_low | 8.6 | 1.0 |  |
| fixed: bse_low+se_low | 4.3 | 2.0 |  |
| fixed: bse_low+bse_high | 5.9 | 26.0 |  |
| fixed: bse_low+bse_high+se_low+se_high | 6.2 | 52.0 |  |
| random SE low on 1/4 | 7.7 | 1.2 | SD 0.7, range 5.9–9.0 |
| informed SE low on 1/4 (highest seed SD) | 5.6 | 1.2 | better than 20/20 random draws |
| random SE low on 2/4 | 7.0 | 1.5 | SD 0.9, range 4.9–8.6 |
| informed SE low on 2/4 (highest seed SD) | 4.4 | 1.4 | better than 20/20 random draws |
| random SE low on 3/4 | 5.5 | 1.8 | SD 0.8, range 3.9–6.9 |
| informed SE low on 3/4 (highest seed SD) | 4.8 | 1.7 | better than 15/20 random draws |
| random BSE high on 2/4 (starter arm) | 7.4 | 13.5 | SD 0.4, range 6.4–8.2 |
