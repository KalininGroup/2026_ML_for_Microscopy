| Method | Policy | Slow scans (of 12) | MAE (pp) | MAE AsCast | MAE Q980_0h_WC | MAE Q980_9h_AC | Cost (µs/pixel) | Coverage (%) | IoU | Wrong stops (% of all) | Wrong stops (% of accepted) | Random: seeds 0-19 (min-max) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ours | Always fast scan | 0 | 9.95 | 16.30 | 10.17 | 3.38 | 0.40 | 100 | 0.70 | 58 | 58 | – |
| Ours | Worry order, 1 slow scan per specimen | 3 | 5.29 | 4.74 | 7.51 | 3.63 | 2.90 | 100 | 0.74 | 50 | 50 | – |
| Ours | Random, same slow scans as: Worry order, 1 slow scan per specimen | 3 | 8.59 | 13.49 | 8.95 | 3.34 | 2.90 | 100 | 0.69 | 48 | 48 | 5.97-10.24 |
| Ours | Best possible (uses the answers), same slow scans as: Worry order, 1 slow scan per specimen | 3 | 4.96 | 4.74 | 7.51 | 2.64 | 2.90 | 100 | 0.76 | 42 | 42 | – |
| Ours | Worry order, 2 slow scans per specimen | 6 | 4.61 | 2.94 | 6.33 | 4.55 | 5.40 | 100 | 0.70 | 33 | 33 | – |
| Ours | Random, same slow scans as: Worry order, 2 slow scans per specimen | 6 | 7.24 | 10.68 | 7.74 | 3.30 | 5.40 | 100 | 0.68 | 38 | 38 | 4.99-9.26 |
| Ours | Best possible (uses the answers), same slow scans as: Worry order, 2 slow scans per specimen | 6 | 3.73 | 2.94 | 6.21 | 2.04 | 5.40 | 100 | 0.73 | 25 | 25 | – |
| Ours | Trust rule (one region at a time) | 7 | 6.03 | 7.38 | 7.51 | 3.21 | 6.23 | 100 | 0.71 | 50 | 50 | – |
| Ours | Random, same slow scans as: Trust rule (one region at a time) | 7 | 7.61 | 10.68 | 8.95 | 3.21 | 6.23 | 100 | 0.66 | 38 | 38 | 5.05-9.71 |
| Ours | Worry order, 3 slow scans per specimen | 9 | 4.81 | 5.57 | 5.04 | 3.81 | 7.90 | 100 | 0.69 | 25 | 25 | – |
| Ours | Random, same slow scans as: Worry order, 3 slow scans per specimen | 9 | 5.88 | 7.86 | 6.53 | 3.25 | 7.90 | 100 | 0.67 | 27 | 27 | 4.24-8.50 |
| Ours | Best possible (uses the answers), same slow scans as: Worry order, 3 slow scans per specimen | 9 | 3.24 | 2.41 | 5.04 | 2.29 | 7.90 | 100 | 0.69 | 8 | 8 | – |
| Ours | Always slow scan | 12 | 4.52 | 5.05 | 5.31 | 3.21 | 10.40 | 100 | 0.66 | 17 | 17 | – |
| Starter Otsu | Always fast scan | 0 | 15.67 | 15.41 | 18.87 | 12.72 | 0.40 | 100 | 0.48 | 75 | 75 | – |
| Starter Otsu | Quality gate | 6 | 15.09 | 15.28 | 18.18 | 11.81 | 5.40 | 100 | 0.52 | 75 | 75 | – |
| Starter Otsu | Random, same slow scans as: Quality gate * | 6 | 15.04 | 15.35 | 18.71 | 11.06 | 5.40 | 100 | 0.52 | 71 | 71 | 14.43-15.62 |
| Starter Otsu | Always slow scan | 12 | 14.41 | 15.28 | 18.54 | 9.40 | 10.40 | 100 | 0.57 | 67 | 67 | – |
| Starter Otsu | Quality gate + abstain | 6 | 35.33 | 51.05 | 19.61 | – | 5.40 | 33 | 0.30 | 33 | 100 | – |

Bar to beat (training-mean guess): 14.26 pp.
MAE over accepted regions: averaged within each held-out specimen, then over specimens.
Random rows: exact average over all random picks with the same number of slow scans per specimen as the policy named (so wrong stops can be fractions of a region).
Best possible rows: the same number of slow scans per specimen, given to the regions where the slow scan lowers the error most. Needs the answers, so it is a ceiling, not a method.
Wrong stops: accepted regions more than 5 pp off, as a share of all regions / of accepted regions.
\* Starter Otsu, Random, same slow scans as: Quality gate: benchmark seed 17 alone: 14.43 pp.
Made by scripts/plots_tradeoff.py. Do not edit by hand; rerun the script.
