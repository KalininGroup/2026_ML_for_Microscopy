# Results: all methods and policies (each specimen held out in turn)

| Policy | Slow scans (of 12) | Cost (µs/pixel) | MAE (pp) | MAE AsCast | MAE Q980_0h_WC | MAE Q980_9h_AC | Coverage (%) | Wrong stops (% of all) | Wrong stops (% of accepted) | IoU | Random: seeds 0-19, min–max MAE (different outcomes) | Random: all possible picks, min–max MAE | Random picks with a lower MAE than the choice in the row above |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bar to beat** | | | | | | | | | | | | | |
| Training-mean guess | 0 | 0.40 | 14.26 | 17.91 | 8.33 | 16.53 | 100 | 100 | 100 | – | – | – | – |
| **Starter: fitted threshold** | | | | | | | | | | | | | |
| Always fast scan | 0 | 0.40 | 20.06 | 17.66 | 29.61 | 12.90 | 100 | 75 | 75 | 0.45 | – | – | – |
| Quality gate | 6 | 5.40 | 22.35 | 19.69 | 33.67 | 13.69 | 100 | 92 | 92 | 0.47 | – | – | – |
| Random, same slow scans as the gate * | 6 | 5.40 | 20.52 | 17.19 | 31.67 | 12.69 | 100 | 79 | 79 | 0.47 | 19.26–21.77 (5) | 18.19–22.85 | 207 of 216 |
| Always slow scan | 12 | 10.40 | 20.97 | 16.71 | 33.72 | 12.48 | 100 | 83 | 83 | 0.50 | – | – | – |
| Quality gate + abstain | 6 | 5.40 | 50.90 | 50.90 | – | – | 8 | 8 | 100 | 0.13 | – | – | – |
| **Starter: Otsu threshold** | | | | | | | | | | | | | |
| Always fast scan | 0 | 0.40 | 15.67 | 15.41 | 18.87 | 12.72 | 100 | 75 | 75 | 0.48 | – | – | – |
| Quality gate | 6 | 5.40 | 15.09 | 15.28 | 18.18 | 11.81 | 100 | 75 | 75 | 0.52 | – | – | – |
| Random, same slow scans as the gate * | 6 | 5.40 | 15.04 | 15.35 | 18.71 | 11.06 | 100 | 71 | 71 | 0.52 | 14.43–15.62 (5) | 14.00–16.08 | 113 of 216 |
| Always slow scan | 12 | 10.40 | 14.41 | 15.28 | 18.54 | 9.40 | 100 | 67 | 67 | 0.57 | – | – | – |
| Quality gate + abstain | 6 | 5.40 | 35.33 | 51.05 | 19.61 | – | 33 | 33 | 100 | 0.30 | – | – | – |
| **Ours: measurement only (no decisions)** | | | | | | | | | | | | | |
| Darkness only (step 2) on the fast scan | 0 | 0.40 | 9.95 | 16.30 | 10.17 | 3.38 | 100 | 58 | 58 | 0.70 | – | – | – |
| Darkness + smoothness (step 3) on the fast scan | 0 | 0.40 | 11.37 | 7.06 | 5.84 | 21.23 | 100 | 58 | 58 | 0.58 | – | – | – |
| Darkness only (step 2) on the slow scan | 12 | 10.40 | 9.42 | 14.79 | 9.68 | 3.79 | 100 | 50 | 50 | 0.72 | – | – | – |
| Darkness + smoothness (step 3) on the slow scan | 12 | 10.40 | 4.52 | 5.05 | 5.31 | 3.21 | 100 | 17 | 17 | 0.66 | – | – | – |
| **Ours: decisions (fast scan: darkness only; slow scan: darkness + smoothness)** | | | | | | | | | | | | | |
| Always fast scan | 0 | 0.40 | 9.95 | 16.30 | 10.17 | 3.38 | 100 | 58 | 58 | 0.70 | – | – | – |
| Worry order, 1 slow scan per specimen | 3 | 2.90 | 5.29 | 4.74 | 7.51 | 3.63 | 100 | 50 | 50 | 0.74 | – | – | – |
| ↳ random, same slow scans | 3 | 2.90 | 8.59 | 13.49 | 8.95 | 3.34 | 100 | 48 | 48 | 0.69 | 5.97–10.24 (4) | 4.96–11.23 | 2 of 64 |
| ↳ best possible, same slow scans (uses the answers) | 3 | 2.90 | 4.96 | 4.74 | 7.51 | 2.64 | 100 | 42 | 42 | 0.76 | – | – | – |
| Worry order, 2 slow scans per specimen | 6 | 5.40 | 4.61 | 2.94 | 6.33 | 4.55 | 100 | 33 | 33 | 0.70 | – | – | – |
| ↳ random, same slow scans | 6 | 5.40 | 7.24 | 10.68 | 7.74 | 3.30 | 100 | 38 | 38 | 0.68 | 4.99–9.26 (5) | 3.73–10.75 | 23 of 216 |
| ↳ best possible, same slow scans (uses the answers) | 6 | 5.40 | 3.73 | 2.94 | 6.21 | 2.04 | 100 | 25 | 25 | 0.73 | – | – | – |
| Trust rule (one region at a time) | 7 | 6.23 | 6.03 | 7.38 | 7.51 | 3.21 | 100 | 50 | 50 | 0.71 | – | – | – |
| ↳ random, same slow scans | 7 | 6.23 | 7.61 | 10.68 | 8.95 | 3.21 | 100 | 38 | 38 | 0.66 | 5.05–9.71 (6) | 4.55–10.69 | 8 of 24 |
| ↳ best possible, same slow scans (uses the answers) | 7 | 6.23 | 4.55 | 2.94 | 7.51 | 3.21 | 100 | 33 | 33 | 0.69 | – | – | – |
| Worry order, 3 slow scans per specimen | 9 | 7.90 | 4.81 | 5.57 | 5.04 | 3.81 | 100 | 25 | 25 | 0.69 | – | – | – |
| ↳ random, same slow scans | 9 | 7.90 | 5.88 | 7.86 | 6.53 | 3.25 | 100 | 27 | 27 | 0.67 | 4.24–8.50 (4) | 3.24–9.51 | 20 of 64 |
| ↳ best possible, same slow scans (uses the answers) | 9 | 7.90 | 3.24 | 2.41 | 5.04 | 2.29 | 100 | 8 | 8 | 0.69 | – | – | – |
| Always slow scan | 12 | 10.40 | 4.52 | 5.05 | 5.31 | 3.21 | 100 | 17 | 17 | 0.66 | – | – | – |

- MAE: |measured − correct| carbide area fraction in percentage points, over the regions that got an answer; averaged within each held-out specimen, then over the 3 specimens. Lower is better.
- Cost: dwell time × pixels for every scan taken (the fast scan is always taken first), divided by the pixels: µs of beam time per pixel. Fast scan 0.3 or 0.5 µs, slow scan 10 µs.
- Wrong stops: answers more than 5 pp off, as a share of all regions and of the regions that got an answer.
- \* and ↳ random rows: exact average over all random picks with the same number of slow scans per held-out specimen (so wrong stops can be fractions of a region).
- Random, seeds column: the starter's random procedure (budget_matched_random) for seeds 0-19, same seed in every fold. So the picks in the three specimens are tied together (with the same number of slow scans in every specimen, it is the same position in each), and the 20 seeds give only a few different outcomes (the number in brackets). Their range is narrower than what random picks can really give.
- Random, all possible picks: every way to place the same number of slow scans in each held-out specimen is tried by the script (for one slow scan per specimen: 4 × 4 × 4 = 64 picks). The columns give the lowest and the highest MAE among them, and how many picks have a lower MAE than the choice in the row above (the quality gate, the worry order or the trust rule). For our rows the lowest is the 'best possible' row.
- Starter: fitted threshold: the benchmark's own random run (seed 17) gives 19.48 pp.
- Starter: Otsu threshold: the benchmark's own random run (seed 17) gives 14.43 pp.
- ↳ best possible rows: the same number of slow scans per held-out specimen, given to the regions where the slow scan lowers the error most. This needs the answers, so it is a ceiling, not a method.
- Worry order (Alexander's step 8b): worry = max(nudge, disagree), both from the fast scan; the 1, 2 or 3 most worrying regions of each held-out specimen get the slow scan (its 4 regions are ranked together).
- Trust rule (step 6): one region at a time; slow scan if nudge > N or disagree > D. N and D are picked on the two training specimens, where at most half of the regions may get the slow scan.
- Our always fast / always slow rows are the measurement rows 'darkness only on the fast scan' / 'darkness + smoothness on the slow scan'. Our policy rows equal Alexander's results/trust_rule (scripts/save_trust_results.py), row by row (checked by scripts/plots_trust_rule.py), plus IoU.
- Our method never gives up (coverage 100%), by decision on Dec 16 (DECISIONS.md).
- Only 3 specimens: differences of a few pp between rows are within the spread of random luck.
- Made by scripts/plots_results_table.py from results/public, results/public_otsu and results/trust_rule_full. Do not edit by hand; rerun the script.
