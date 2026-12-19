# Held-out evaluation results (run ONCE, 2026-12-16 ~00:55, according to FROZEN-PLAN.md)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and statuses are unchanged.

Trains on 2 specimens and tests on the third. 12 regions. Error in pp (lower is better).

| Method | AsCast | Q980_0h | Q980_9h | Mean | Cost | Role |
|---|---|---|---|---|---|---|
| Constant (training mean) | 17.91 | 8.33 | 16.53 | 14.26 | — | control |
| **B, cheap BSE** | 14.85 | 4.53 | 16.07 | **11.82** | 1× | **primary** |
| B, expensive BSE | 17.04 | 3.74 | 12.61 | 11.13 | 25× | secondary |
| Unsupervised (GMM) | 19.38 | 10.42 | 6.21 | 12.01 | 1× | secondary |
| Unsupervised, average per specimen | 8.55 | 8.33 | 4.65 | 7.18 | 1× | preregistered, see warning |
| B cheap, average per specimen | 14.85 | 8.33 | 16.07 | 13.08 | 1× | control for the average |

Starter controls: always low 15.67 · always high 14.41. Wrong stops (tolerance 5 pp): B 0.75; unsupervised 0.58.

## How to read it (citing this is mandatory)
- **B (primary) improves on the constant in the 3 specimens** (11.82 vs 14.26). Even so, it predicts almost the same in all the regions (deviation 2 to 5 points).
- **The held-out evaluation is not independent:** the labels of the 3 specimens had already influenced the choice of B.
- **The 7.18 is NOT a new confirmation.** The unsupervised method hardly uses the training (the random forest only chooses the cluster), so
  its held-out predictions give the same numbers as the internal ones, where the idea was discovered. The written protocol (preregistration) could not fail and adds no extra evidence.
  Moreover, it assumes knowing that the 4 images are from the same specimen, and it is an estimate of the specimen's level, not of each region.
- effective n = 3: no significance tests. No decision rule beat chance.
