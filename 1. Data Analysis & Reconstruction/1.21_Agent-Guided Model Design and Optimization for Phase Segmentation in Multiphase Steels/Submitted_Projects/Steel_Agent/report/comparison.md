| Variant | Val mIoU | Test mIoU | Test IoU martensite | Test Dice martensite | Test frac. error MAE (pp) | Tries kept | Best try val mIoU | Human min | GPU min | LLM calls | LLM cost $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 baseline | 0.858 ± 0.002 | 0.884 ± 0.003 | 0.840 ± 0.003 | 0.913 ± 0.002 | 1.65 ± 0.20 | - | - | 0 | 30.9 | 0 | 0.00 |
| B1 human | 0.861 ± 0.002 | 0.889 ± 0.001 | 0.846 ± 0.001 | 0.917 ± 0.001 | 1.38 ± 0.14 | 2/8 | 0.861 | 915 | 96.0 | 0 | 0.00 |
| B2 agent | 0.862 ± 0.001 | 0.889 ± 0.002 | 0.846 ± 0.003 | 0.916 ± 0.002 | 1.09 ± 0.03 | 3/8 | 0.864 | 0 | 125.9 | 32 | 3.74 |
| B3 agent | 0.863 ± 0.001 | 0.889 ± 0.000 | 0.847 ± 0.000 | 0.917 ± 0.000 | 1.50 ± 0.07 | 3/8 | 0.867 | 0 | 103.9 | 32 | 2.01 |

Mean ± std over the final seeds (n = 3 per variant where complete). Val = 20 images, test = 7 images, each final model scored once on test. Tries kept = tries that beat the best so far (B0 at the start).
