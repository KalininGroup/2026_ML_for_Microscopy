# Method and reported results

## Measurement and routing

For each specimen-held-out fold, the code trains on eight regions from the other two specimens and evaluates four regions from the held-out specimen. The 12 regions contain paired low/high dwell BSE and SE views. The current method starts from the low-dwell BSE image.

The method builds three predictions: **A** is a fixed BSE-only predictor, **B** is a logistic model using 21 BSE features, and **C** is a logistic model using 46 combined BSE and SE features. It measures the area-fraction gap `d = 100 × |fraction(A) − fraction(B)|` and the fraction sensitivity `s` of A to its segmentation threshold. The routing rule is:

| Condition | Prediction | Requested views |
|---|---|---|
| `d ≤ 10 pp` | B | low BSE |
| `d > 10 pp` and `s ≤ 5 pp` | A | low BSE |
| `d > 10 pp` and `s > 5 pp` | C | low BSE, low SE |

The output includes a binary segmentation, carbide-area fraction, image-based risk score, acquisition sequence, and dwell-based cumulative cost. The evaluation also records per-region IoU, fraction error in percentage points, and per-specimen summaries.

## Reported evaluation

The twenty-seed tables in `results/recomputed/` report a mean area-fraction MAE of **2.676 pp** and mean IoU of **0.7886** for Adaptive SE. The method requests one additional low-dwell SE image among the 12 regions per seed and has a relative dwell-based cost of **1.0625×** compared with low BSE alone. All 12 regions receive an accepted measurement in the current evaluation.

`results/recomputed/budgets.csv` contains the acquisition-budget comparison. `results/recomputed/specimens.csv` gives the specimen-level metrics. The English chart and summary are in `reports/Adaptive_SE_Benchmark_English.pdf`.
