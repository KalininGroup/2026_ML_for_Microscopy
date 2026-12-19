# What if the lab can inspect just one supplied site?

**Direct detection did not earn a recommendation over completion.** This simulation supplies 64 candidate positions. Each method receives 45 measurements at each site (2,880 per field) and may recommend one site or abstain. Two separate networks were fitted for this task. Field-wide search on [EMSeek](../study/science/EMSEEK.md) has a different input and inspection budget.

## What changed after calibration?

After the simulated imaging conditions changed from A to B, each method was evaluated on the same 1,024 single-defect fields and 1,024 intact fields. Local cutoffs used an additional 1,024 independent intact fields from condition B. The source-only rule kept the cutoff calibrated on condition A.

| Cutoff | Detector | Correct site / 1,024 | Intact alerts / 1,024 | Upper 95% alert bound |
|---|---|---:|---:|---:|
| Source only | Direct | 954 | 52 | 6.36% |
| Source only | Completion | 958 | 52 | 6.36% |
| Local | Direct | 914 | 30 | 3.95% |
| Local | Completion | 916 | 26 | 3.51% |

These exact one-sided bounds apply separately to each rule. The study required the upper bound to stay at or below 5%. Recalibrating on local blanks met that target for both detectors but cost each 40 or more correct detections. The 30 direct alerts here cannot replace the 50 alerts in 80 intact fields in the [separate noisy field-wide test](../study/science/data/transfer/summary.csv).

## Which control defines the interval?

The comparison rule was fixed in advance. Of the five controls, completion led on the observed locally calibrated panel with 916 correct sites. The four other controls were normalized intensity (540), linear (449), profile (160) and radial (121). Direct found 14 sites missed by completion and lost 16 that completion found. Its observed recall gap was −2/1,024, or **−0.20 percentage points**.

The archived 95% interval **[−1.27, +0.78] percentage points** is for **direct minus the highest recall among all five controls**. In each of 10,000 bootstrap draws, the analysis resampled the 1,024 positive fields together across all six methods and reselected the strongest control. Calibration and fitted models stayed fixed. The interval includes zero. Direct also raised four more intact alerts than the observed winner, so the [prespecified decision](decision.json) was `no_go`.

## What can be reproduced?

The [analysis source](train_eval.py) and [aggregate tables](summary.csv) describe the synthetic study. The root [table checker](../check_results.py) verifies the reported counts and observed comparison. The fitted weights, original per-field outcomes, checkpoint files and bootstrap draws are absent. The [paired counts](paired.csv) alone cannot reconstruct the joint bootstrap. Fitting afresh would be a new computational run. This code does not train or run the archived field-wide CNNs.

[Supplement table](../paper/sites.csv) · [Costs](costs.json) · [Software times](timing.csv) · [Study settings and limits](../study/CNN-METHOD.md)
