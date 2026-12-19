# Challenge 1.25: adaptive-sampling extension

Compares random, block, FFT-targeted and adaptive sampling on the 21 held-out WSe2 test images, at 6.1, 11.9 and 17.5 % of pixels, with 3 seeds. Every strategy measures the same number of pixels. Nothing was retrained. Scanning is simulated by picking pixels from finished images.

| Folder | Contents |
|---|---|
| slide | One results slide (PowerPoint with editable charts, and PDF) |
| figures | F1 and paired-gain figures: rule detector, and ML model (`_ml_`) |
| results_rule_detector | Rule detector, one fixed threshold (laptop run) |
| results_ml_model | Team ML model (4-tile run), thresholds chosen on 11 validation images |
| scripts | Code for the runs and figures |

In each results folder, `adaptive_results.csv` has one row per image, seed, budget and strategy. `adaptive_metrics.csv` has the F1 scores with 95 % intervals. `adaptive_paired_gain.csv` has the gains.

## Run it again
Needs numpy, scipy, pandas, pillow, matplotlib, scikit-learn and joblib. From the scripts folder:

    python run_adaptive.py --data PATH/WSe2 --split PATH/results/split.csv --images all --jobs 4
    python plot_adaptive.py results_adaptive
    python run_adaptive_ml.py --data PATH/WSe2 --results PATH/results --jobs 4
    python plot_adaptive.py results_adaptive_ml

`WSe2` holds `image/` and `bbox/`. `results` is the team results folder with `split.csv` and `model_direct_fsh1.joblib` to `model_direct_fsh3.joblib`.
