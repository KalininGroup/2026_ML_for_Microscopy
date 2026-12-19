# MaskTrust AI — evaluation report

Challenge 1.8 | SEM cryo-FIB lamella segmentation | 169 images, 676 masks, 7 batches

Dataset: Berger & Darrow, 2026, https://doi.org/10.5281/zenodo.24786597 (CC BY 4.0).

## Method
Candidate scoring from native-resolution boundary evidence, class morphology and inter-mask agreement. CatBoost pairwise ranker is the pre-specified primary; Random Forest, image/geometry-only ranker, consensus, training-only slot prior, uniform random and Dice regression are comparators.

## Out-of-fold results
|Method|Exact top-1|Exact equivalent|Selected macro Dice|
|---|---:|---:|---:|
|Random (expected)|25.00%|25.00%|0.9603|
|Slot prior|34.91%|34.91%|0.9671|
|Consensus|27.22%|27.22%|0.9857|
|Random forest|82.25%|82.25%|0.9964|
|Image+geometry ranker|69.23%|69.23%|0.9916|
|CatBoost ranker|83.43%|83.43%|0.9951|
|Dice regressor|46.15%|46.15%|0.9903|

## Interpretation
Primary minus consensus top-1: +56.21 percentage points. Exploratory paired batch bootstrap interval: 49.71 to 63.69 percentage points.
Dice-regression OOF MAE: 0.0143.

## Limitations
Seven batches are not proven independent specimens. The hidden organizer evaluation set has not been tested. Expert proofread identity is not necessarily unique when masks coincide. Rank scores are not calibrated probabilities; the coverage curve is descriptive. Generalization to new instruments and biological samples requires further validation. The upstream source dataset was not used. Final models were refit on all development labels; only out-of-fold results are benchmarks.

## Three-candidate extension
See `README.md` and `results/three_candidate_report.json` for the independent-reference scenario and its limitations.
