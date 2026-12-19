# WSe2 — Dataset split

107 original EMSeek images, split by whole image.

| Subset | Images | Purpose |
|---|---:|---|
| Train | 75 | Learn defect-associated misfit patterns from labelled defects. |
| Validation | 11 | Select detection thresholds (best F1) and classifier settings in the tuning run, without using test images. |
| Test | 21 | Held-out evaluation: precision, recall, F1, localization error and runtime. |

Tiles from the same image must never appear in different subsets. This prevents evaluation on near-copies of training data. The test set is not used for fitting or threshold/hyperparameter selection. Multiple reported benchmark comparisons use the same held-out split.

Each subset contains image/ (original PNGs), label/ (PNG masks), and bbox/ (TXT annotations). See split.csv for the exact membership supplied by the team. Files are copied unchanged.

This is an organized archival copy, not the input layout expected by the original notebook (emseek/atomic_defects/WSe2/image, label, bbox). Keep that original dataset layout for reproduction. Check EMSeek redistribution terms before publishing images.
