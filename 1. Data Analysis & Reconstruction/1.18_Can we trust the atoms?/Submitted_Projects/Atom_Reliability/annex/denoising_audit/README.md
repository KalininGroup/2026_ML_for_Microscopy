# Annex: denoising and per-atom audit (notebook 01)

A separate line of work by Diego Hernan Loza Fernandez (team Tilcayos). It is **not part of the frozen method** in the repository root; it is kept here as an earlier exploration.

## What it does
- **Two denoisers**, ResUNet and NAFNet, trained on `ladder` pairs and evaluated with the official finder (`src/trustatoms/models.py`, `train.py`, `evaluate.py`).
- **A per-image audit** of the detections (`src/trustatoms/audit.py`): Patterson-function descriptors with a one-class SVM, raw-image support as a detectability floor, and Delaunay-based checks for phantom columns in lattice holes.
- The notebook `notebooks/01_denoising_y_auditoria.ipynb` is the original Colab run of 16 Dec 2026, in Spanish, kept as an experiment log.

## Results reported by the author
`results/nb1_ladder_test_comparison.csv`, 252 images of the `ladder` **test** split, same official finder:

| Method | F1 | Precision | Recall | Mean error (px) |
|---|---:|---:|---:|---:|
| Raw | 0.843 | 0.766 | 0.936 | 0.728 |
| Gaussian (official baseline) | 0.969 | 0.991 | 0.948 | 0.454 |
| NAFNet | 0.975 | 0.996 | 0.955 | 0.321 |

`results/nb1_experimental_baseline.json`: the official Gaussian baseline on the 10 experimental images (F1 0.927, 0.261 px).

## Caveats
- **The `resunet` row of the CSV duplicates NAFNet**: the notebook evaluated the NAFNet weights twice. There is no valid ResUNet number here. The bug is fixed in `src/trustatoms/evaluate.py`; the notebook keeps its original output.
- These numbers were measured on part of the `ladder` test split and on the experimental images **before** the main method was frozen; this is declared in `WRITEUP.md`, section 12, in the repository root. They played no part in choosing AtomDuo.
- The audit gives a per-image warning with a fixed threshold, not a calibrated probability; its Delaunay check assumes a lattice, and the raw image is used as a detectability floor, not as ground truth.
- A peak is a projected column, not a single atom; a missing peak does not prove a vacancy.

## Use
Requires the challenge starter (`atoms_challenge`) and the `ladder` dataset; see the setup cell of the notebook. Dependencies: `numpy`, `scipy`, `pandas`, `torch`, `scikit-learn`, `matplotlib`.
