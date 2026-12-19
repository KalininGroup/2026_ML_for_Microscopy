<!-- triad-nav -->
[🏠 AFM TRIAD home](../../README.md) · [All projects](../README.md) · [2.10 SIMULATE](../challenge-2.10/README.md) · [1.12 ASSESS](../challenge-1.12/README.md) · **1.14 RECONSTRUCT**

# Challenge 1.14 — Force Curve Reconstruction: Evaluating Measurement Preservation in Undersampled AFM Force-Curve Reconstruction

**Official challenge 1.14:** *Force Curve Reconstruction* (Héctor Corte-León and Hans Gunstheimer, Nanosurf) · Microscopy Hackathon 3.
**Project:** Evaluating Measurement Preservation in Undersampled AFM Force-Curve Reconstruction (module **RECONSTRUCT** in AFM TRIAD).
**Status:** implemented, tested (45 tests) and statistically evaluated on all 9 official WaveMode NMA files; **offline subsampling study only** — no instrument acquisition-speed claim.

> **Project materials:** [Poster PDF](../../poster/TRIAD-Challenge-1.14-A0.pdf) · [Poster PNG](../../poster/TRIAD-Challenge-1.14-A0.png) · [2-page summary](../../docs/project-summaries/AFM-TRIAD-Challenge-1.14-Project-Summary.pdf) · [Figures](figures/) · [Notebook](notebooks/force_curve_reconstruction_walkthrough.ipynb) · [Code](src/) · [Docs](docs/)

![Challenge 1.14 results showcase](../../presentation/figures/showcase_1_14_force_recovery.png)

## 1. Scientific problem

High-speed WaveMode force spectroscopy generates large data cubes (here up to 262,144 curves × 612 samples per scan direction). Storing fewer samples per curve could reduce volume, but only if reconstruction preserves both the curve shape and the physical quantities extracted from it: **peak repulsive force** and **adhesion magnitude**. The question is how much data can be removed, which reconstruction method is appropriate, and where failures occur.

## Project materials (Challenge 1.14)

| Deliverable | Link |
|---|---|
| A0 poster | [PDF](../../poster/TRIAD-Challenge-1.14-A0.pdf) · [PNG](../../poster/TRIAD-Challenge-1.14-A0.png) |
| 2-page project summary | [PDF](../../docs/project-summaries/AFM-TRIAD-Challenge-1.14-Project-Summary.pdf) · [source](submission/PROJECT_SUMMARY.md) |
| Scientific contribution | [docs/SCIENTIFIC-CONTRIBUTION.md](docs/SCIENTIFIC-CONTRIBUTION.md) |
| Figure gallery | [figures/](figures/) |

## 2. Proposed solution

- **Data:** all 9 official Polymer WMNMA NHF files (4,947,850,798 bytes), 166–612 samples per wave period, two scan directions each. Calibrated WaveMode force is converted to nN from file metadata; no calibration constants were invented.
- **Grouped leakage-free evaluation:** each force map is split into four contiguous row bands. One band is held out; three bands supply PCA-training and validation curves. Across 9 files × 2 directions × 4 folds, every method/mask/fraction is scored on **73,728 held-out curves**.
- **Retained fractions:** 50%, 25%, 10%, 5% of samples per curve plus 100% identity.
- **Methods:** linear interpolation, PCHIP, natural cubic spline, and low-rank ridge-PCA (rank chosen from {4,8,12,16}; ridge from {1e-6,1e-4,1e-2,1e-1} on training-only validation curves).
- **Sampling masks:** (i) uniform grid including endpoints; (ii) training-derived D-optimal importance mask from pivoted QR of the training PCA basis. Test-curve values never select samples.

![Challenge 1.14 methodology](../../presentation/figures/methodology_1_14.png)

## 3. Representative actual results

Pooled held-out means across all strata (`results/summary_method.csv`; n = 73,728 curves per row):

| Retained samples | Method / mask | RMSE (nN) | nRMSE (%) | Peak-force MAE (nN) | Adhesion MAE (nN) |
|---|---|---|---|---|---|
| **5%** | Ridge-PCA, uniform | **0.369** | 2.32 | **0.143** | 0.413 |
| **5%** | Ridge-PCA, importance | **0.247** | 1.64 | 0.161 | **0.177** |
| **5%** | PCHIP, uniform | 0.912 | 6.31 | 0.436 | 0.425 |
| **5%** | Cubic spline, uniform | 0.950 | 6.43 | 0.342 | 0.395 |
| **10%** | Ridge-PCA, uniform | **0.182** | 1.24 | 0.111 | 0.140 |
| **10%** | Cubic spline, uniform | 0.188 | 1.73 | **0.093** | **0.056** |
| **25%** | Ridge-PCA, uniform | 0.162 | 0.96 | 0.107 | 0.126 |
| **25%** | Cubic spline, uniform | **0.0757** | 0.51 | **0.050** | **0.024** |

- At aggressive retention (5–10%), ridge-PCA clearly reduces curve RMSE; training-derived importance sampling further improves curve and adhesion accuracy at 5%.
- Cubic splines are better for physical measurements (peak force and adhesion) from 10% onward and achieve the lowest RMSE from 25% onward.
- Importance sampling is **not** uniformly helpful: cubic splines with importance weights have RMSE 3.57 nN at 5%.
- **Data reduction:** retaining 5%, 10%, 25% or 50% of samples corresponds to about **95.0%, 90.0%, 75.0% or 50.0%** raw int16 payload reduction (sample-count estimate).

## 4. Additional scientific results

- Representative original vs reconstructed curves at 25.3%, 10.2% and 4.8% retained samples are in [`figures/Fig02_force_curves.png`](figures/Fig02_force_curves.png) with source data [`figures/source_data/Fig02_force_curves.csv`](figures/source_data/Fig02_force_curves.csv).
- Curve reconstruction error vs fraction: [`figures/Fig03_error_vs_fraction.png`](figures/Fig03_error_vs_fraction.png); measurement accuracy: [`figures/Fig04_measurement_accuracy.png`](figures/Fig04_measurement_accuracy.png); baseline bars at 5%: [`figures/Fig05_baseline_comparison.png`](figures/Fig05_baseline_comparison.png).
- **Failure cases:** worst-RMSE held-out curve at 5% (PCA, uniform, file F03) has RMSE **7.03 nN**, much larger than the pooled mean. Sparse peak locations, sharp adhesion minima and ring-down regions can be badly reconstructed. Source data: [`figures/source_data/Fig06_failure_cases.csv`](figures/source_data/Fig06_failure_cases.csv), all 1,152 stored cases in [`results/failure_cases.csv`](results/failure_cases.csv).
- Per-file, per-stratum and paired comparison tables are in [`results/`](results/): `summary_by_file.csv`, `paired_comparisons.csv`, `eval_strata.csv`, `failure_cases.csv`, `data_size.csv`.

## 5. Validation

- **45 automated tests passed** (`python -m pytest tests -q`; final log 45 passed in 5.67 s).
- **All 9 official files** audited for shape, calibration metadata, approach/retract splitting and retained sample counts (`results/eval_metadata.json`, `docs/DATA_AUDIT.md`).
- **Leakage-free protocol:** grouped row-band hold-out; PCA basis, hyperparameters and importance masks are derived only from training bands; test curves never enter selection.
- **Metric consistency:** identical peak-force and adhesion definitions for original and reconstructed curves; pooled means, standard deviations, stratum standard errors and Fisher-z correlations are stored in `results/summary_method.csv`.
- **Poster and presentation consistency:** the displayed numbers were read from the same frozen tables; no algorithm or parameter was changed for presentation.

## 6. Reproduction

```powershell
cd challenges\challenge-1.14
..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\..\.venv\Scripts\python.exe run.py --describe
..\..\.venv\Scripts\python.exe -m pytest tests -q
..\..\.venv\Scripts\python.exe run.py --all
```

The evaluation expects the 9 official NHF files in the project data directory documented in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md); raw files are not included. Entry point: [`run.py`](run.py); source: [`src/force_recon/`](src/force_recon/); configs: [`configs/`](configs/).

## 7. Limitations and assumptions

- **Offline subsampling only:** acquisition speed-up or instrument memory savings were not tested on an AFM.
- **Calibrated WaveMode interaction force** is not independent quasi-static force spectroscopy; conclusions apply to this calibrated signal.
- **Worst-case curves fail** even when pooled mean error is small; a global pooled RMSE does not guarantee per-curve fidelity.
- **Fixed experimental cohorts and folds:** the grouped hold-out prevents within-map leakage but does not establish cross-probe or cross-laboratory generalisation.
- **Data reduction is a payload estimate** from retained int16 samples, not a full file-size or throughput benchmark.

## 8. Poster, presentation and technical documents

- **A1 landscape poster:** [`AFM-Force-Curve-1.14-A1.pdf`](../../presentation/posters/AFM-Force-Curve-1.14-A1.pdf) · [PNG preview](../../presentation/posters/AFM-Force-Curve-1.14-A1_preview.png)
- **Integrated poster and presentation:** [`presentation/PRESENTATION-INDEX.md`](../../presentation/PRESENTATION-INDEX.md) · [PPTX](../../presentation/AFM-TRIAD-Presentation.pptx) · [PDF](../../presentation/AFM-TRIAD-Presentation.pdf)
- **Technical docs:** [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md) · [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) · [`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/LIMITATIONS_AND_ASSUMPTIONS.md`](docs/LIMITATIONS_AND_ASSUMPTIONS.md) · [`docs/REFERENCES.md`](docs/REFERENCES.md) · [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)
- **Executed notebook:** [`notebooks/force_curve_reconstruction_walkthrough.ipynb`](notebooks/force_curve_reconstruction_walkthrough.ipynb)
- **Reproducible figure source:** [`presentation/source/make_figures.py`](../../presentation/source/make_figures.py); existing source CSVs are in [`figures/source_data/`](figures/source_data/).

## 9. References and acknowledgments

Héctor Corte-León and Hans Gunstheimer (Nanosurf), *Challenge 1.14: Force Curve Reconstruction*, Microscopy Hackathon 3 (2026). Official challenge repository: KalininGroup/2026_ML_for_Microscopy (MIT repository). Methods: Fritsch & Carlson (1980) PCHIP; Jolliffe (2002) PCA; Golub & Van Loan (2013) matrix computations. Reader verification: NSFopen 2.5.1 and Nanosurf Python 2.0.7. With thanks to the hackathon organisers, challenge proposers and open-source contributors.

---
[🏠 AFM TRIAD home](../../README.md) · [All projects](../README.md) · [2.10 SIMULATE](../challenge-2.10/README.md) · [1.12 ASSESS](../challenge-1.12/README.md) · **1.14 RECONSTRUCT**
