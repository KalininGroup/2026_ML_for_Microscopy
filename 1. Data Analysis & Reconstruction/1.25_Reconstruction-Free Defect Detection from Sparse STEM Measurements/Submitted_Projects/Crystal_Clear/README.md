# IteraLattice — Challenge 1.25

## Reconstruction-free defect detection from sparse STEM

Submission assembly, 17 December 2026. **Incomplete: see SUBMISSION_STATUS.md before submitting.** Original notebooks and supplied results are preserved. No new experiments were run.

## Data and method

EMSeek WSe2: 107 experimental 1024 × 1024 images, 16,030 labelled defects. Source: https://huggingface.co/datasets/gary23ai/EMSeek (atomic_defects/WSe2). Image-group split: 75 training, 11 validation, 21 test. The detector fits a global periodic reference to measured coordinates, pools measured residuals and uses 19 features with a histogram gradient boosting classifier. No missing experimental intensities are reconstructed by the direct detector. Thresholds are chosen on validation images; matching tolerance is half the median training box (3.5 px). Reconstruction baselines receive the same measured pixels.

## Results

The team's solution document defines the 4-tile run as primary (84 test tiles, 809 defects) and the 16-tile run as robustness check (336 test tiles, 3,112 defects). The supplied loose CSV files match the main-run summary and run.json specifies four tiles; their shared provenance should still be confirmed by the team. The 16-tile archive is kept separate.

| Sampling | Main 4 tiles F1 (%) | All 16 tiles F1 (%) |
|---|---:|---:|
| 1.0% | 6.09 | 5.02 |
| 2.0% | 9.71 | 10.92 |
| 5.0% | 28.46 | 27.77 |
| 10.0% | 48.46 | 48.82 |
| 20.0% | 71.61 | 71.81 |
| 35.0% | 85.93 | 86.32 |
| 50.0% | 92.35 | 92.19 |
| fsh1 | 32.94 | 34.28 |
| fsh2 | 54.97 | 56.06 |
| fsh3 | 67.00 | 68.60 |

Both runs reach precision and recall ≥80% at 35% random sampling. Direct detection outperforms linear and Fourier rebuilding, while lattice rebuilding is generally stronger in F1 but slower. See the solution document and paired intervals for comparisons; inconclusive differences are not evidence of equivalence.

The dataset contains 15,415 blue and 613 green annotations plus two unmatched boxes. The supplementary subgroup slides and plots use the 16-tile run (3,001 type 0 and 111 type 1 test defects); do not confuse these with the main run (777 and 32). Physical defect identities are not established.

## Extensions

Adaptive sampling: unchanged supplied folder, 21 held-out images, three seeds, same pixel budget, frozen 4-tile models. Adaptive F1 is 45.9%, 69.6%, 79.7% at approximately 6.1%, 11.9%, 17.5% sampling. FFT targeting gives similar ML performance; adaptive vs FFT differences are inconclusive. Scanning is simulated. Classifier tuning is described in the team report but its scripts and raw outputs are not supplied. MoS2 transfer is prepared but not measured; injected vacancies would be synthetic, not real defect labels.

## Files and reproduction

- Root notebooks retain exact uploaded filenames and bytes. `Ch125_complete_solution (1).ipynb` corresponds to `Ch125_complete_solution.ipynb` in the report; `make_data_figures(1).py2.ipynb` corresponds to `make_data_figures.ipynb`.
- `results/`: supplied main-run numerical files. `results_all/`: complete supplied 16-tile results archive, without trained models.
- `Ch125_adaptive_sampling/`: original scripts, results, figures and slide. Follow its README; it needs the main-run FSHNet-pattern models.
- `figures/`: dataset figures, 16-tile subgroup analysis and loose result figures whose run provenance is not confirmed.
- `docs/`: original team solution document. `presentation/components_not_final/`: component slides and draft pitch, not the final deck.
- `supporting_scripts/`: original characterization scripts. `unverified_models/`: two supplied models of unconfirmed run provenance; do not load or mix with results until confirmed.

Create a separate working copy before running notebooks, to avoid overwriting archived results. Install dependencies from `requirements_unpinned.txt` (versions not verified). Place EMSeek data at `emseek/atomic_defects/WSe2/` with image, label and bbox directories. Open the main notebook in Jupyter; its original configuration uses four tiles and writes to results/. FSHNet requires PyTorch, OpenCV, Git and pretrained weights from https://github.com/icthrm/Sparse-Sampling-Reconstruction. Confirm exact dependency versions and checkpoint provenance. The original transfer notebook has local paths and missing preparation definitions; do not Run All until the team supplies a complete version and matching models. No transfer results are included.

Limitations: one material with real defect labels, simulated acquisition, global fit without local strain correction, poor very-low-budget performance, and limited minority-label counts. Processing time is not microscope acquisition time.

Prior work: https://arxiv.org/abs/2311.14936 (lattice-aware detection on full scans). See the team report and literature slides for context.
