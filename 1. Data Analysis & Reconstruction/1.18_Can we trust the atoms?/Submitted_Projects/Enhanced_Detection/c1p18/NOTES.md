# 1.18 Can we trust the atoms? (atomic-column finding with a reliability estimate)

**Scoring rule (organisers' scorer, `python -m atoms_challenge.cli evaluate`):** detections are matched to reference columns by Hungarian matching within 2 px; per image F1 and position error; an image counts as a success when F1 >= 0.8. Reliability is reported as failure rate versus coverage, accepting images most-confident first (the starter's `selective_curve`). Required: coordinates plus a per-image confidence in the prediction CSV contract (`image_id, x, y, confidence, image_confidence`), full-coverage results, and every evaluation image, failures included.

**Data:** ParticleLocSeg (Eliasson & Erni, npj Comput. Mater. 10, 168, 2024; Zenodo 10.5281/zenodo.10887716, CC BY 4.0), downloaded with the starter's CLI and not committed.
- Noise ladder `ladder-500`: validation split 96 scenes x 12 noise levels = 1,152 images (all development); test split 404 scenes, 4,848 images (held out). Noise levels are indexed by SSIM, 00 = cleanest.
- Experimental: 10 annotated HAADF-STEM images of supported nanoparticles, 702 reference columns (held out; no method or parameter choice used them).
- Optional U-Net only: the organisers' 10k-image synthetic training set (5.98 GB).

The starter (`DL4EM/michack3-trustworthy-atoms`) is unmodified; our code imports it.

## Reproduce
Linux or Google Colab, Python >= 3.10. No GPU needed except to retrain the U-Net.

**Quick (2-5 min on a CPU):** open `c1p18/trustworthy_atoms_final.ipynb` and run all cells. It reuses `~/michack3-trustworthy-atoms` if present, otherwise clones the starter, reruns the frozen pipeline on the 10 experimental images (1.3 MB download), scores them with the organisers' scorer and rebuilds the main figure. Synthetic test-split results are loaded from `results/`. On Colab, put this folder in Drive as `MyDrive/trustworthy-atoms-submission`, or edit `SUB` in the first cell.

**Full (about 45 min on a 24-thread CPU, 1 GB download):** copy `c1p18/ours/` into the starter checkout as `ours/` and run from the starter's root:
```
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source data/raw/simulated_SSIM_test_set.pkl --out data/prepared/ladder-500
# development (validation split)
python ours/trustatoms.py --data data/prepared/ladder-500 --split validation --out outputs/ours/ladder500-val
python ours/03_validation_analysis.py
python ours/04_confidence_model.py      # picks refinement settings, fits the confidence model, then FREEZES (outputs/ours/frozen)
# held-out evaluation, nothing tuned
python ours/trustatoms.py --data data/prepared/ladder-500 --split test --out outputs/ours/ladder500-test --enhancers raw,gauss1,bm3d
python ours/05_evaluate_frozen.py --run outputs/ours/ladder500-test --data data/prepared/ladder-500 --split test --out outputs/ours/final-ladder-test
python ours/trustatoms.py --data data/prepared/ladder-500 --split test --out outputs/ours/ladder500-test-sigma --enhancers gauss0.5,gauss1.5,gauss2
# experimental set
python ours/trustatoms.py --data data/prepared/experimental --split test --out outputs/ours/experimental --enhancers raw,gauss1,bm3d
python ours/05_evaluate_frozen.py --run outputs/ours/experimental --data data/prepared/experimental --split test --out outputs/ours/final-experimental
python ours/06_experimental_analysis.py
```
`ours/02_explore_noise_ladder.py` is the initial exploration on a 30-scene subset.

**Extensions (stress tests and the U-Net arm):** `bash ours/extras.sh` (edit its first lines if the starter is not at `~/michack3-trustworthy-atoms` or the conda env is not called `atoms`). It needs about 20 GB free; the U-Net trains on a GPU, keeps the best held-out epoch and stops after 90 min. The U-Net arm has its own frozen settings (`frozen-unet/`); the main frozen method is not touched. `ours/09_extras_report.py` writes one report of everything.

**Rescore any prediction file:**
```
python -m atoms_challenge.cli evaluate --data data/prepared/experimental --predictions results/final-experimental/predictions.csv --method "gauss1+adaptive|ours" --split test
```

## Method
1. **Finder:** the starter's finder, frozen (local maxima, threshold 0.25, min_distance 4, 5x5 centroid, 1-99 percentile normalisation).
2. **Enhancers:** none (raw), Gaussian sigma = 1, BM3D on Anscombe-transformed counts, and optionally a U-Net (7.8 M parameters, trained on the synthetic training set to output Gaussian blobs of sigma 1.5 at reference columns).
3. **Detect on the enhanced image, measure on the raw image:** a 2D Gaussian + background fit on the raw pixels gives each column's position, SNR and position uncertainty. An adaptive rule keeps the fit or the centroid (frozen: raw and gauss1 max_unc inf, max_disp 2.5 px; bm3d max_unc 0.3, max_disp 1.5 px).
4. **Label-free checks:** agreement between raw and enhanced detections (which columns the enhancer lost or added), fraction of columns with a good raw fit, fit SNR and position uncertainty.
5. **Image confidence:** logistic regression on 6 features (agree_f1, frac_raw_support, frac_fit_ok, median_snr, p10_snr, median_pos_unc), one model per enhancer, chosen with scene-grouped 5-fold CV on the validation split, then frozen (`frozen/frozen.json`, `frozen/confidence_models.joblib`).
6. **Protocol:** develop on validation, freeze, then run once on the test split and the experimental set. CIs are scene-bootstrap.

## Results
**Synthetic test split (404 scenes, 4,848 images).** Yield at 75 % coverage is the share of all images that are both accepted and successful when the most-confident 75 % are accepted (maximum 0.75).

| Method | F1 | Error (px) | Failures among 50 % most confident | Yield at 75 % coverage |
|---|---:|---:|---:|---:|
| Raw, starter confidence | 0.829 | 0.738 | 20.8 % | 0.575 |
| Gaussian, starter confidence | 0.956 | 0.461 | 4.4 % | 0.726 |
| Raw + fit, ours | 0.852 | 0.424 | 0.45 % | 0.740 |
| Gaussian + fit, ours | 0.956 | 0.386 | 0.17 % | 0.746 |
| BM3D + fit, ours | 0.960 | 0.349 | 0.17 % | 0.747 |
| U-Net + fit, ours (optional) | 0.993 | 0.266 | 0 % | 0.749 |

- The starter's confidence ranks failures badly: its most-confident 25 % of Gaussian images fail 6.9 % of the time, against 2.6 % overall. On sparse, low-count images its MAD noise estimate collapses (shown in simulation), which inflates the confidence.
- Smoothing is a trade-off: Gaussian sigma 0.5 -> 2 takes extra columns from 24,441 to 649 but missed columns from 22,172 to 48,495. At the cleanest level (00) raw beats Gaussian (F1 0.983 vs 0.975).

**Experimental (10 images, 702 columns).**

| Method | F1 | Error (px) |
|---|---:|---:|
| Raw, starter | 0.944 | 0.410 |
| Gaussian, starter (official route) | 0.927 | 0.261 |
| Raw + fit | 0.945 | 0.220 |
| Gaussian + fit | 0.927 | 0.203 |
| BM3D + fit | 0.940 | 0.208 |
| U-Net + fit (optional) | 0.960 | 0.182 |

- Raw + fit against the official Gaussian route: F1 +0.018 (bootstrap CI 0.009-0.026).
- Fitting on raw pixels with the same Gaussian detections lowers the error from 0.261 to 0.203 px.
- Relative to raw detection, Gaussian smoothing lost 28 real columns and BM3D 9; each gained at most 1. Of the raw detections an enhancer dropped, about 84 % (Gaussian) and 71 % (BM3D) were real columns. The median raw-to-enhanced shift of a kept column is 0.000 px.
- U-Net on real images: 23 columns gained and none lost relative to raw, 1 missed; 22 of its 27 detections without raw support were real.

**Stress tests (100 test scenes, all 12 noise levels).**
- Vacancies (atoms deleted by an elliptical fit followed by binomial thinning of their counts to background): share of deleted atoms detected as a column, pooled over levels: U-Net 66.9 % (48-79 % per level, falling with noise), raw 19.5 % (9-31 %, rising with noise), BM3D 3.3 %, Gaussian 1.6 %. The raw check flagged 75 % of the U-Net's fills.
- Vacuum: invented columns per 10k px: U-Net 0.14 (65 % flagged), raw 9.99.

## Failure case
Experimental image 00003 (main figure, panel b): Gaussian smoothing removes 6 real surface columns of a nanoparticle island (F1 0.899 against 0.944 for raw + fit); the raw-vs-enhanced check flags all six, and BM3D loses none. Dim interface columns are missed by every method, and columns at the image border count as extra because the reference labels exclude them.

## Limits
- None of the 10 experimental images fails, so the image-level confidence is untested on real failures.
- Synthetic noise levels are indexed by SSIM, not calibrated to electron dose.
- The U-Net is evaluated in-distribution on synthetic data, and its hallucination was measured only on synthetic vacancies: the experimental labels contain no vacancies.
- The experimental labels have a precision floor of about 0.2 px, so real-image error differences below that are not resolvable.
- Fitted position uncertainties underestimate the true error by 1.2-2.5x (Spearman about 0.6); they need calibration before use as error bars.
- The frozen finder sets a ceiling on recall for every enhancer.

## Files
| Path | Contents |
|---|---|
| `trustworthy_atoms_final.ipynb` | Final notebook: method, results, main figure, failure case, interpretation |
| `ours/trustatoms.py` | Core module: frozen finder, enhancers, raw-image Gaussian refinement, label-free checks, parallel runner |
| `ours/02_*` to `ours/09_*`, `ours/*.sh` | Exploration, validation analysis, confidence model and freezing, frozen evaluation, experimental analysis, U-Net, stress tests, extras report, run scripts |
| `frozen/` | Frozen settings and confidence models (validation split only) |
| `frozen-unet/` | U-Net weights, training log and the U-Net arm's frozen settings |
| `results/final-ladder-test/` | Synthetic test split: summary with CIs, paired differences, per-noise tables, official scorer outputs, `predictions.csv.gz` |
| `results/final-experimental/` | Experimental set: same outputs, including `predictions.csv` |
| `results/analysis-06/` | Column-level reliability, uncertainty calibration, enhancement changes, gallery |
| `results/extensions/` | Stress tests and U-Net arm results, `extras_report.txt` |
| `results/validation/`, `results/exploration/`, `results/logs/` | Development evidence and run logs |

Prediction files add a `method` column to the contract. Ours: `raw+adaptive|ours`, `gauss1+adaptive|ours`, `bm3d+adaptive|ours`; `*|baseline` rows reproduce the starter's methods.

**Declared data and models:** no external data and no pretrained networks. Fitted components: the 6-feature logistic regression per enhancer (validation split) and the optional U-Net, trained by us on the organisers' synthetic training set. BM3D uses the `bm3d` package (Mäkinen, Azzari & Foi).
