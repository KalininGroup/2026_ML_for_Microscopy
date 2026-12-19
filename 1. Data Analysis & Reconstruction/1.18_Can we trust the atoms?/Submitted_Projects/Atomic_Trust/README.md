# Can we trust the atoms? (Microscopy Hackathon 3, challenge 1.18)

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/SAAR-Lab/mic-can-we-trust-atoms/blob/main/notebooks/notebook_defi118_complet.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SAAR-Lab/mic-can-we-trust-atoms/blob/main/notebooks/notebook_defi118_complet.ipynb)

The badges open `notebooks/notebook_defi118_complet.ipynb`. On Kaggle, enable *Internet* and a
*GPU* accelerator in the notebook settings; on Colab, choose a GPU runtime. Then run all cells.

Does image enhancement improve the **measurement** of atomic columns, and can we tell, image by
image and column by column, **when it fails**?

This repository answers with one reproducible pipeline:

1. **Same fixed detector before and after every enhancer** (raw, Gaussian, median, TV, wavelet,
   NLM, BM3D, Noise2Void U-Net, supervised U-Net), plus a spacing-adaptive detector v2 and a
   threshold-free precision-recall comparison, so that a gain is not a shifted operating point.
2. **Error attribution** for every reference column: detector limit, lost to noise, rescued,
   destroyed, invented, shifted; bias and spread by re-noising, against the per-column
   Cramer-Rao bound of the raw data.
3. **Calibrated trust**: `image_confidence` = calibrated P(F1 >= 0.8) (the official failure
   criterion), a column-level P(true column) with a conformal 90 % position-error bound, missed-
   column candidates, a one-sided domain guard (only images *harder* than development data are
   capped), and an acceptance threshold certified by Learn-then-Test on scene-level losses.
4. **Protocol hygiene**: development scenes split by scene into dev-train (networks) and
   dev-calib (tuning, selection, confidence); a freeze record with a fingerprint is written before
   evaluation and re-checked by every evaluation stage; scene/group bootstrap intervals; official
   CSV contract and official evaluator.
5. **Transfer**: the ten experimental ParticleLocSeg images and 94 Wei images (per material, nm
   errors per image, 0.5 angstrom secondary criterion), with everything frozen.
6. **Separate learned-detector track**: a heatmap U-Net ensemble trained on dev-train scenes and
   the published ParticleLocSeg localisation network (declared external model), to test
   "enhance for the eye, measure on raw".

## Results in brief

Final run on Kaggle (Tesla T4); details, tables and interpretation in [SOLUTION.md](SOLUTION.md),
summary files and figures in [reports/final](reports/final). Intervals are 95 % scene bootstrap.

| Ladder evaluation (4848 images) | F1 | Mean error | Failures (F1 < 0.8) |
|---|---|---|---|
| raw + starter detector | 0.829 [0.819, 0.838] | 0.738 px | 27.4 % |
| supervised U-Net + starter detector (main track) | 0.975 [0.970, 0.979] | 0.329 px | 1.7 % |
| ParticleLocSeg on raw (learned track) | 0.993 [0.991, 0.994] | 0.279 px | 0.6 % |

* Classical denoisers gain F1 mainly by removing false detections; the supervised U-Net brings the
  position spread from about 3 times the Cramer-Rao bound to the bound.
* Learned detectors are best on raw images; no enhancer helps them.
* Failure detection AUROC 0.91 to 0.99 against 0.17 to 0.61 for the starter score; calibration
  error 0.007. Certified rule (10 % target, 66 dev-calib scenes): 98.7 % of evaluation images
  accepted, 1.2 % of them failing.
* Transfer: experimental images, F1 0.949 against 0.944 raw, error 0.25 px against 0.41 px. Wei,
  F1 0.53 against 0.29 raw (BM3D best at 0.69); the confidence still ranks failures (AUROC 0.98)
  but is no longer calibrated there.

## Layout

```
src/trust118/        the pipeline (see the module list in __init__.py)
tests/               unit tests (pytest)
notebooks/           build_notebook.py -> notebook_defi118_complet.ipynb (the deliverable notebook)
starter/             the challenge starter (MIT), used for data preparation, metrics and evaluator
reports/final/       summary files and figures of the final Kaggle run (reports/run1/: first run)
reports/reproducibility/   independent Modal rerun and comparisons with the final run
data/, cache118/, results/   created at run time (git-ignored)
```

## Run

**Kaggle (recommended for the full run).** Create a notebook from
`notebooks/notebook_defi118_complet.ipynb`, enable *Internet* and a *GPU* accelerator, and run all cells.
If the repository is private, add a Kaggle secret named `GITHUB_TOKEN`. The setup cell clones
the repository, installs it, downloads and checksums the data, and runs every stage. Networks
train and infer on the GPU; BM3D, NLM and the other classical enhancers run on all CPU cores.

**Locally.**

```bash
python -m venv .venv && .venv/Scripts/activate        # or source .venv/bin/activate
pip install -e "starter[synthetic,wei]" -e ".[dev]"
pytest -q
python -m trust118.run_all --stage all --workers 8 --max-scenes 3 --net-steps 200   # smoke run
python -m trust118.run_all --stage all --workers 8                                  # full run
python notebooks/build_notebook.py
```

**Modal.** `scripts/modal_run.py` runs the same commit on an L4 GPU with 32 CPU cores (`pip install modal`,
`modal setup`, then `modal run --detach scripts/modal_run.py::main`; `--smoke` for a 3-scene run). The
independent Modal rerun and its comparison with the Kaggle run are in `reports/reproducibility/`.

`--max-scenes N` keeps the first N scenes of every subsplit and writes to separate
`cache118/smoke-N` and `results/smoke-N` folders, so a smoke run never mixes with the full run.
Every stage resumes from the cache after an interruption.

### Stages

| Stage | Uses | Produces |
|---|---|---|
| `prepare` | Zenodo (MD5), MDF (SHA-256) | starter-format datasets |
| `reproduce` | starter detector | `results/reproduction.json`: published starter numbers must match first |
| `train` | dev-train scenes only | SBD, Noise2Void, 3 heatmap U-Nets |
| `develop` | dev-calib scenes only | tuned thresholds, main-track choice, confidence models, `results/freeze.json` |
| `evaluate` | frozen; ladder evaluation scenes | full-coverage tables, selective scores, calibration, attribution, PR, bias/variance, official evaluator outputs |
| `transfer` | frozen; experimental, then Wei | same, plus tolerance sweep, annotation floor, per-material and 0.5 angstrom results |
| `report` | result files | `results/figures/*.png` |

## Deliverables

Built from the result files by `python scripts/build_deliverables.py` (default: `results/`, else
`reports/final/`, the final run; run 1 is in `reports/run1/`). Numbers are never typed by hand: rerun after
a new run. Without LibreOffice, the PDFs are exported with Word and PowerPoint on Windows; set `COMIC_NEUE_DIR`
to a folder holding the Comic Neue fonts if they are not installed system-wide.

| File | Content |
|---|---|
| `docs/Can_We_Trust_The_Atoms_Presentation.pptx` / `.pdf` | 8-slide deck |
| `docs/Can_We_Trust_The_Atoms_Write-Up.pdf` / `.docx` | two-page write-up |
| `docs/trust118_pipeline.excalidraw`, `docs/trust118_trust_layer.excalidraw` | editable method figures (open on excalidraw.com), with `.svg` / `.png` |

## Data and models (declared)

* ParticleLocSeg data and localisation-network weights: H. Eliasson, Zenodo
  [10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716), CC BY 4.0; Eliasson and
  Erni, npj Comput. Mater. (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0).
  The weights are used unchanged as an external model in the separate learned-detector track.
* Wei et al. benchmark, Materials Data Facility [10.18126/E73H-3W6N](https://doi.org/10.18126/E73H-3W6N),
  CC BY 4.0; experimental `/raw` images, importer exclusions 0145-0154, label groups kept together.
* Network training data: dev-train scenes of the challenge ladder only (noisy variants, their
  clean base images and reference columns). No evaluation scene, dev-calib scene, experimental or
  Wei image is used for training or tuning.
* BM3D (`bm3d` package) is licensed for non-commercial use: research use only.

## Documented deviations and choices

* The starter's Gaussian baseline smooths *inside* its detector; here every enhancer is applied
  first and the unchanged detector (which re-normalises its input) runs afterwards. On the ten
  experimental images this gives F1 0.939 instead of 0.927. The `reproduce` stage still checks
  the starter's own numbers with the starter's own code before anything else.
* Detector v2 thresholds and the heatmap keep threshold are tuned on dev-calib **raw** images
  only (all noise levels pooled), so no enhancer gets a detector tuned in its favour.
* When dev-calib contains fewer than 20 failures for a detector, the image probability comes
  from a regression of logit(F1) with out-of-fold residuals instead of a classifier; it still
  refers to the official F1 >= 0.8 criterion.
* The acceptance threshold is certified on out-of-fold dev-calib scores; the guarantee holds for
  scenes exchangeable with dev-calib scenes, not for experimental images.

## Limits

Scores measure agreement with reference coordinates, not physical atomic positions. The ladder is
procedural and not dose-calibrated. Ten experimental images do not establish general robustness.
Wei images share labels within groups (94 images are not 94 independent acquisitions).

## References

Angelopoulos et al., Learn then Test (2021); Bates et al., Distribution-free risk-controlling
prediction sets (2021); Waudby-Smith and Ramdas, Estimating means of bounded random variables by
betting (2023); Traub et al., Overcoming common flaws in the evaluation of selective
classification systems (NeurIPS 2024); Geifman and El-Yaniv, Selective classification for deep
neural networks (2017); Mohan et al., IEEE TCI (2022); Wei et al., Microsc. Microanal. 29, 552
(2023).
