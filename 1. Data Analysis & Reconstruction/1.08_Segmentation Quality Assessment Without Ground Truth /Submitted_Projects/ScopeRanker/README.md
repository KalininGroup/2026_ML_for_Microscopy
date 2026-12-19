# ScopeRanker (project folder: MicroScan_AI)
Ground-truth-free segmentation quality assessment, ranking and review prioritisation for 2D/3D microscopy
(Microscopy Hackathon 3, Challenge 1.8).

## Website
Open `site/index.html` (double-click; no server needed). It shows the real FIB-SEM results: overview, an image
explorer with zoom and side-by-side comparison, a review queue with accept/override/flag decisions and CSV export,
the method, and downloads. Rebuild it with:
```bash
python scripts/build_site.py --key data/fibsem/key.csv --evaluation reports/fibsem_real/evaluation.csv \
    --truth reports/fibsem_real/exploration_vs_proofread.csv --cryoet outputs/cryoet --cryoet-eval reports/cryoet_real/evaluation.csv
```

## Results on REAL challenge data (2026-12-17)
**FIB-SEM (169 images x 4 labels; one label per image is proofread, three come from models).**
Leave-one-batch-out, i.e. every image is scored by a model that never saw its batch:
| method | proofread label ranked first | 
|---|---|
| all measurements, boosted trees (used) | 91% (154/169) |
| all measurements, logistic | 83% |
| label shape only, boosted trees | 79% |
| image support + candidate comparison, boosted trees | 69% |
| agreement between candidates only | 28-36% |
| random pick | 25% |

Mean true Dice (vs proofread) of the top pick: 0.996; a random pick averages 0.960. 13 of the 15 wrong top picks fall in
the first quarter (42 images) of the review queue. Agreement between candidates, which looked strong on synthetic data,
is close to useless here because the three models share habits.

**cryoET (47 tomograms x 8 binary 3D predictions; 5 tomograms have sample ground truth).** Mean per-tomogram Spearman
between score and true Dice: 0.87 for ridge weights fitted on the other four tomograms, 0.79 for consensus Dice alone,
0.02 random. Only 5 tomograms, so treat as indicative.

**Placenta:** not analysed yet (9.4 GB download was still running).

Caveats: the FIB-SEM ranker partly learns how proofread labels differ in style from these three models, so it may not
transfer to other models without recalibration. Scores are indicators for ordering candidates, not probabilities.
The excluded source dataset (Zenodo 21804785) is not used anywhere.

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest -q                                   # 34 tests
python scripts/keep_awake.py 6                        # optional (Windows): stop the PC sleeping during downloads
python scripts/download_data.py --dataset fibsem --out data
python scripts/explore_fibsem.py data/fibsem          # inspection; uses key.csv for evaluation only
python scripts/fibsem_features.py data/fibsem reports/fibsem_real/features.csv   # GT-free features (never reads key.csv)
python scripts/fibsem_evaluate.py                     # leave-one-batch-out evaluation (uses key.csv)
python scripts/fibsem_rank.py --calibrate             # model + outputs/fibsem/ranking.csv (cross-validated scores)
python scripts/fibsem_rank.py --data-root <held-out set> --out outputs/fibsem_test   # new images, no key needed

python scripts/download_data.py --dataset cryoet --out data
python scripts/cryoet_features.py && python scripts/cryoet_evaluate.py && python scripts/cryoet_rank.py
```
`ranking.csv` files have a single `file` column, candidates of each image/tomogram listed best to worst.

## Earlier generic pipeline and Streamlit app

```bash
pip install -r requirements.txt
python -m pytest -q
streamlit run app/main.py                # synthetic demos work with no downloads
```

## The app (`streamlit run app/main.py`)
Choose **Demo** (synthetic) or **My data** in the sidebar. *My data* opens a four-step wizard:
1. get data (download from Zenodo or point at a folder), 2. show the folder layout, 3. map the layout
(standard folders, manifest CSV, or glob + regex patterns for any structure), 4. analyse.
Results land in `outputs/my_run/` (including the challenge-format `ranking.csv`) and in the app tabs.
Readers: TIFF, PNG, NPY/NPZ, MRC, HDF5 (dataset `data`, else the first dataset; as in volume-segmantics).

## Using the challenge data
The datasets (Zenodo 24830753 cryoET, 24831145 placenta sCT, 24786597 FIB-SEM) could **not** be downloaded in the
build environment, so the loaders have only been exercised on synthetic data. Download them, inspect the real
layout, then either:
- arrange them as `root/<roi_id>/image.<ext>`, `pred_<variant>.<ext>`, optional `gt.<ext>`, or
- write a `manifest.csv` with columns `roi_id,image,variant,prediction[,gt]` (paths relative to the CSV).

Multiclass masks: set `data.foreground_label` in `configs/default.yaml`. Large arrays are strided to `data.max_voxels`
(recorded in ROI metadata) - for final 3D runs raise it or run on Colab.
```bash
python scripts/run_pipeline.py --manifest data/fibsem/manifest.csv --out outputs/fibsem --validate
```
Outputs: `ranking.csv` (single `file` column, best to worst within each ROI, as the challenge requires),
`scores_detailed.csv`, `review_priority.csv`, `raw_metrics.csv`, `run_info.json`, `report.pdf`,
and with `--validate` on ROIs with permitted GT: `validation.csv`, `validation_extra.json`,
`uncertainty_auroc.csv`, `anomaly_detector_comparison.csv`.

## Design rules
- GT is only read through `ROISpec.load(with_gt=True)` in evaluation code; `analyse_roi` asserts no GT is present, and a test checks that corrupting GT files cannot change inference outputs.
- Agreement metrics are prediction-to-prediction agreement. The composite is an estimated quality indicator (0-100, 50 = dataset median), not a probability.
- Default group weights are equal priors, **not** optimal. Use `fit_group_weights` (non-negative least squares on permitted GT, evaluated leave-one-ROI-out) once real GT is available.

See `documentation/` for architecture, methodology, references and the development log.
