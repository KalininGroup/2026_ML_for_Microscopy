# Development log
## Milestone 1 - full pipeline (2026-12-16)
Built: loaders (tif/png/npy/npz/mrc, folder + manifest), preprocessing, structural/boundary/spatial/agreement metrics,
uncertainty maps and regions, patch anomaly detection (IF/LOF/robust/ensemble), robust grouped composite with rank
intervals and explanations, evaluation suite, CSV/JSON/PDF reports, Streamlit app, 4 notebooks (written, NOT executed).
Tests: 23 pytest tests executed, all passing; Streamlit AppTest ran 2D and 3D synthetic demos with no exceptions.
Errors fixed: `matplotlib.cm.get_cmap` removed in the installed matplotlib (replaced by `matplotlib.colormaps`).
## Milestone 2 - app redesign and data wizard
Added Zenodo downloader (mock-tested only), folder inspector, HDF5 reader, pattern-based layout mapping, themed app with
4-step wizard; AppTest runs both demos and the full wizard on a synthetic folder with no exceptions. Of the two RFI repos only
volume-segmantics was read (the other fetch was rate-limited); its HDF5/TIFF/MRC conventions informed the readers.
## Blockers / not done
- Zenodo datasets unreachable from the build environment: no real-data run, loader layout for real files unverified.
- Paper and literature not accessed; references unverified.
- Not built: presentation deck, biological-context features (Feature 4), cross-dataset study, PDF beyond summary pages, torch/GPU experiments.
## Results: SYNTHETIC data only (not challenge results)
Per-ROI mean Spearman vs true Dice (10 ROIs 2D / 6 ROIs 3D; random baseline about -0.02 / -0.01):
| method | 2D | 3D |
|---|---|---|
| composite, equal group weights | -0.10 | 0.51 |
| agreement group only | 0.85 | 0.91 |
| consensus Dice only | 0.94 | 0.95 |
| boundary group only | 0.62 | 0.77 |
| structure group only | -0.54 | -0.28 |
| calibrated weights, leave-one-ROI-out | 0.91 | 0.90 |
Mean disagreement-vs-error AUROC: 0.89 (2D), 0.92 (3D). Anomaly detector vs patch error: Isolation Forest best in both (0.17 2D, 0.64 3D).
Interpretation: the structure group hurts here because the synthetic "good" variant has realistic boundary jitter while
eroded/dilated variants are smooth - a direct example of smooth != correct. Synthetic degradations are simple and ensembles
are favourable to agreement, so these numbers will not transfer to real data. Defaults were NOT tuned to these results.


## 2026-12-17 - first runs on real challenge data; ScopeRanker website
- The copy on disk was the 16 Dec zip (30 tests). The 17 Dec sandbox changes described in the handoff file
  (multiclass `aggregate_units`, weight presets, upload UI) were not in it and were not recreated; real data led elsewhere.
- Downloader: a dropped connection used to be treated as a finished file, fail the checksum and delete the partial.
  Now it resumes with Range requests and retries; record lookups retry on HTTP 500. Cause of the drops: the PC sleeps
  after 5 minutes idle (`scripts/keep_awake.py` holds it awake without changing power settings).
- FIB-SEM inspected: 169 images 1024x1536 (141 uint8, 28 uint16), 4 uint8 label maps each with classes 0-4;
  `key.csv` says which of A-D is proofread and which model made the others. Models' median mean-Dice vs proofread is
  about 0.98, so differences are thin boundary shifts. TIFF metadata does not reveal the proofread label.
- New: `src/quality_metrics/multiclass.py` (51 GT-free features), `src/ranking/learned.py` (within-image z/rank features
  + logistic / gradient boosting), scripts `explore_fibsem`, `fibsem_features`, `fibsem_evaluate`, `fibsem_rank`.
- FIB-SEM result (leave-one-batch-out): boosted trees on all features rank the proofread label first in 91.1% of images
  (87.0% before adding per-class shape and class-adjacency features); agreement-only 28-36%; random 25%.
- cryoET inspected: 47 float32 tomograms (25-103 x 512 x 512), 8 binary predictions each, 5 sample GT volumes.
  `cryoet_features`, `cryoet_evaluate`, `cryoet_rank` added. Leave-one-tomogram-out ridge on 8 features: mean Spearman 0.87;
  consensus Dice alone 0.79. Here agreement does work, unlike FIB-SEM.
- Website: `web/template.html` + `scripts/build_site.py` -> `site/index.html` (static). Renamed ScopeRanker at the user's request.
- Not done: placenta (download incomplete), presentation deck, notebooks not executed, references still unverified,
  Streamlit app not updated for the learned ranker, held-out FIB-SEM set not available to test on.
