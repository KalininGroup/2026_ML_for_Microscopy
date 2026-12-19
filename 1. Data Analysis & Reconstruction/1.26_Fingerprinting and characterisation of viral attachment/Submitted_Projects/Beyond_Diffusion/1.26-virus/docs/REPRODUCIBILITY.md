# Reproducibility guide

**Status in one sentence:** all code used to obtain the reported results is included, but the pipeline has **not** been re-executed from
this repository copy and has **not** been independently reproduced end to end; the data needed to do so are not redistributable (see `DATA_AVAILABILITY.md`).

## 1. What was and was not verified when this repository was prepared

| Check | Done? |
|---|---|
| All 147 Python files parse (`ast.parse`, no execution) | yes |
| 11 files had a UTF-8 byte-order mark (introduced by a PowerShell edit during the project); stripped in this copy | yes |
| Machine-specific absolute paths replaced by `C:\PROJECT_ROOT` (74 files changed); helper `tools/set_project_root.py` tested on a temporary copy (paths rewritten correctly in `.py` and `.ipynb`) | yes |
| Imports scanned; versions recorded from the analysis machine | yes |
| Any analysis script re-run | **no** (by design: no scientific re-computation was allowed during packaging) |
| Numbers in the README compared against the project's written reports | yes (see `SCIENTIFIC_CONSISTENCY_REVIEW.md`) |
| Numbers re-derived from raw data | **no** |

## 2. Environment

* Analysis machine: Windows 11, Anaconda Python **3.11.5**.
* Versions actually installed (from `importlib.metadata`): numpy 1.26.4, pandas 2.1.4, scipy 1.12.0, scikit-learn 1.2.2, matplotlib 3.8.4, pyarrow 14.0.2, joblib 1.2.0, hdbscan 0.8.38.post2, psutil 5.9.0, IPython 8.20.0 (notebooks also use ipywidgets).
* `environment.yml` / `requirements.txt` list exactly these. The feature-extraction report written during the project recorded `hdbscan` as "unavailable" in its own environment printout although HDBSCAN models are reported in the S24 report; the installed version above is what the scan found on the analysis machine. Treat `hdbscan` as required.
* Several scripts set `OMP/MKL/OPENBLAS_NUM_THREADS=1` and use joblib workers; peak memory of the full-dataset steps was kept ≈ 350 MB per worker for extraction (`feature_extraction_report`).
* Random seed 42 is used throughout the clustering code (`vfpfull/config.py: SEED = 42`).

## 3. Adapting machine-specific paths

The original working layout (on the analysis machine) was:

```
<PROJECT_ROOT>/
    SARS2_surface_dynamics_hackathon/     organizer data (not in this repository)
    cleaning/                             = code/cleaning/
    fingerprint/                          = code/fingerprint/
    cleaned_data/                         written by the pipeline
    viral_fingerprint_downsampling.ipynb  = code/original_notebooks/…
```

Keep `cleaning/` and `fingerprint/` side by side. Three ways in which paths are resolved:

1. **Relative to the script (no change needed):** the `vfp` and `vfpfull` packages and most `run/` scripts derive the project root from their own location (`Path(__file__).resolve().parents[2]` ⇒ the folder that contains `fingerprint/`). The environment variable `VFP_PROJECT` overrides it; `VFP_OUT` selects the output folder under `cleaned_data/` (used for the S24 branch).
2. **Hard-coded placeholder `C:\PROJECT_ROOT` (needs a one-time rewrite):** `cleaning/vtclean/config.py`, `fingerprint/{catalog,dayfx,phen,final}/…`, `run/v3_sensitivity.py`, `v4_density.py`, `w1b_figure.py`, `w2b_figure.py`, several `tools/*.py`, the explorer notebooks and the root notebook. Run, on a **copy** of `code/`:
   ```
   python tools/set_project_root.py --root D:\my\project_root --code-dir <copy-of-code> --dry-run
   python tools/set_project_root.py --root D:\my\project_root --code-dir <copy-of-code>
   ```
   Alternatively edit the single `PROJECT`/`CLEANED` constant in each package `config.py`/`common.py`.
3. **Command-line overrides:** `cleaning/run_cleaning.py --root <organizer data root> --out <output folder>`.

## 4. Execution order (summary; details and per-stage inputs/outputs in `STAGES.md`)

```
Stage 0   cleaning/run_cleaning.py
Stage 1   notebooks / notebook_code (feature prototypes, screening, reliability, down-sampling)
Stage 2   fingerprint/run/s1 … s15              (pilot grid; optional, historical)
Stage 3   fingerprint/run/f1a_verify.py, f1b_extract.py, f1c_report.py
Stage 4   fingerprint/run/f2_pca.py, f3_cluster.py (kmeans|gmm|hdbscan), f4_figures.py, f5_multistate.py,
          f6_biology.py, f6b_baseline_figures.py, f7b_multistate_bio.py, f7_summary.py
Stage 5   fingerprint/run/d1 … d11               (day-effect investigation, inventory)
Stage 6   fingerprint/run/s0_population.py + Stage 3–4 with VFP_OUT=feature_clustering_S24_primary_v1,
          p1_phenotypes.py --dataset {full,s24}, p2_compare.py
Stage 7   fingerprint/run/c1_fingerprints.py, c2_profiles.py, c3_catalogue.py, c4_report.py
Stage 8   fingerprint/run/v1_evidence.py … v6_assemble_report.py
Stage 9   fingerprint/run/w1_motifs.py, w1b_figure.py, w2_episodes.py, w2b_figure.py, w3_spatial.py
Stage 10  fingerprint/run/x1_integration.py, x2_analysis.py
```

Run scripts from `fingerprint/` (e.g. `python run/f3_cluster.py --algorithm kmeans`); they were written to be run that way.

## 5. What is *necessary* for the main results vs exploratory

* **Necessary for the main findings (README §10):** Stages 0, 3, 4, 6, 7, 8, 9, 10 (and the feature definitions from Stage 1, whose kernels were copied into `vfpfull/kernels.py`).
* **Supporting (explain choices/limits):** Stage 1 reliability notebooks, Stage 5 (day-effect), parts of Stage 2.
* **Historical / superseded:** Stage 2 pilot grid, first stability run `s6`, first selection rule `s8` (see the table at the end of `STAGES.md`).

## 6. Known reproducibility gaps (be explicit about these when publishing)

1. **No single driver script.** The stages were run interactively/in batches; the order above is reconstructed from docstrings, timestamps and reports.
2. **S24 branch commands.** The S24 re-run used the same scripts with `VFP_OUT`; the exact sequence of invocations was not saved in one place.
3. **Original notebooks.** Only `viral_fingerprint_downsampling.ipynb` exists as a notebook; the preview/screening/reliability notebooks survive as extracted code (`fingerprint/notebook_code/`).
4. **Frozen models.** Saved PCA/GMM objects are pickles of project-specific classes; the report notes the GMM pickles were not reloadable without debugging (Task 6 was therefore omitted).
5. **Organizer-side steps not reproducible here:** TrackMate tracking, DC-MSS segmentation (MATLAB) and the confined→immobile reclassification were done by the organizers. The reclassification threshold is not given in the organizer documentation; our own analysis only infers a per-movie boundary.
6. **Exact numeric reproduction** may differ in the last digits if library versions differ (HDBSCAN, scikit-learn, parallel scheduling).
7. **Run times** (from reports): cleaning ≈ 100 s (spot pass ≈ 55 s, cached); full-dataset extraction ≈ 44 worker-minutes with 4 workers; clustering of 660 models is considerably longer (not timed in this repository).
