# Research stages, scripts and outputs

This file maps the chronological research stages to the scripts in `code/`, the inputs each stage needs,
the outputs it wrote (on the analysis machine, under `cleaned_data/<folder>/`) and the lightweight copies kept in this
repository (`results/<folder>/`). It also says which code is part of the **final recommended pipeline**, which is
**supporting**, and which is **superseded / exploratory / unsuccessful**, and why.

> **Honesty note.** All scripts are shipped exactly as they were run (only machine-specific absolute paths were replaced by the
> placeholder `C:\PROJECT_ROOT`, byte-order marks were stripped and every file was checked to *parse*; see `REPRODUCIBILITY.md`).
> **None of the scripts has been re-executed from this repository copy**, and no end-to-end re-run from raw data has been done. Execution
> orders below are taken from script docstrings, file timestamps and the written reports; they are the order in which the work
> was done, not a tested one-command pipeline.

Legend – status: **FINAL** = needed to reproduce the main results; **SUPPORT** = documents or checks the final results;
**SUPERSEDED** = replaced by a later script/rule (kept for provenance); **UTILITY** = helper, extraction, notebook builder or one-off inspection.

Code layout (`code/`): `cleaning/` (package `vtclean` + driver), `fingerprint/{vfp,vfpfull,dayfx,phen,catalog,final}/` (shared function packages,
imported by the scripts), `fingerprint/run/` (stage scripts, one per task), `fingerprint/tools/` (helpers), `fingerprint/notebooks/` and
`code/original_notebooks/` (notebooks), `fingerprint/notebook_code/` (code cells extracted from the first notebooks).
Scripts add `fingerprint/` to `sys.path` themselves (`Path(__file__).resolve().parents[1]`), so keep the `cleaning/` and `fingerprint/` folders side by side.

---

## Stage 0 – Data loading, quality control and cleaning (2026-12-15) — FINAL

* **Purpose.** Turn the organizer tables and per-movie spot files into a validated, cleaned trajectory dataset; recompute missing-frame
  (gap) metrics; apply provisional length/gap/unclassified criteria; keep both DC-MSS class columns; export spot files for retained tracks.
* **Inputs.** Organizer dataset (`SARS2_surface_dynamics_hackathon/`: tables, metadata, per-well spot files). *Not in this repository.*
* **Scripts / order.** `cleaning/run_cleaning.py` (driver; options in `cleaning/README.md`) → package `cleaning/vtclean/`:
  `config.py` (all thresholds) → `gapqc.py` (gap kernels; tested by `cleaning/test_kernels.py`) → `spotpass.py` → `validate.py` → `summaries.py` → `assemble.py` → `plots.py` → `report.py`.
* **Outputs (local).** `cleaned_data/{qc,datasets,spots,reports,config}/`. **Kept here:** `results/reports/cleaning_report.md` + 7 QC figures, `results/qc/*.csv` (summary tables), `results/config/cleaning_config.json`.
  *Not kept:* trajectory-level parquet datasets and the 1.1 GB of exported spot files (see `DATA_AVAILABILITY.md`).
* **Result.** 98,838 original tracks → 77,184 retained (78.1 %); thresholds are provisional, not validated limits (see README §3).

## Stage 1 – First feature implementation, screening, reliability and down-sampling (notebooks, 2026-12-15/16) — FINAL (provenance of the descriptor definitions)

* **Purpose.** Prototype the descriptor catalogue on a 5,000-trajectory sample (seed 42); verify segment diffusion coefficients; screen availability and correlations; test how descriptors change when detections are removed, tracks are shortened or the frame interval is coarsened.
* **Inputs.** Stage-0 datasets and spots.
* **Code.** Original notebooks were Jupyter notebooks (`preview`, `screening`, `reliability`, `downsampling`). Only `viral_fingerprint_downsampling.ipynb` exists as a notebook in the project (`code/original_notebooks/`); the other three survive as **code cells extracted to** `fingerprint/notebook_code/viral_fingerprint_{preview,screening,reliability}.py` (and `…_downsampling.py`). These are read-only extractions and are meant to be read, not run as scripts (they were notebook cells, with `display()` calls).
* **Outputs (local → kept).** `feature_screen_all_5000_42/` → `results/feature_screen_all_5000_42/` (feature review catalogue, high-correlation pairs, missing-reason and availability summaries; larger per-pair/per-sample tables not kept); `feature_corrections_reliability_v1/` → `results/feature_corrections_reliability_v1/` (corrected-D summary, gap-error summary, config; the 3.9 MB `reliability_summary.csv` not kept); `feature_temporal_downsampling_v1/` → `results/feature_temporal_downsampling_v1/` (coverage only; the 3–7 MB summaries not kept).
* **Tools used for the written catalogue.** `fingerprint/tools/build_feature_catalogue.py` (builds the feature-definition catalogue), `verify_catalogue.py`, `catalogue_inspect.py`, `catalogue_evidence.py`, `report1_facts.py`, `report2_facts.py`.
* **Reports.** `results/feature_clustering_v1/reports/feature_development_and_reliability_report.md`.

## Stage 2 – Pilot clustering grid on the 5,000-trajectory sample (`feature_clustering_v1`, 2026-12-16 morning) — SUPPORT / partly SUPERSEDED

* **Purpose.** First systematic exploration: preprocessing, PCA and clustering of every fingerprint (F1, F2, F3 and combinations), "primary" vs "extended" feature sets; the *initial, mathematically-driven* search for the best partition, and the diagnostics that showed why that search was insufficient.
* **Package.** `fingerprint/vfp/` (`config, io, preprocess, manifests, pca_tools, cluster, viz, checkpoint`).
* **Scripts (logical order; written in this order except where noted).** `s1_review` (verification of the existing pipeline) → `s2_preprocess` (manifests, populations, redundancy reduction) → `s3_pca` → `s4_cluster` (grid: representation × preprocessing × algorithm × k) → `s5_combined` (combined fingerprints, F3 multi-state sub-population) → `s6_stability` (**SUPERSEDED by `s6b_stability`**, the first run was stopped; `s6b` is checkpointed and memory-bounded) → `s6c_sensitivity` → `s7_interpret` → `s4b_diagnostics`, `s4c_discreteness`, `s4d_continuous` (diagnose very high silhouette values produced by discrete/categorical inputs) → `s8_summary` (**SUPERSEDED by `s8b_shortlist`**, whose selection rule replaced the earlier one) → `s7b_interpret` (shortlisted models) → `s9_redundancy_audit` → `s10_rebuild_reduced` (corrected redundancy-reduction rule; only affected representations re-clustered) → `s11_within_state` (clustering within fixed DC-MSS state structure) → `s12_confounding` (technical-confounding analysis) → `s13_f1_deep` (F1-only deep dive) → `s14_primary_vs_extended` → `s15_scaling_grid`.
* **Outputs (local → kept).** `feature_clustering_v1/` (≈ 250 MB, 10k+ files: clustering grids, PCA, stability, interpretation) → `results/feature_clustering_v1/` keeps reports, logs, `comparison/`, `review/`, selected top-level interpretation tables and **all 99 figures (~18 MB)**.
* **Why partly superseded.** The pilot used a 5,000-trajectory sample; selection by internal validity metrics (silhouette etc.) was found to reward discreteness artefacts and to produce partitions that were not interpretable as phenotypes (documented in `fingerprint_pca_and_clustering_report.md`). The full-dataset pipeline (Stage 3–4) re-implemented the verified kernels (`vfpfull/kernels.py` is described as "copied unchanged from the screening and reliability implementations") on all 77,184 trajectories.
* **Reports.** `results/feature_clustering_v1/reports/fingerprint_pca_and_clustering_report.md`, `…/interpretation/model_shortlist.md`; `results/model_family_comparison_v1/reports/final_integration_and_completion.md`.

## Stage 3 – Full-dataset feature extraction (2026-12-16 afternoon) — FINAL

* **Purpose.** Compute the primary fingerprints (F1, F2, F3) and the supplementary temporal descriptors (T) for every retained trajectory, with the verified kernels, one movie at a time (checkpointed).
* **Package.** `fingerprint/vfpfull/` (`kernels, extract, ckpt, config`).
* **Scripts / order.** `run/f1a_verify.py` (extractor vs pilot features) → `run/f1b_extract.py` (`--benchmark`, then full run, `--assemble`) → `run/f1c_report.py` (availability, correlations, extraction report).
* **Outputs.** `feature_clustering_full_primary_v1/features/` (not kept – per-trajectory) ; `results/feature_clustering_full_primary_v1/reports/feature_extraction_report.md`.

## Stage 4 – Global and multi-state clustering of all trajectories + biological evaluation (2026-12-16 afternoon/evening) — FINAL ("FULL" model family)

* **Purpose.** PCA and clustering (k-means, Gaussian mixture, HDBSCAN) of seven fingerprint combinations, separately for all trajectories (*global*) and for multi-state trajectories only (*multi-state*, `ms__` prefix); well-level prevalence, repeatability and DC-MSS baseline comparisons.
* **Package.** `vfpfull/` (`prep, clust, bio, figs`).
* **Scripts / order.** `f2_pca` → `f3_cluster --algorithm {kmeans,gmm,hdbscan}` → `f4_figures` → `f5_multistate` → `f6_biology` → `f6b_baseline_figures` (re-generates five baseline figure sets that failed in `f6` because of a non-integer-label sort; baseline CSVs unaffected) → `f7b_multistate_bio` → `f7_summary` (consolidated 330-model comparison table). Helper: `tools/audit_outputs.py`, `tools/verify_paths.py`.
* **Outputs.** `feature_clustering_full_primary_v1/` (1.9 GB, ~15k files; **not kept**, only report, logs, `baseline/` summary, small tables).

## Stage 5 – Investigation of the Wuhan Calu-3 day-1 vs day-2 differences (2026-12-16 evening) — SUPPORT (shapes the acquisition-restricted analysis)

* **Purpose.** Decide whether the D1–D2 differences in Wuhan on Calu-3 are acquisition, tracking, cleaning or biological; acquisition-aware repeatability metrics for all 330 models; inoculum sensitivity; inventory of homogeneous-acquisition populations.
* **Package.** `fingerprint/dayfx/` (`config, io, stats, plots, wide`).
* **Scripts / order.** `d1_acquisition` → `d2_tracking` → `d3_detection` → `d4_spatial` → `d5_motion` → `d6_matched` (report Tasks 1–6) → `d7_roi_contrast` (Task 7; **withdrew** the first hypothesis that frame interval explains the D1 "free" excess) → `d8_acquisition_survey` (Task 8, dataset-wide settings) → `d9_acquisition_join` (Task 9; all 330 models) → `d10_inoculum`, `d10b_confound` (Task 10/10b) → `d11_inventory` (homogeneous-acquisition inventory). Utilities: `tools/dayfx_facts.py`, `tools/d9_summary.py`, `tools/build_dayfx_notebook.py`.
* **Outputs → kept.** `day_effect_investigation_wuhan_v1/` → `results/day_effect_investigation_wuhan_v1/` (4 reports, tables < 300 KB, all 91 figures); `results/homogeneous_acquisition_inventory_v1/` (report + 42 small tables).
* **Result.** Unresolved cause; acquisition setting influences tracking/cleaning but not composition; see README §7 and the four reports.

## Stage 6 – Acquisition-restricted S24 branch, cluster-specific phenotype discovery, model-family comparison (2026-12-16 evening) — FINAL ("S24" model family)

* **Purpose.** Repeat the clustering pipeline on the homogeneous 23.9 ms Calu-3 population (S24: 29,916 trajectories), unchanged code, new output directory; evaluate every cluster for biological differentiation (phenotype discovery); compare full-dataset and S24 families.
* **Scripts / order.** `run/s0_population.py` (defines/verifies the S24 population and subsets the extracted tables; sets `VFP_OUT=feature_clustering_S24_primary_v1`) → the Stage-3/4 scripts re-run with `VFP_OUT` set (`vfpfull/config.py`: "the identical pipeline can be run on a restricted training population … without forking any code") → `run/p1_phenotypes.py --dataset {full,s24}` (package `fingerprint/phen/`: `config, profiles, overlap, contrasts, core, rank`) → `run/p2_compare.py` (full vs S24 comparison). **The exact command sequence for the S24 re-run was not recorded in one driver script – this is an unresolved reproducibility gap.**
* **Outputs → kept.** `feature_clustering_S24_primary_v1/` (755 MB; reports, logs, baseline summary kept), `results/model_family_comparison_v1/`. Explorer notebooks `viral_fingerprint_{full,S24}_results_explorer.ipynb`, `phenotype_discovery_explorer.ipynb` (built by `tools/build_*_notebook.py`).

## Stage 7 – Automatic phenotype catalogue (2026-12-16 night) — FINAL

* **Purpose.** Without hand-picking models: multi-condition fingerprints and differentiation metrics for every saved model, seven complementary candidate-selection strategies, recurring-phenotype families (34 families, PF01–PF34), model shortlist, catalogue report.
* **Package.** `fingerprint/catalog/` (`config, fingerprints, metrics, profiles, select, models, families, phenotypes, report`).
* **Scripts / order.** `run/c1_fingerprints` → `run/c2_profiles` → `run/c3_catalogue` → `run/c4_report`; notebook builder `tools/build_catalogue_notebook.py` → `fingerprint/notebooks/phenotype_catalogue_explorer.ipynb`.
* **Outputs → kept.** `automatic_motion_phenotype_discovery_v1/` → `results/…` (report, logs, tables < 400 KB, 9 figures incl. the real trajectory gallery). Large per-cluster tables (4.5 MB `cluster_multicondition_metrics_primary.csv`, 4.3 MB `pattern_reproducibility.csv`) are not kept; per-model parquet files (≈ 284 MB) are not kept.
* **Known defect (fixed later, see Stage 8):** noise-label comparison bug – HDBSCAN noise (`-1`) clusters could be chosen as family representatives (PF15, PF21, PF29).

## Stage 8 – Final targeted validation and interpretation (2026-12-17) — FINAL

* **Purpose.** Corrected catalogue (noise bug), targeted biological validation of priority families, duration-controlled temporal complexity, sensitivity to filters and state definition, density vs day effect, NL63-active across cell lines, final report.
* **Package.** `fingerprint/final/` (`common.py`, `runs.py`).
* **Scripts / order.** `v1_evidence` → `v2_temporal` → `v2b_figure` → `v3_sensitivity` → `v4_density` → `v5_crosscell` → `v6_assemble_report` (assembles `reports/final_scientific_findings.md` from `final_scientific_findings.template.md` and the saved tables). Task 6 (projection of S24 models onto S20) was **not performed** (see report §8).
* **Outputs → kept.** `results/final_targeted_validation_v1/` (reports, logs, 29 tables, fig1–fig4; movie-level tables not kept).

## Stage 9 – Direct motion-state sequence and episode analysis (2026-12-17) — FINAL

* **Purpose.** Merge identical consecutive states from the existing segment table into runs; motif, recovery, immobile-episode, exit-hazard and time-course analyses; a small spatial pilot (negative result).
* **Scripts / order.** `final/runs.py` (shared) → `run/w1_motifs` → `run/w1b_figure` → `run/w2_episodes` → `run/w2b_figure` → `run/w3_spatial`.
* **Outputs → kept.** `results/final_interaction_patterns_v1/` (report, logs, 20 tables; the 2.3 MB episode-level table is not kept; 3 figures).

## Stage 10 – Integration of fingerprints with sequence behaviours (2026-12-17) — FINAL

* **Purpose.** Cross-reference the frozen phenotype assignments of the 31 valid families with the direct behaviours: purity, coverage, enrichment, biological agreement, representation analysis.
* **Scripts / order.** `run/x1_integration` → `run/x2_analysis`.
* **Outputs → kept.** `results/final_fingerprint_sequence_integration_v1/` (report, logs, 18 tables, 3 figures; the per-trajectory join `x1_trajectory_flags.parquet` is not kept).

---

## Quick table: what is needed for what

| Result (README section) | Needs stages |
|---|---|
| Cleaned dataset and counts (§3) | 0 |
| Descriptor definitions and reliability (§4–5) | 1, 3 |
| Clustering, catalogue (§6) | 3, 4, 6, 7 |
| Variability and validation (§7) | 5, 8 |
| Sequence analysis (§8) | 9 |
| Integration (§9) | 7, 8, 9, 10 |
| Main discoveries (§10) | 8, 9, 10 |

## Unsuccessful, superseded or abandoned approaches (kept deliberately)

| Approach | Where | Why it was set aside |
|---|---|---|
| Choosing partitions by silhouette / internal validity alone | Stage 2 (`s4`–`s4d`, `s8`) | Very high silhouette values were produced by discrete/categorical inputs, not by interpretable structure; replaced by multi-model, recurrence-based phenotype discovery (Stage 6–7). |
| First stability run (`s6`) | Stage 2 | Run stopped (memory/time); replaced by checkpointed `s6b`. |
| First model-selection rule (`s8`) | Stage 2 | Replaced by `s8b_shortlist`. |
| Original redundancy-reduction rule | Stage 2 (`s9`, `s10`) | Two defects found; corrected and affected representations rebuilt. |
| "Frame interval/ROI explains the D1 excess of free motion" | Stage 5 (`d6`, retracted in `d7`) | Within-D1 contrast showed setting effects opposite or negligible. |
| Pure acquisition-setting reading of Omicron D1/D2 | Stage 5 (`d9`) | Corrected to "inseparable from day". |
| Projection of S24 models onto S20 (Task 6) | Stage 8 | Not done: pickled model objects could not be reconstructed without debugging; projections would be unvalidated. |
| Spatial hotspot pilot | Stage 9 (`w3_spatial`) | Split-half reproducible in only 2 of 8 evaluable movies; not a finding. |
| HDBSCAN-noise clusters as family representatives (PF15, PF21, PF29) | Stage 7 → 8 | Excluded in the corrected catalogue; PF21 representative not re-chosen. |
