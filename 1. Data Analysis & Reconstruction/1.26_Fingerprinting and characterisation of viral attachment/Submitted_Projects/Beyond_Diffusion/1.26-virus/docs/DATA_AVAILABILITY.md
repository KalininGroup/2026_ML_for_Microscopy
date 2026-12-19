# Data availability, redistribution and what this repository does *not* contain

## What is in this repository

* **Code** (`code/`): the cleaning package, the fingerprint/clustering/phenotype/validation/sequence/integration code, notebooks, helper tools.
* **Documentation and reports** (`README.md`, `docs/`, `results/*/reports/*.md`).
* **Figures** (`results/*/figures/`): PNG figures produced by the pipeline.
* **Lightweight result tables** (`results/*/tables/`, `results/qc/`, …): **aggregated** summary tables (condition-, well-, model-, family-level and similar; each file ≤ 1.5 MB).
  The earlier trajectory-, track-, episode- and per-movie-level tables were deliberately left out (see below).

## What is *not* in this repository (and why)

| Material | Size on the analysis machine | Reason for exclusion |
|---|---|---|
| Organizer dataset `SARS2_surface_dynamics_hackathon/` (tables, metadata, per-well spot files, organizer code, data dictionary) | ≈ 1.2 GB | Provided by the data owners (Dario Conca, Marta Bally lab, Umeå University) for a hackathon. **No permission to redistribute has been confirmed.** |
| Per-trajectory, per-segment and per-spot data derived from it (`cleaned_data/datasets/`, `cleaned_data/spots/`, `*.parquet`, per-trajectory feature tables, cluster labels) | ≈ 1.1 GB spots + ≈ 1 GB parquet | These are the organizer's measurements (or direct transformations of them) at track resolution. Same permission question. |
| Model and clustering working outputs (per-model labels, PCA/GMM pickles, checkpoints, thousands of per-model figures) | ≈ 3 GB | Size; fully regenerable in principle. |
| Movie-level and episode-level tables (e.g. `t2_metrics_by_movie.csv`, `w2_immobile_episodes.csv`, `retention_by_movie.csv`, `x1_trajectory_flags.parquet`) | a few MB | They carry organizer movie/track identifiers; excluded pending a decision on redistribution (the aggregated tables retain the information the reports quote). |
| Internal working notes (`user_brief_*.md`, `report2_facts.txt`, and the helper scripts that extracted them) | small | They are transcriptions of chat briefs / extraction helpers, not scientific material. |
| Credentials, tokens, personal data | – | None were found in the project; a text scan of this repository for the author's account/user name and for credential-like files was run before packaging (see `docs/SCIENTIFIC_CONSISTENCY_REVIEW.md`). |

## What you need in order to reproduce

1. **Request the organizer dataset** from the data owners and place it at `<PROJECT_ROOT>/SARS2_surface_dynamics_hackathon/` with its original layout.
2. Install the environment (`environment.yml`), set the project root (see `REPRODUCIBILITY.md`) and run the stages in `STAGES.md`.
3. The expected sizes of regenerated outputs are given in `STAGES.md`; budget ≈ 5 GB of disk for the full pipeline.

## Open licensing and redistribution questions (decisions needed before publishing)

* **No licence has been assigned** to the code or to any text/figure in this repository. A licence must be chosen by the authors (and, for the code, may depend on institutional policy).
* **Organizer data and derived tables:** confirm with the data owners whether (a) the aggregated result tables and figures may be published, (b) any trajectory-level derivative may be shared, (c) the organizer's data dictionary/README text may be quoted (this repository only paraphrases it).
* **Figures** contain real trajectory excerpts (`results/automatic_motion_phenotype_discovery_v1/figures/representative_trajectory_gallery.png`) – confirm that these may be shown publicly.
* **Authorship and citation:** `CITATION.cff.template` contains placeholders; the author list has not been confirmed.
* **Unverified literature:** three of six references used in the working reports are unverified (see README §11 and `results/final_targeted_validation_v1/reports/final_scientific_findings.md` §7); they are not relied on in this repository's README.
