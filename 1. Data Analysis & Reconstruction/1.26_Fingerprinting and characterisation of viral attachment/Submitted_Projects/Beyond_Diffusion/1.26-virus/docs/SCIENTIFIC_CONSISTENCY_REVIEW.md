# Scientific consistency and repository-safety review

Scope: Task 3 of the repository-preparation brief — check the README and `docs/` against the final written reports, flag claims that are stronger than the evidence, list internal inconsistencies of the source reports, and check that no confidential or raw material was copied.

**What this review is and is not.** It is a *documentation* check. No analysis, clustering, feature extraction, PCA or DC-MSS run was repeated, and no numbers were re-derived from the raw trajectories. A number is called "consistent" here only when it appears identically in the written reports / tables that are copied under `results/`, or in the organizer's data description. Where a number could not be found in the copied files it is listed under "Not verifiable from this repository".

---

## 1. Method

1. The README numbers were taken from five fact sheets compiled by reading the project's own reports and tables (data cleaning; day-effect investigation; features and reliability; clustering and catalogue; targeted validation) plus the two newest reports (`final_interaction_patterns_v1/reports/interaction_patterns_report.md`, `final_fingerprint_sequence_integration_v1/reports/integration_report.md`).
2. After the README was written, a sample of its key figures (population counts, shortlist counts, behavioural contrasts, well-level values) was searched for in the files shipped under `results/`. The cleaned-population counts (77,184 tracks; 163,849 segments; 19,948,158 positions; 13,619 multi-state trajectories), the 5,000-trajectory pilot's 12,834 partitions, the 320 shortlisted clusters from 192 models, the 86,665 / +22.6 pp / +19.5 pp / "10 of 11" sequence-analysis figures and the integration figures were each found in the corresponding report or table.
3. All internal links (64) and anchors were checked by a script; external links (6) were not fetched (no network checks, no GitHub connection).
4. The whole repository was scanned for personal names, absolute Windows user paths, interpreter paths, credential-like words, e-mail addresses, and for forbidden file types (see §5).

## 2. Numerical consistency — result

| Check | Result |
|---|---|
| Cleaned population (77,184 tracks; 274 movies; 163,849 segments; 19,948,158 positions; 13,619 multi-state = 17.64 %) | Found in `cleaning_report.md`, `feature_extraction_report.md`, stage logs. |
| Pilot: 5,000 trajectories, 12,834 partitions, 12 lenses | Found in `fingerprint_pca_and_clustering_report.md`. |
| Full run: 660 models (FULL and S24), 320 shortlisted clusters from 192 models, 34 families, 31 valid | Found in the catalogue tables and report; the 3 invalid representatives (PF15, PF21, PF29) are those with an HDBSCAN `-1` noise label. |
| Sequence analysis: 86,665 starts; Wuhan − NL63 release contrasts (+22.6 pp, +19.5 pp); "10 of 11" conditions | Found in `interaction_patterns_report.md`. |
| Integration: well-level phenotype/behaviour tables | Found in `integration_report.md` and `x1_*` tables. The reference populations of the integration table (16,837 all-trajectory S24; 2,448 multi-state; 1,263 restricted starters; 405 immobile starters) were read from `x1_phenotype_behaviour_metrics.csv`. |
| Omicron vs NL63-active, PF11 (global) and PF30 (conditional, multi-state), Calu-3 D1 S24 / D1 S24 t0 / D2 S20 | Re-read from `catalogue_condition_prevalence.csv` (equal-well prevalence and per-well minima/maxima): PF11 4.45/8.01, 4.38/9.93, 10.55/17.13 %; PF30 3.79/0.00, 3.31/0.00, 6.39/2.99 %; every Omicron well range is disjoint from the NL63-active well range. Both families are FULL models. |
| PF07 `duration_s__median` | 29.921416 s in `phenotype_catalogue.csv` (see §3.2). |
| Cleaning "reference" counts (75,808 vs +1,376; strict re-run 75,815) | Present in `cleaning_report.md`; the 7-track difference is **not explained** in the report and the README says so. |
| Raw organizer totals (98,838 tracks; 231,288 DC-MSS segments; 275 movies; 23 wells) | 98,838 and 231,288 appear in `cleaning_report.md`. **26,666,202 localisations** appears only in the organizer's own README (not redistributed), see §4. |

No numerical contradiction between the README and the copied reports was found for the numbers searched. Numbers that appear only inside figure images (not in any text or table file) were not checked.

## 3. Source-report discrepancies

### 3.1 Descriptor counts — apparent inconsistencies that are **not** numerical inconsistencies

Checked against the feature manifests in the code (`code/fingerprint/vfp/manifests.py`), the encoders (`vfp/preprocess.py` for the pilot, `vfpfull/prep.py` for the full dataset) and the pilot report (`fingerprint_pca_and_clustering_report.md` §2). Three different levels are counted and must not be mixed: **conceptual descriptors**, **encoded dimensions** and **supplementary extracted descriptors**.

| Item | Result | Evidence |
|---|---|---|
| Primary conceptual descriptors | **18** = F1 6 + F2 7 + F3 5 | `PRIMARY_F1/F2/F3` |
| Primary encoded columns: 22 vs 24 | **Not an inconsistency.** 22 = reference-level one-hot of `first_state`/`final_state` against `immobile` (3 columns each: 6 + 7 + 3 + 3 + 3), the pilot encoding; 24 = symmetric full one-hot with all four levels (4 columns each), the full-dataset encoding | `categorical_reference="immobile"` in `vfp/preprocess.py`; "symmetric full one-hot, all four levels" in `vfpfull/prep.py`; stated in the development report §16.2 |
| F3: 5 concepts → 9 or 11 encoded columns | **Expected.** 3 numeric + 2 categorical × 3 (reference-level) = 9, or 2 × 4 (full one-hot) = 11 | same |
| Extended conceptual descriptors | **33** = 18 primary + 15 additions (F1 +5, F2 +4, F3 +6; i.e. 11 + 11 + 11) | `EXTENDED_F1/F2/F3_EXTRA` |
| Extended encoded columns | **37** = 33 − 2 categoricals + 2 × 3 one-hot — matches the 37 columns reported for the pilot | pilot report §2.2 |
| Wording "34 conceptual descriptors" (pilot report §2.2) and "16 complementary descriptors" (development report §16.3) | **Off-by-one in the text of the two reports** (the lists they print, the code and the 37 encoded columns all give 33 / 15). This is the only genuine discrepancy in this group; the README uses 33 / 15 and states why | explicit lists; manifests |
| 103-column supplementary temporal table | **Not an inconsistency.** It is a supplementary *extracted* table (transition counts/rates, dwell times, early/late halves …) kept for interpretation and the direct analyses; it is not a conceptual descriptor list and not all of it is clustered | full-extraction report |
| 344-row catalogue vs 18 primary / 33 extended | **Not an inconsistency.** The catalogue documents every screened or derived descriptor with a status (e.g. 38 rows of status `extended_candidate`, a count of catalogue rows, not of the manifest's additions) | `build_feature_catalogue.py` |

### 3.2 PF07 median observation duration — supported

`results/automatic_motion_phenotype_discovery_v1/tables/phenotype_catalogue.csv` gives PF07 `duration_s__median` = **29.921416 s** (the independently checked original catalogue; the copy in this repository gives the same value). The "median observation ≈ 30 s" statement in `final_scientific_findings.md` is therefore **supported** by the catalogue. It is a *catalogue* value: the median trajectory duration in the family's physical profile, i.e. over the members of the family's representative (S24) cluster, pooled over its members rather than computed per population or condition. It must not be confused with population-specific medians, e.g. the median trajectory duration of PF07 members on day 1 / day 2 (35.3 / 22.9 s, integration report), or the median whole-track-immobile durations of Wuhan tracks (16.3 / 10.4 / 13.2 s). The earlier version of this review wrongly listed the value as unverified.

### 3.3 Remaining discrepancies inside the source reports (flagged, not silently corrected)

| # | Discrepancy | Where it matters | Treatment |
|---|---|---|---|
| 1 | **PF10** is named "predominantly immobile … single transition, no reference match" by the automatic catalogue and "multi-state trajectories dominated by confined → immobile transitions" in the targeted-validation report and Fig. 4 title. | README §10 | Naming note added in §10. |
| 2 | Titles of some panels in the targeted-validation Fig. 4 are truncated in the PNG. | Figures | Not fixed (figures were not regenerated). |
| 3 | The feature-extraction report's environment block lists `hdbscan` as unavailable, while HDBSCAN-based models exist in the clustering run. | Reproducibility | `docs/REPRODUCIBILITY.md` lists hdbscan 0.8.38 as installed in the interpreter that was inspected and tells readers to treat it as required. The reason for the discrepancy was not investigated. |
| 4 | The organizer's description mentions 4 unmatched reclassified segments; our own check found 1 segment labelled `not_in_resu(lts)`. | README §3 | Both numbers given; difference not explained. |
| 5 | A noise-label comparison bug let HDBSCAN noise (`-1`) clusters be chosen as family representatives (PF15, PF21, PF29), per `docs/STAGES.md`. | README §6.3 | Excluded; whether *earlier* phenotype-discovery modules share the bug was **not** re-checked (listed under future work). |
| 6 | `dayfx/io.py` and `dayfx/wide.py` contain a stray non-UTF-8 byte sequence (displayed as `U+FFFD`) in a comment/string; it is present in the original project too. | Code | Left as is (copy is byte-faithful apart from path sanitisation and BOM removal); harmless to execution (files parse). |
| 7 | The "34 / 16" off-by-one wording in two reports (§3.1). | README §4.2 | README states 33 / 15. |
## 4. Claims limited or not verifiable

**Not verifiable from this repository (data not redistributed):** the organizer's raw totals other than those quoted in `cleaning_report.md`; any number that depends on movie-/track-level tables (excluded for size and redistribution reasons); every figure reproduced only inside an image.

**Literature.** Three references were verified during the project (Conca 2025, *Anal Chem* 97(8):4318; Abidine 2022, *Viruses* 14:1836; Naskalska 2019, *J Virol* 93(19)). Several others cited in analysis notes could **not** be verified (Milewska 2014/2018, Castillo 2022, Christie 2022, Lin 2026, Ewers 2005, Schelhaas 2008, Helmuth 2007, DeepSPT 2025). In the README they are labelled as unverified and are not used to support any result. No new literature search was made for the repository. Statements such as "this comparison has not been reported before" are labelled *unverified*.

**"Contribution of Valency".** README §11 describes the role of the literature-search platform from the project owner's statement that a targeted search was made. The search queries, dates, retrieved records and who ran them are **not stored** in the project and are listed as to be supplied by the authors. No result in the README depends on the platform's output.

**Strength of conclusions.** Each finding is labelled by evidence class — [R] repeated across independent replicates/wells in the data, [S] supported but with a stated confound, [H] hypothesis — and ordered by assessed strength. Specific safeguards:

* Cell line, session and acquisition setting are confounded, so cross-line differences are described as differences in *phenotype mix*, not as properties of a virus or a cell.
* FULL models were fitted on all trajectories (not held-out); S24 models restrict to a single acquisition setting. Recurrence across models is **not** independent validation.
* No statement is made about binding, unbinding, internalisation, endocytosis or infectivity; "immobile" and "confined" are DC-MSS states. The wording of §11 avoids "multivalent" for our data (valency was not measured).
* "Sequence-aware fingerprints" (README §14) are presented as a hypothesis, not a result; they are motivated by specific findings (README §14.1).
* **Omicron vs NL63-active (PF11, PF30; README Finding 6a)** is labelled *supportive*, not robust: the D1 t0 population is a subset of D1 S24, so there are two independent days; acquisition settings differ between days (S24 vs S20); both families are FULL (not held-out); these contrasts received no additional duration-standardised validation. It is explicitly **not** a claim that Wuhan and Omicron are equivalent, and the weaker Omicron–Wuhan candidates (PF25, PF13, PF18, PF28) remain exploratory.
* **S24 restriction** controls the nominal acquisition setting only, not day, density, field of view or preparation (README glossary).
* **Multi-state F1 models** use position-based features but select their population by the DC-MSS state classification, so they are not independent of the state definition (README §§6, 9).
* **Time-course contribution analysis** (README §9, Finding 7) is *not* used to conclude that reversible/interrupted families explain most of the immobility increase: families overlap, reference populations differ and no duration standardisation was applied.
* **Cell-line comparison** (README Finding 5) is matched for setting (S20), window (t0) and duration; the remaining cell-line/session confounding cannot be resolved.
* **Integration table** (README §9) now names the eligible reference population (denominator) of each row; purity/coverage/baseline values are not comparable across rows with different references.
* **Robustness of direct sequence results** is not generalised: it holds for the selected headline contrast and fails for several others (README §8).
* The README does not claim that the full pipeline was independently reproduced (see below).

## 5. Reproducibility status

* The repository contains the code that produced the results, organised by stage (`docs/STAGES.md`). Scripts were **not re-executed** for this repository: the copies are byte-faithful except for (a) removal of 11 UTF-8 BOMs, (b) replacement of absolute machine paths in 74 files by the placeholder `C:\PROJECT_ROOT`, which can be set back with `tools/set_project_root.py`. All 147 Python files parse.
* The path-rewriting helper was tested on a temporary copy only.
* The order of the commands for the S24 re-run is **not** recorded in a single driver script; `docs/STAGES.md` lists what is known.
* The original screening / preview / reliability notebooks exist only as extracted code plus one original notebook (`code/original_notebooks/`).
* The input data are not included (see `docs/DATA_AVAILABILITY.md`), so the pipeline cannot be run from this repository alone.

## 6. Confidentiality and repository-safety scan

Scan of all 755 files in the repository (images skipped for text search):

| Check | Result |
|---|---|
| Personal user name, Windows profile paths, interpreter path, assistant-tool config folder | **None** in code, notebooks, reports, tables, logs (the placeholder `C:\PROJECT_ROOT` is used). The only matches of the broad pattern are the word "Anaconda" in two documentation lines (the distribution used) and "credentials/secrets" in `.gitignore` and `DATA_AVAILABILITY.md`. |
| Credentials, tokens, keys, `.env`, certificates, e-mail addresses | None found. |
| Organizer raw files (TrackMate exports, `spots`, `tracks`, `results` tables, movies/TIFF) | None. Five *figure PNGs* have "spots" in their names (n-spots plots); they are images, not data. |
| Cleaned per-position data, parquet / npy / npz / pkl / joblib / h5 / mat files | None. |
| Files larger than 1 MB | Two: `representative_trajectory_gallery.png` (1.6 MB) and `w1_motif_contrasts_all.csv` (1.2 MB). Largest is 1.6 MB; no file exceeds 2 MB. |
| Movie-, track-, spot-, segment-level or membership tables | Excluded by name pattern and by a 1.5 MB size cap (15 over-cap aggregate tables skipped; listed in `docs/DATA_AVAILABILITY.md`). |
| Internal briefs and extraction helpers (assistant prompts, brief extractors) | Excluded. |
| Final size | 755 files, ≈ 44 MB (44.05 MB). |

**Items that need a human decision before publication (not safe to assume):**

1. The `results/` tables and figures are *aggregates* derived from organizer data. Permission to redistribute them (and in particular the trajectory gallery, which shows individual trajectory shapes) should be confirmed with the data owners named in the organizer's documentation.
2. Wells / experiment identifiers (e.g. `240305_Calu3_D1`) and acquisition metadata appear in the tables; confirm they are not restricted.
3. No licence has been assigned to code, documents or results (see `docs/DATA_AVAILABILITY.md`).
4. Authorship is unconfirmed; `CITATION.cff.template` has placeholders only.

## 7. Verdict

* No numerical contradiction between README and copied reports was found for the numbers checked. After the targeted revision, the descriptor-count "inconsistencies" and the PF07 median are resolved (§§3.1–3.2); **seven genuine discrepancies within the source reports remain** (§3.3; one is the off-by-one "34 / 16" wording) and are stated, not hidden, in the README where relevant.
* The conclusions in the README are labelled by evidence class; none is claimed beyond what the cited tables show; the molecular interpretations are explicitly hypotheses.
* Unsuccessful approaches (mathematically optimal single partition; `D_effective_100ms` fragility; reversal of several associations on day 2; HDBSCAN noise labels; unexplained Wuhan day effect) are reported in the README and in `docs/STAGES.md`.
* The repository contains no organizer raw data and no detected confidential material, but **publication should wait** for the decisions in §6.

## 8. Targeted README revision (this update)

Changes made after the first review, without any new analysis: (1) descriptor-count wording resolved against the manifests and encoders (§3.1); (2) PF07 median supported by the catalogue (§3.2); (3) Omicron vs NL63-active results for PF11 and PF30 added to README Finding 6 with their limits, separated from the weaker Omicron–Wuhan candidates; (4) interpretation clarifications (multi-state F1 population selection, time-course contribution, cell-line matching, S24 meaning, integration-table reference populations, PF18 labels vs matched comparisons, non-generalised robustness); (5) README opening replaced by a concise project summary with the disclaimers placed after it; (6) §14 split into three directions; (7) section 16 left empty. Valency usage details were not added.

Literature and Valency — final documentation update (17 December 2026). Previously unverified key references have been checked against bibliographic records, abstracts or accessible publisher material. README Section 11 now contains a reconstructed chronology of the Valency-assisted literature research, linked publications, concrete methodological and biological case studies, and an explanation of how the literature informed our scientific decisions. Exact original query strings and complete search-result exports remain unavailable. Valency-assisted research is distinguished from supplementary literature searches, and no literature-based hypothesis is presented as an experimentally established mechanism.
