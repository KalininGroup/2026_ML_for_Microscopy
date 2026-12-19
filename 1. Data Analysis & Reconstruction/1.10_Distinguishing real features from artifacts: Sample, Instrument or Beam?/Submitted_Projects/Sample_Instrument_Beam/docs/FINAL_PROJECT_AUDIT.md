# Final project audit: TEM-view Challenge 5 / Challenge 1.10

Audit date: 2026-12-18. Auditor role: Phase 3B (machine learning) owner, as defined in the original team
handover. This document records the repository state *before* Phase 3B changes, the verification performed, and
the actions taken.

## 1. Workspace and provenance verification

| Check | Result |
|---|---|
| Working repository | `Project 1.10/`, clone of `https://github.com/Nuga-D/TEM-Hackathon-2026` (remote `origin`, branch `main`) |
| `main` HEAD at audit start | `ba8c451` (Merge PR #1 `phase3a-physics`) |
| Other branches | `phase3a-physics` (= `927e37a`, merged), `phase3b-contingency` (`049b841`, unmerged, authored by David on 2026-12-17) |
| Tags | `phase2-complete` → `ae1b011`; `phase3a-physics-frozen` → `927e37a` |
| Uncommitted work at start | None. The directory was empty, and the repository was freshly cloned into it |
| Submodule `official/` | URL `https://github.com/Advanced-EM/TEM-view-hackathon-2026.git`, HEAD `8cc3755640e0c2b881a4c56113390a2a989ed2cc` = pinned revision, worktree clean |
| Official dataset | `official/challenges/05-sample-instrument-beam/data/`: `cases.csv` (90 rows: 30 dev, 60 test), `dev_labels.csv` (30 rows, 10 per class), `series/case-000.npz` … `case-089.npz` (90 files, each `frames` 5×112×112 uint16 and `stage_nm` 5×2) |
| Duplicate/substitute datasets | **None found.** A search of the home directory for `cases.csv`, `dev_labels.csv` and `case-000.npz` found the challenge data only inside `official/` |
| Sibling directories | `../Machine-Learning-for-Microscopy-Hackathon-3/` (+ `.zip`) and `../Project1.17_local_archive_2026-12-18/` belong to an unrelated project (1.17, HZO grain segmentation). They were not modified |
| Temporary items created by this audit | `.venv/` (git-ignored Python 3.13.3 environment) and a scratch git worktree at `/tmp/tem_repro` used to re-run Phase 2 without touching committed artifacts. The worktree is removed after use |

**Handover document.** Two copies of "TEM image variation classification: Project handover and proposed team
responsibilities" exist locally. The **original** (earlier, two-person version) assigns Phase 3A to David
(A1–A4) and Phase 3B to Umar (B1–B4). A later revision adds a third team member and re-splits Phase 3B into B/C
work packages. Per instruction, only the original is used. B1–B4 there are:

- B1: reproduce Phase 2 results using the existing 20 features; inspect classification errors.
- B2: compare regularized and hierarchical classifiers, feature selection and thresholds inside training folds.
- B3: evaluate repeated stratified and specimen-held-out performance, metadata dependence and uncertainty.
- B4: deliver the modular model pipeline, comparison tables, confusion matrices, ablations and the Phase 3B report.
- Joint integration: Umar leads model evaluation and `predictions.csv` export.

## 2. Challenge requirements (from the pinned official README and scorer)

- 90 five-frame series (5 × 112 × 112 counts, 2 s apart), logged stage positions with ~0.02 nm readout error.
- Classes: `sample` (only stage motion), `instrument` (focus step, astigmatism step, unlogged drift, detector
  defect fixed in the frame), `beam` (dose-driven radiolysis / knock-on damage).
- Score = mean of 100 × macro-F1 over all test cases and 100 × macro-F1 over contested specimens (`gr`, `bio`).
  Per class, F1 = 0 when TP = 0 (official `score_origin.py`).
- **Stated class-admissibility knowledge:** "UiO-66 (`mof`) only occurs as `beam`, and Au, Si and SrTiO₃ never do:
  in those cases knowing your materials is fair." Phase 3B uses this as an explicit, non-learned prior.
- Submission: `predictions.csv` with columns `case,origin`.
- References: always-sample 15.5; most-common-per-specimen ≈ 34; public baseline 50.2 (test).

## 3. Completion matrix (state at audit start)

| Component | Status | Evidence | Problems found | Action taken |
|---|---|---|---|---|
| Phase 1 baseline audit | Complete | `docs/PHASE1_TECHNICAL_REPORT.md`, `results/baseline_dev_*` | Committed CSVs have CRLF line endings (Windows) | Baseline re-run on Linux: predictions **identical** (content) for all 90 cases |
| Phase 2 registration, detector, 20 features | Complete | `src/phase2/*`, `results/phase2/features_v2_all_cases.csv` (all 90 cases) | Extraction is slow (~35 min serial) | Re-extracted in a scratch worktree: all 30 dev cases and 88/90 cases agree to < 1e-4 relative. Test cases 068 (2.9 %) and 007 (0.06 %) differ slightly because of a sub-pixel optimum that depends on platform floating point |
| Phase 2 classifiers / validation | Complete, with caveats | `results/phase2/model_performance.csv` | (i) The headline model (LDA + specimen, 63.3 %) was chosen as the best of 14 model × protocol cells after seeing the results (selection bias); (ii) the table mixes `fitted_development` (in-sample, up to 100 %) with CV rows; (iii) only 5 × 5 repeats | Re-run `python -m src.phase2.modeling` in the scratch worktree: **all 27 model × protocol rows reproduce exactly** (max abs diff 0.0; `results/phase3b/b1/phase2_metric_reproduction.csv`). Phase 3B reports nested, selection-aware estimates |
| Phase 3A.1 physical audit | Complete | `results/phase3a1/*` | n/a | Read; findings used in error analysis |
| Phase 3A.2 six features | Complete (dev only) | `results/phase3a2/development_features_phase3a2.csv` | Dev only, no test extraction | Re-extracted dev with the unchanged extractor: max abs diff 9e-10. **Test extraction performed** (`results/phase3b/features/test_features_frozen26.csv`, 60/60 valid) |
| Phase 3A.3 freeze | Complete | `frozen_feature_schema.json`, `PHYSICS_HANDOVER_TO_ML.md` | `reproducibility_manifest.json` stores CRLF checksums, so naive checks fail on LF checkouts | All 8 frozen files verified identical modulo line endings (`tests/test_phase3b_data.py`) |
| Phase 3B contingency (branch) | Partial, unmerged | `origin/phase3b-contingency` | Primary model chosen from 56 configurations evaluated on the same outer folds (optimistic); no test features, no predictions | Preserved untouched; its configurations are re-evaluated as references inside the Phase 3B pipeline |
| B1 reproduction / error analysis | Missing | none | n/a | Implemented: `src/phase3b/b1_audit.py` |
| B2 model comparison | Missing on `main` | none | n/a | Implemented: `src/phase3b/experiments.py`, `refine.py` |
| B3 rigorous validation | Missing on `main` | none | n/a | Implemented: repeated 10×5, LOSO, leave-two-specimens-out, nested selection, bootstrap / Wilson CIs |
| B4 modular pipeline | Missing | none | n/a | Implemented: `src/phase3b/`, `configs/`, `tests/` |
| Test features (26) | Missing | none | n/a | Extracted with frozen code, schema-verified |
| `submission/predictions.csv` | Missing | none | n/a | Generated by `src/phase3b/predict.py` and structurally validated |
| Tests | Missing (only `verify_*` scripts) | none | n/a | `tests/` pytest suite added (30 tests, all passing) |
| Final report / reproducibility guide | Missing | none | n/a | `docs/FINAL_TECHNICAL_REPORT.md`, `docs/REPRODUCIBILITY_GUIDE.md` |

## 4. Scientific findings of the audit

1. **The frozen 26-feature summaries limit performance, not the classifier choice.** Under nested validation,
   regularized models on F26 reach ≈ 50–63 % accuracy whichever model family is used (see the B2 sweep). The
   physical cause was traced to two information losses:
   - *Interpolation-limited residuals.* Full-resolution comparison after cubic sub-pixel shifts leaves residuals
     tens to thousands of times above the Poisson level on high-count crystalline specimens (Au, Si, STO),
     masking real changes.
   - *Temporal pattern collapse.* Phase 2/3A summarise change relative to frame 1. The decisive physics is the
     pattern across all 10 frame pairs (block pattern = step; growth with |i−j| = dose accumulation).
2. **Stage-convention check.** In every dev case, image content moves by −stage/pixel (unconstrained phase
   correlation). SrTiO₃ lattice periodicity (~4.4 px) makes absolute drift unobservable for that specimen, and
   several non-periodic *sample* cases show 1–3 px accumulated residual displacement. Drift magnitude alone is
   therefore weak evidence in this simulator.
3. **Metadata.** One-hot specimen encoding cannot generalise under leave-one-specimen-out (unseen category). The
   README admissibility prior is task documentation, not a learned shortcut, and is applied as a mask.
4. **Covariate shift.** Several frozen test features exceed dev ranges (e.g. detector-coordinate evidence 12.3
   vs. 1.9 on dev; quadrupole step 0.45 vs. 0.19).
5. **Small-sample caveat.** With 30 cases, a single case changes accuracy by 3.3 points. All dev metrics are
   reported with intervals and are exploratory.

## 5. Can the repository support completion?

Yes. The pinned official data, frozen extractors and documented interfaces were sufficient to extract features
for the 60 test cases and generate predictions without hidden labels. No external dataset, credential or
permission was required. Phase 3A.2 synthetic validation requires a separate TEM-view checkout and Node.js; it was
**not** re-run because no Phase 3B result depends on it (the frozen dev features reproduce to 1e-9).

## 6. Final deliverable status (end of Phase 3B)

| Deliverable | Status |
|---|---|
| B1 reproduction and error audit | Complete (`results/phase3b/b1/`) |
| B2 sweep, 216 configurations × 3 protocols | Complete (`results/phase3b/experiments/sweep_summary.csv`) |
| B3 nested selection (2 shortlists × 3 protocols), uncertainty, permutation test | Complete (`selection_summary.csv`, `results/phase3b/uncertainty/`) |
| B2 refinement stage (`refine.py`) | Implemented and tested; **not run** (stopped for time). No results claimed |
| B4 pipeline, configs, tests | Complete; `pytest tests` → 30 passed |
| Test features (frozen 26 + supplementary) | Complete, schema-verified, 60/60 valid |
| `submission/predictions.csv` | Final. Regenerated from `configs/final_model.yaml` on 2026-12-18, byte-identical (SHA-256 `6160ff62…4dcc9f`); validated (header `case,origin`, 60 unique IDs = official test split, valid labels); accepted by the unmodified official scorer (format check, `results/phase3b/final/official_scorer_acceptance.json`) |
| Literature review (2022–2026 window) | `docs/VALENCY_LITERATURE_REVIEW.md`: 22/22 references verified by Crossref/DOI/official source. **Valency MCP was unavailable**; web search plus Crossref was used and disclosed |
| Research paper | `docs/FINAL_RESEARCH_PAPER.{md,pdf,docx}` |
| Two-page paper | `docs/TWO_PAGE_RESEARCH_SUMMARY.{docx,pdf}`: two-column IEEE-style paper; the DOCX is the editable source and the PDF is its LibreOffice export; exactly 2 pages |
| Commit / push | Authorised by the Phase 3B owner on 2026-12-18. Committed on branch `phase3b-ml`, pushed, tagged `phase3b-final` |
| Competition submission | Not performed (not requested). The prediction file is committed for the team's submission |

## 7. Scientific audit of the final Phase 3B work

| Risk | Assessment | Mitigation / evidence |
|---|---|---|
| Feature-development bias | **Present, not removable.** S (and Phase 3A) were designed after inspecting the 30 dev cases | S designed from physical reasoning; label-free; frozen by SHA-256 after one iteration and before any CV (`supplementary_v1_freeze.sha256`); disclosed as a limitation in the paper and report |
| Model-selection optimism | Controlled | Pre-declared shortlist; nested selection inside every outer fold; procedure (not selected model) is the headline; sweep maxima labelled optimistic |
| Pre-processing leakage | Controlled | Imputation, scaling, feature selection and tuning fitted inside training folds; spy-estimator test (`tests/test_phase3b_validation.py`) |
| Test-label leakage | None | Labels are not distributed; the test loader never reads a label source; manifest records `test_labels_accessed: false`, `test_feedback_used_for_selection: false` |
| Specimen prior | Legitimate | Taken verbatim from the official README; non-learned mask; physically plausible (MOF radiolysis literature); effect reported separately |
| Specimen generalisation | Measured | LOSO and L2SO in addition to repeated stratified CV; one-hot specimen encoding shown not to generalise |
| Statistical uncertainty | Large | n = 30; bootstrap and Wilson intervals; permutation test (final candidate, p = 0.032, 30 permutations); the 95 % target is not supported |
| Earlier team results | Optimistic headlines identified | Phase 2 best-of-14 and contingency best-of-56 relabelled; all earlier artifacts preserved unchanged |
| Documentation accuracy | Corrected | Permutation test described precisely: final candidate, repeated 5×5, selection step not inside the test |
| Literature | Within the mandated 2022–2026 window | All pre-2022 references from an earlier draft removed; automated check in `src/phase3b/build_documents.py` |
