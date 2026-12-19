# METRIX v1 — Freeze Record (3.19 Know When to Stop)

- Project: **METRIX — Reliability-Aware Microstructure Analysis** (dFRYX LAB)
- Freeze timestamp: 2026-12-16 (Thai time), before running `scripts/run_outer.py`
- Working plan: Revised Plan; Expected Output, Scientific Concept and Evaluation Protocol unchanged
- Scope: starter dataset only (`data/processed`, 12 ROIs from 3 specimens, 4 views each). The Full Dataset (HCCI Extended Track) is **not** part of METRIX v1.

## 1. What is frozen

### Estimator
- Preprocessing: the starter's per-image 1st/99th percentile normalization (`reliable_sem.core.normalize`), image-only.
- Base predictor: **Otsu threshold** per view. Bright/dark polarity per view is fitted only on training ROIs by mean IoU (`fit_base(..., method="otsu")`), exactly as in the starter Otsu baseline.
- Calibration: **view-specific**.
  - `bse_low`, `bse_high`: no additive calibration (raw Otsu fraction).
  - `se_low`: additive offset fitted on cross-fitted training records: for each training specimen, a base model is fitted on the other training specimen(s); residuals `reference_fraction - raw_se_low_fraction` are averaged over those held-out training records. When only one training specimen exists (inner loop), the offset is fitted in-sample on that specimen.
  - Why: the inner-validation diagnosis showed raw SE over-estimates carbide fraction by about +22 pp on average, while BSE bias varies in sign across specimens and an additive offset hurts BSE. Offset calibration is a one-parameter correction, not tuned per ROI or per outer fold.
- Fusion: arithmetic mean of the two detector fractions in the pair.
  - Stage 1 pair: `0.5 * (bse_low_fraction + se_calibrated_fraction)`.
  - Stage 2 pair: `0.5 * (bse_high_fraction + se_calibrated_fraction)`.
  - Mask shown for a stage pair is the BSE mask of that stage (each mask is a valid Otsu segmentation; the fused fraction is the reported measurement).

### Sequential and stopping policy (primary: `METRIX_adaptive`)
1. Always acquire `bse_low` and `se_low`.
2. Compute cross-detector mask disagreement `D_low = 1 - IoU(mask_bse_low, mask_se_low)` (image-only).
3. If `D_low <= T` (default **T = 0.70**), **stop**, accept the Stage-1 fused fraction, reliability score `1 - D_low`.
4. Otherwise request/acquire `bse_high` (paying its full cost on top of both Stage-1 views), compute `D_high = 1 - IoU(mask_bse_high, mask_se_low)`.
5. If `D_high <= T`, accept the Stage-2 fused fraction; otherwise **abstain** with reason `abstain_high_se_mask_disagree`.

No label enters evidence extraction, fusion, disagreement or the decision function (`tests/test_v1.py` leakage tests, plus label guards in the runner).

### Frozen controls and ablations (same outer folds, same estimator/calibration where applicable)
- `METRIX_pair`: fixed pair acquisition `bse_low + se_low`, always accept Stage-1 fused fraction (no escalation/abstention). This is the fixed-cost stopping point implied by the paired cross-detector measurement.
- `METRIX_high_pair`: `bse_low + se_low + bse_high`, always accept Stage-2 fused fraction.
- `METRIX_fixed_low`: `bse_low` only, raw fraction, always accept.
- `METRIX_fixed_high`: `bse_low + bse_high`, raw high fraction, always accept.
- `se_calibrated`: `bse_low + se_low` charged, prediction = calibrated SE fraction only (no BSE in the number), always accept.
- `training_mean` (starter control): training-specimen mean reference fraction, `bse_low` charged, no meaningful IoU (`null`).
- Starter baselines `always_low`, `always_high`, `random_upgrade` (seeds 0–19) and `quality_gate`/`quality_gate_abstain` come from `scripts/run_baseline.py --method otsu` (already reproduced under `results/public_otsu`).
- Equal-cost random comparator for the adaptive policy: within each outer fold, choose uniformly at random the same number of escalated ROIs as `METRIX_adaptive` escalated in that fold; prediction is Stage-1 fusion for non-escalated and Stage-2 fusion for escalated ROIs; accept all; seeds 0–19. This gives exactly equal cost (same view costs per ROI for the standard 1024x1024 crop) at full coverage.
- Budget sweep: random escalation of k = 0,1,2,3,4 ROIs per outer fold (20 seeds each) versus the adaptive policy's threshold sensitivity curve `T in {0.50, 0.55, ..., 0.95}`. All thresholds are reported; T=0.70 is the pre-specified primary operating point.

### Selection history and caveats (must be reported)
- Candidate selection used **training specimens only** via leave-one-specimen-out inner validation inside each outer fold (`results/v1_inner`). The inner loop trains on one specimen and validates on the other training specimen; this is harsher than the final outer training (two specimens).
- On inner validation (24 fold-context rows from 12 ROIs x 2 contexts), raw Otsu BSE gave MAE 15.67 pp (`bse_low`) / 14.41 pp (`bse_high`), raw SE 22.87 pp, calibrated SE 11.68 pp, paired fusion 11.61 pp, high+SE fusion 10.87 pp.
- Inner mask-disagreement gating was **weak**: mask disagreement AUROC for fusion error > 5 pp was about 0.69, and at T=0.70 the adaptive policy cost 41.1M proxy units with accepted MAE 9.00 pp at coverage 0.92, wrong-stop 0.58 of all / 0.64 of accepted; `METRIX_pair` achieved MAE 11.61 pp at coverage 1.0 and 20.1M. At lower T, adaptive error improved (e.g. T=0.55: coverage 0.33, accepted MAE 7.93 pp) only by escalating most ROIs toward always-high cost. This is recorded as a **negative/weak result for the disagreement gate**, not hidden.
- T=0.70 was chosen on inner validation as a coverage/cost compromise (it retains 0.92 coverage while avoiding most escalations); it was **not** chosen using outer-test outcomes. Sensitivity over all thresholds is reported so the operating point cannot be cherry-picked.
- **Outer-test exposure disclosure:** `scripts/diagnose_views.py` was earlier run in evaluator-only mode and printed outer-test view predictions and labels for all 12 ROIs. The outer test is therefore **no longer pristine**. No outer outcome was used to fit parameters or choose T, but the team has seen outer summaries. All outer numbers below are retrospective/exploratory validation on a previously exposed benchmark, not pristine held-out confirmation. This must appear in the report, notebook, README and presentation.
- The starter masks are approximate annotations; only 3 specimens; the proxy cost is dwell-based and not instrument time or electron dose.

## 2. Metrics and aggregation (unchanged from `docs/evaluation.md`)
- Fraction error: `100 * |prediction - reference_fraction|` in percentage points (pp); tolerance 5 pp.
- Accepted coverage: fraction of ROIs accepted.
- Wrong-stop reported with **both denominators**: (a) wrong accepted / all ROIs; (b) wrong accepted / accepted ROIs. If no accepted ROIs in a specimen, conditional error is undefined (`null`) and skipped in macro-average; per-specimen coverage is shown.
- IoU: BSE mask of the stage used for the reported number vs reference mask; `null` for training mean.
- Cost proxy per ROI: sum over distinct requested views of `dwell_seconds * 1e6 * 1024 * 1024`; upgraded ROI pays `bse_low + se_low (+ bse_high)`; cached re-reads are free. Report total cumulative proxy cost and per-ROI mean, plus per-specimen breakdown.
- Aggregation: mean within each specimen, then macro-average over the three specimens. No pixel-level significance claims.

## 3. Frozen outer evaluation steps (`scripts/run_outer.py`)
1. For each outer-held-out specimen: fit polarity and SE offset on the other two specimens only (guarded label loader raises on any outer ROI label access).
2. Extract `FinalEvidence` for the 4 held-out ROIs using images only.
3. Apply each policy/decision rule above; evaluate against labels only after decisions.
4. Run equal-cost random seeds 0–19, threshold sensitivity, and budget sweep.
5. Write `results/v1_outer/{rows.csv,summary.json,policies_summary.csv,budget_sweep.csv,threshold_sensitivity.csv}`.
6. Run once; no re-tuning after seeing outer results. Any later change requires a v2 with explicit disclosure.

## 4. Pre-specified interpretation rules
- Primary endpoints: `METRIX_adaptive` error/coverage/wrong-stop/cost; `METRIX_pair` is the key ablation testing whether the adaptive gate adds value beyond simply acquiring the cheap complementary detector.
- If `METRIX_adaptive` does not beat `METRIX_pair` or equal-cost random on accepted error and wrong-stop at acceptable coverage, report that plainly: the scientific contribution is the cross-detector SE calibration/fusion plus an honest negative result on disagreement-triggered escalation for this dataset.
- Claude/LLM involvement in METRIX v1 results: **none** ($0 spent). All results are deterministic and reproducible without any API key. Any future Agentic Decision Layer must be additive, log model/prompt/outcome, and never gate the core results.
