# METRIX — Supplementary / Post-hoc Results (17 December 2026)

- Project: **METRIX — Reliability-Aware Microstructure Analysis** (dFRYX LAB), Challenge 3.19 — **Know When to Stop**.
- Version: `METRIX-supplementary-1.0`; code `src/reliable_sem/supp_{common,measurement,reliability,boundary,policy,audit}.py`; runner `scripts/supp_run_all.py`; outputs `results/supplementary/**` (40 files = 39 outputs listed in `supp_outputs_manifest.csv` + the manifest; includes `h_cluster_aware_reliability.json` and `d_immediate_abstain_tgrid.csv`); notebook `notebooks/03_METRIX_supplementary.ipynb`.
- **Frozen v1 is unchanged and immutable:** `results/v1_outer/**` and `results/v1_inner/**` (16 files) were byte-identical before and after the supplementary run (SHA256: `results/supplementary/frozen-sha256-{before,after}.txt`). Re-derivation of fold models with training-only guarded labels reproduces all 72/72 frozen policy rows exactly (max abs diff 0.0).
- **All results here are supplementary / post-hoc and retrospective.** Outer-test exposure disclosure: `scripts/diagnose_views.py` earlier printed evaluator-only outer-test predictions and labels for all 12 ROIs. The outer test is **not pristine**. T=0.70 and all modeling choices were frozen on training-only inner validation before the frozen run, but no result here is independent pristine confirmation.
- **Data scope:** Standard Starter data only — 3 specimens (AsCast, Q980_0h_WC, Q980_9h_AC) × 4 ROIs = 12 ROIs, 4 registered views each (48 images), 1024×1024 crops, 12 approximate reference masks. **Extended Dataset: HOLD / CONDITIONAL GO — not downloaded, extracted, processed, trained or tuned on, and not used in any result** (criteria only in `docs/AMENDMENTS.md` §4).
- **Conditions:** no refit, no hyperparameter/threshold selection on outer data, T = 0.70 fixed, tolerance 5 pp. Frozen predictions/calibration reused throughout.
- **Units and aggregation:** fractions in [0,1]; errors in percentage points (pp): `signed_error_pp = 100 × (prediction − reference)`, positive = over-estimate; `error_pp = |signed_error_pp|`; IoU unitless [0,1]; cost proxy units = `dwell_s × 1e6 × pixel_count` summed over distinct requested views (`pixel_count = 1,048,576`; low dwell 0.3 or 0.5 µs → 314,572.8 or 524,288 units; high dwell 10 µs → 10,485,760 units; always-high total over 12 ROIs = 130,862,284.8; **proxy, not time or dose**). Metrics are averaged within each specimen (4 ROIs), then equal-weight macro-averaged across the 3 specimens; total cost is summed over 12 ROIs. Coverage = accepted/12. Wrong-stop/all = accepted ROIs with error>5 pp / all ROIs; wrong-stop/accepted = accepted ROIs with error>5 pp / accepted ROIs. All-region MAE includes every ROI, with abstained ROIs at their final reported estimate. **Exclusions: none** (all 12 ROIs and 3 specimens included; `training_mean` has null IoU by design; `se_high` is exploratory and not part of frozen v1). Effective n ≈ **3 specimens**.

## 1. Headline findings (honest summary)

1. **All-region vs accepted error.** Frozen `METRIX_adaptive` (T=0.70): coverage **0.9167 (11/12)**, accepted MAE **8.2005 pp**, **all-region MAE 11.3152 pp**, accepted IoU 0.5209 (all-region IoU 0.4802), wrong-stop/all **0.5833**, wrong-stop/accepted **0.6111**, total cost proxy **20,552,089.6** (15.7% of always-high). Always-accept `METRIX_pair`: MAE **11.3020 pp** (all-region = accepted), IoU 0.4801, wrong-stop 0.6667/0.6667, cost 10,066,329.6 (7.7%). **Abstention avoids accepting the 40.55 pp error on `AsCast_Detail_Nital`; it does not remove that reported estimate/error.** All-region adaptive MAE (11.3152 pp) is essentially the same as the always-accept pair (11.3020 pp).
2. **Immediate abstention saves ~51% of the cost proxy at T=0.70 under replay (post-hoc comparator; not a free improvement; not evidence high-dwell is never useful).** `pair_gate_immediate_abstain_no_upgrade` (cheap low-dwell BSE+SE pair; accept if `D_low ≤ 0.70`, else abstain immediately without buying `bse_high`) reduces the cumulative cost proxy from **20,552,089.6** to **10,066,329.6** — a **51.02% reduction** ((20,552,089.6 − 10,066,329.6)/20,552,089.6 = 0.51018; 15.7% → 7.7% of always-high 130,862,284.8). This saving is the cost identity of one `bse_high` view on the single escalated ROI (10,485,760 / 20,552,089.6 = 0.5102). Accepted MAE (**8.2005 pp**), coverage (**11/12 = 0.9167**), accepted IoU (**0.5209**), wrong-stop/all (**0.5833**) and wrong-stop/accepted (**0.6111**) are unchanged; all-region MAE is **11.3020 pp** vs adaptive's **11.3152 pp**. On the single escalated ROI the high-dwell upgrade confirmed disagreement (D_high = 0.924 > 0.70) and changed the reported estimate only marginally (fused 21.66% → 21.50%). **Scope:** at the frozen **T=0.70 only** did escalation change no accept/abstain decision and flip no 5 pp tolerance status (0/12 ROIs); escalation *does* change decisions at other thresholds (full T-grid 0.50–0.95 in §7 and `d_immediate_abstain_tgrid.csv`: accept/abstain decisions differ on 3 / 2 / 2 ROIs at T = 0.50 / 0.60 / 0.65; e.g. at T=0.65 adaptive escalates 5 ROIs and reaches coverage 0.75 vs 0.5833 for immediate abstention). **Mandatory limitations:** wrong-stop remains high — 7 accepted errors > 5 pp among 11 accepted (wrong-stop/all 0.5833, wrong-stop/accepted 0.6111; macro definitions per specimen; pooled 7/11 = 0.6364); coverage is 11/12, not all; the cost proxy is `dwell_s × 1e6 × pixel_count`, not real acquisition time or electron dose; this is a retrospective/post-hoc comparison on an already-exposed outer test with effective n ≈ 3 specimens; it is a cost-proxy saving under replay on one escalated ROI, **not a free or unconditional improvement and not evidence that high-dwell imaging is never useful**.
3. **BSE-only stopping is blind on this dataset.** With D_bse = 1 − IoU(bse_low mask, bse_high mask), all 12 ROIs satisfy D_bse ≤ 0.70, so `bse_only_gate_abstain_high` and `_mean` accept all 12 and cost the same as always-high (130,862,284.8). The useful disagreement signal comes only from the SE cross-check (D_low AUROC 0.875).
4. **Matched controls (exact enumeration grid, no seeds; descriptive positions, NOT significance tests).** The 144 controls are a 12 × 12 enumeration grid of escalation × abstention choices, not independent draws. 12 cost-matched single-escalation controls (coverage 1.00, cost 20,552,089.6): accepted MAE 11.232 ± 0.187 pp (10.678–11.364), wrong-stop 0.6667/0.6667, IoU 0.487. Adaptive's all-region MAE 11.3152 is worse than 8/12 (1 equal, 3 better); its accepted-MAE contrast is at unequal coverage (0.9167 vs 1.00). Among the 144 cost+coverage-matched grid points (coverage 11/12, cost 20,552,089.6): 7 have lower accepted MAE, 1 ties, 136 worse — this mainly reflects that the gate abstained on the single worst ROI (1 of 12 possible abstention choices; 1/12 ≈ 8.3% under random abstention), **not a significance test and not evidence the gate adds value over random**. All-region MAE: 96 grid points better, 12 equal, 36 worse. Equal-cost frozen random seeds 0–19 accept all 12 ROIs (coverage 1.00, **not** matched coverage); only 4 single-ROI subsets exist in the AsCast fold, so the seed SD (±0.06) overstates information — exact enumeration of all 12 single-ROI escalations gives 11.232 ± 0.187 pp (§8).
5. **SE calibration.** Pooled raw SE bias +22.257 pp → calibrated 0.0 pp, but the pooled zero is an **algebraic identity / zero by construction** of fold-mean offsets (e.g. AsCast offset −26.01 = −(20.77+31.26)/2; the three held-out specimen biases sum to zero), not a calibration result. Per-specimen calibrated-SE mean bias remains **−11.27 / −2.23 / +13.50 pp** (AsCast / Q980_0h_WC / Q980_9h_AC) — this spread is the calibration result; raw SE bias was +14.74 / +20.77 / +31.26 pp. BSE bias also flips sign by specimen (+6.61 pp pooled for BSE-low; AsCast −11.76, Q980_0h_WC +18.87, Q980_9h_AC +12.72).
6. **Boundary decomposition (±2 px band).** Only **8.2%** (bse_low), **4.8%** (se_low), **12.3%** (bse_high), **5.0%** (se_high) of XOR segmentation-error pixels lie in the ±2 px boundary band (the band is 4.1% of the image). Most error is bulk: exterior false positives 62.0–84.3% of XOR pixels, interior false negatives 10.7–29.6%. Boundary placement is not the dominant error source under this partition.
7. **Detector / dwell effects.** High-dwell BSE helps 7/12 ROIs and hurts 5/12 (mean Δ abs error −1.26 pp); high-dwell SE vs calibrated SE-low helps 6/12 and hurts 6/12 (mean +2.66 pp); SE cross-check (calibrated SE vs BSE-low) helps 7/12 (mean −5.47 pp); stage-2 upgrade vs stage-1 pair helps 7/12 and hurts 5/12 (mean −0.84 pp) and **flips 5 pp tolerance status for 0/12 ROIs**.
8. **Reliability signal (exploratory; nominal ROI-level p-values downgraded).** D_low for fused-low error > 5 pp (n=12 ROIs, 8 positive / 4 negative): AUROC **0.875**. The nominal ROI-level exact permutation p-values over all 495 label assignments — one-sided p = **0.0242**, two-sided p = **0.0485** — are **exploratory/unclustered** and ignore clustering of ROIs within 3 specimens; they cannot support specimen-generalizable significance claims. **Specimen-cluster-aware descriptive review (effective n = 3 specimens; `h_cluster_aware_reliability.json`):** per-specimen AUROC is **1.0** in AsCast (2 pos / 2 neg) and Q980_0h_WC (2 pos / 2 neg) and **undefined** in Q980_9h_AC (4 pos / 0 neg — all four accepted ROIs exceed 5 pp), so within-specimen discrimination rests on only 2 of 3 specimens; exact within-specimen stratified label permutation preserving each specimen's positive count (36 assignments) gives pooled one-sided p = **0.0278** (descriptive only; it cannot create new specimen clusters); leave-one-specimen-out AUROC range **0.833–1.0**; specimen-cluster jackknife SE **0.100**, descriptive interval **0.444–1.306** (not a formal CI). **Fragility:** excluding the Nital outlier `AsCast_Detail_Nital` leaves AUROC 0.857 (unclustered two-sided p = 0.0727); excluding all Nital ROIs (n=6) drops AUROC to **0.667**; Spearman ρ = 0.49 (Monte-Carlo permutation p = 0.109). D_high: AUROC 0.844 (nominal unclustered p_greater 0.0364, two-sided 0.0727), no-Nital 0.667. Other indicators provide no useful signal (fraction gap 0.344, raw view range 0.469, predicted fraction 0.156, threshold spread 0.719 p=0.141). **Verdict: real but fragile exploratory signal, driven partly by one gross outlier; no specimen-generalizable significance claim.** **Confound (M10):** within-specimen D_low discrimination is confounded with ROI type/etchant/magnification — in AsCast both positives (>5 pp) are Nital and both negatives Vilella; in Q980_0h_WC both positives are Overview and both negatives Detail; Q980_9h_AC has no negatives; with n=4 ROIs per specimen D_low cannot be separated from these factors.
9. **Specimen-level uncertainty.** Adaptive accepted MAE per specimen 3.17 / 8.32 / 13.11 pp; LOSO macro range 5.75–10.72 pp; cluster-jackknife SE 2.87 pp; descriptive 95% interval −4.15 to 20.55 pp (not a formal CI; effective n=3). Coverage per specimen 0.75 / 1.0 / 1.0 (LOSO 0.875–1.0).
10. **Annotation-boundary sensitivity (±1–2 px, assumption-based).** Reference mean fraction 0.3344 (erode 2 px 0.3130, erode 1 px 0.3236, dilate 1 px 0.3441, dilate 2 px 0.3539). Adaptive accepted MAE 8.20 → 8.90 / 9.66 / 7.65 / 7.51 pp; coverage unchanged (label-free decisions); wrong-stop/accepted 0.611 → 0.611 / 0.694 / 0.611 / 0.611; 0 / 0 / 3 / 3 tolerance crossings. Pair accepted MAE 10.59–12.59 pp. Adaptive remains below pair at every perturbation, but wrong-stop counts for some policies change by 1–4 ROIs under ±1–2 px reference shifts.

## 2. (a) Robust measurement checks

Per-ROI/view fractions, masks and threshold sensitivity: `a_view_errors.csv` (96 rows), `a_view_spread.csv`, `a_threshold_sensitivity.csv` / `a_threshold_sensitivity_summary.csv`. Label-free robustness proxy: fraction change when the Otsu threshold moves ±0.02 normalized units on the same image (no labels, no tuning):

| View | Mean fraction spread (pp) | Max spread (pp) | n |
|---|---:|---:|---:|
| bse_low | 4.68 | 5.79 | 12 |
| se_low | 6.85 | 8.47 | 12 |
| bse_high | 2.92 | 4.72 | 12 |
| se_high | 6.87 | 11.49 | 12 |

Measurements are reproducible and mask fractions equal `mask.mean()` exactly; high-dwell views are less threshold-sensitive than low-dwell views (BSE) but single-threshold uncertainty (~3–7 pp mean spread) is of the same order as the 5 pp tolerance, so threshold sensitivity alone cannot certify the tolerance. Raw four-view range and threshold spread as reliability scores are tested in §5.

## 3. (a) Specimen bias and calibration diagnostics

Data: `a_specimen_bias.csv`, `a_calibration_diagnostics.json`. Per-specimen mean signed error (pp) and MAE (pp), n=4 ROIs/specimen:

| Specimen | bse_low signed / MAE | se_low raw signed / MAE | se_low calibrated signed / MAE | bse_high signed / MAE | fused_low_se signed / MAE | fused_high_se signed / MAE |
|---|---:|---:|---:|---:|---:|---:|
| AsCast | −11.76 / 15.41 | +14.74 / 16.60 | −11.27 / 11.27 | −10.76 / 15.28 | −11.52 / 12.47 | −11.02 / 12.27 |
| Q980_0h_WC | +18.87 / 18.87 | +20.77 / 20.77 | −2.23 / 5.81 | +18.54 / 18.54 | +8.32 / 8.32 | +8.16 / 8.16 |
| Q980_9h_AC | +12.72 / 12.72 | +31.26 / 31.26 | +13.50 / 13.50 | +8.44 / 9.40 | +13.11 / 13.11 | +10.97 / 10.97 |
| Pooled (12 ROIs) | +6.61 | +22.257 | 0.0 | +5.41 | — | — |

Calibration offset estimation (training-only specimen-held-out cross-fitting inside each outer fold; 8 training ROIs per fold, residual = reference − raw `se_low` fraction):

| Outer fold held out | Offset (pp) | Frozen offset (pp) | Residual SD (pp) | SE of mean (pp) | Normal-approx 95% interval (pp) | Training-specimen residual means (pp) |
|---|---:|---:|---:|---:|---|---|
| AsCast | −26.0145 | −26.0145 | 8.40 | 2.97 | [−31.83, −20.19] | Q980_0h_WC −20.77; Q980_9h_AC −31.26 |
| Q980_0h_WC | −22.9985 | −22.9985 | 13.03 | 4.61 | [−32.03, −13.97] | AsCast −14.74; Q980_9h_AC −31.26 |
| Q980_9h_AC | −17.7568 | −17.7568 | 10.29 | 3.64 | [−24.88, −10.63] | AsCast −14.74; Q980_0h_WC −20.77 |

**Interpretation.** The single additive SE offset is estimated with SE ≈ 3.0–4.6 pp and removes the pooled +22.26 pp over-estimate; the pooled calibrated bias 0.0 pp is an **algebraic identity / zero by construction** (each held-out specimen's bias is its raw bias minus a training-fold mean, and the three folds average those training means), not a calibration result. With image-only Otsu and no fitted threshold/polarity variation, "cross-fitted" residuals reduce to the training-ROI residual mean within each outer fold. The calibration result is the per-specimen residual spread: **−11.27 / −2.23 / +13.50 pp**; the offset improves every specimen's SE MAE (16.60→11.27, 20.77→5.81, 31.26→13.50 pp) but cannot remove specimen-specific bias, and Q980_9h_AC remains over-estimated by both detectors. No correction guarantees improvement on a new specimen.

## 4. (a) Phase interior / boundary segmentation errors

Data: `a_region_error_decomposition.csv` (12 ROIs × 4 views), `a_error_decomposition_summary.csv`. Label-aware diagnostic only. Reference mask R; 8-connected 3×3 element, 2 iterations, image border treated as matrix: interior = erode₂(R); band = dilate₂(R) & ~interior; exterior = ~dilate₂(R). Every XOR pixel is exactly one of interior FN, exterior FP or band error; signed contributions sum to the signed fraction error (asserted in code and tests).

| View | Mean abs error (pp) | Boundary band share of XOR error | Interior FN share | Exterior FP share | Band share of image | Mean signed band contribution (pp) | Mean signed interior-FN contribution (pp) | Mean signed exterior-FP contribution (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bse_low | 15.67 | 8.2% | 29.6% | 62.1% | 4.1% | +0.46 | −9.07 | +15.22 |
| se_low | 22.87 | 4.8% | 20.8% | 74.3% | 4.1% | −0.22 | −8.45 | +30.93 |
| bse_high | 14.41 | 12.3% | 25.7% | 62.0% | 4.1% | +0.28 | −7.13 | +12.25 |
| se_high (exploratory) | 30.78 | 5.0% | 10.7% | 84.3% | 4.1% | −0.02 | −3.89 | +34.49 |

Shares are specimen-macro averages; signed contributions are means over 12 ROIs. Under this partition, boundary-band errors are a small minority of XOR pixels; the fraction error is dominated by bulk threshold bias — Otsu masks claim carbide far outside the reference (exterior FP, positive bias) while missing some carbide inside eroded reference regions (interior FN). Caveat: the reference annotation boundary is approximate and the ±2 px band is a diagnostic convention, not corrected truth.

## 5. (b, h) Fraction-specific reliability indicators and specimen sensitivity

Data: `b_reliability_roi_table.csv`, `b_reliability_associations.csv` (46 score×family combinations), `b_fraction_level_bins.csv`, `h_specimen_metrics.csv`, `h_loso_jackknife.csv`, `h_cluster_aware_reliability.json`. Target: absolute error of the named prediction family > 5 pp. The nominal ROI-level exact permutation AUROC enumerates all C(n, n_pos) label assignments (n=12, 8 positive/4 negative for fused predictors → 495 permutations); one-sided p_greater = fraction with AUROC ≥ observed; two-sided p = fraction with |AUROC−0.5| ≥ observed. These nominal p-values are **exploratory/unclustered only**: they treat the 12 ROIs as exchangeable and ignore ROI clustering within 3 specimens, so they cannot support specimen-generalizable significance claims. Cluster-aware descriptive results (`h_cluster_aware_reliability.json`, computed in `supp_reliability.py`): per-specimen AUROC 1.0 / 1.0 / undefined (only 2 of 3 specimens have both classes), exact within-specimen stratified label permutation (36 assignments preserving per-specimen positive counts) pooled one-sided p = 0.0278 (still descriptive only; effective n = 3 specimens), LOSO AUROC range 0.833–1.0, specimen-cluster jackknife SE 0.100, descriptive interval 0.444–1.306 (not a formal CI). **Confound:** within-specimen AUROC is fully aligned with ROI type/etchant/magnification at n=4 per specimen (AsCast positives both Nital, negatives both Vilella; Q980_0h_WC positives both Overview, negatives both Detail; Q980_9h_AC all positive), so within-specimen discrimination cannot be attributed to D_low alone. Spearman p: asymptotic plus 20,000-draw Monte-Carlo permutation (seed 20261217) — also nominal/unclustered. No confidence intervals are claimed for individual scores.

| Prediction family | Score (availability) | n / pos | AUROC | nominal p one-sided* | nominal p two-sided* | Spearman ρ (MC p) | Excl. Nital outlier | Excl. all Nital (n=6) | LOSO range |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| fused_low_se | D_low (online, stage-1) | 12 / 8 | **0.875** | 0.0242 | 0.0485 | 0.490 (0.109) | 0.857 | 0.667 | 0.833–1.000 |
| fused_low_se | \|SE_cal − BSE_low\| pp (online) | 12 / 8 | 0.344 | 0.816 | 0.461 | −0.091 (0.781) | 0.286 | 0.222 | 0.167–0.688 |
| fused_low_se | fused low predicted fraction (online) | 12 / 8 | 0.156 | 0.976 | 0.073 | −0.385 (0.214) | 0.179 | 0.222 | 0.000–0.250 |
| fused_low_se | raw 4-view range pp (**not online**) | 12 / 8 | 0.469 | 0.596 | 0.933 | 0.119 (0.718) | 0.393 | 0.222 | 0.417–0.500 |
| fused_low_se | threshold spread BSE-low pp (online) | 12 / 8 | 0.719 | 0.141 | 0.283 | 0.175 (0.581) | 0.821 | 1.000 | 0.625–0.833 |
| fused_low_se | reference fraction (evaluation-only) | 12 / 8 | 0.188 | 0.964 | 0.109 | −0.434 (0.159) | 0.071 | 0.000 | 0.000–0.375 |
| fused_high_se | D_high (online after high view) | 12 / 8 | 0.844 | 0.0364 | 0.0727 | 0.413 (0.184) | 0.821 | 0.667 | 0.750–1.000 |
| adaptive_final | D_low (online, before any escalation) | 12 / 8 | 0.875 | 0.0242 | 0.0485 | 0.490 (0.109) | 0.857 | 0.667 | 0.833–1.000 |
| bse_low | threshold spread BSE-low pp (online) | 12 / 9 | 0.815 | 0.0727 | 0.145 | 0.056 (0.870) | 0.917 | 0.875 | 0.667–0.800 |
| bse_high | predicted fraction (online after high) | 12 / 8 | 0.8125 | 0.0545 | 0.109 | 0.217 (0.496) | 0.929 | 0.800 | 0.625–1.000 |

\*Nominal unclustered ROI-level permutation p-values are exploratory only; they assume exchangeability of the 12 ROIs and ignore specimen clustering (effective n ≈ 3 specimens). Do not cite them as specimen-generalizable significance.

- **Honest reading:** D_low is the only online stage-1 signal with a nominally small *unclustered* permutation AUROC, but the evidence is fragile and clustering-aware review downgrades it further. Per-specimen AUROC is 1.0 in AsCast and Q980_0h_WC (2 pos/2 neg each) and undefined in Q980_9h_AC (all 4 ROIs exceed 5 pp), so within-specimen discrimination rests on only 2 of 3 specimens; the within-specimen stratified permutation (36 assignments) gives pooled one-sided p = 0.0278, which is descriptive only because it still has only 3 specimen clusters. LOSO AUROC range is 0.833–1.0 (jackknife SE 0.100, descriptive interval 0.444–1.306, not a formal CI). Spearman correlation of D_low with absolute error is not significant under permutation (p=0.109, driven by ties/rank structure), removing the single Nital outlier `AsCast_Detail_Nital` leaves AUROC 0.857 (nominal unclustered two-sided p=0.0727), and removing the three Nital-etched ROIs drops AUROC to 0.667. The fraction gap |SE_cal − BSE_low|, raw view range and threshold spread carry no reliable signal; predicted-fraction AUROC below 0.5 means errors concentrate at low predicted fractions (driven by the same outlier), not that higher fractions are safer in general.
- **Fraction-level bins (`b_fraction_level_bins.csv`, predicted-fraction bins, fused_low_se):** <0.25: n=1, MAE 40.39 pp; 0.25–0.35: n=4, MAE 6.49; 0.35–0.45: n=5, MAE 12.99; ≥0.45: n=2, MAE 2.14. Bins are tiny (n=1–5); error does not increase monotonically with fraction level. Reference-fraction bins (evaluation only) show the same non-monotonic pattern. **No useful fraction-specific uncertainty indicator was found beyond D_low, and D_low itself is a coarse, fragile gate.**

**Specimen-level sensitivity (descriptive only; effective n = 3 specimens):** per-specimen metrics and exact leave-one-specimen-out / cluster-jackknife are in `h_specimen_metrics.csv` and `h_loso_jackknife.csv`. For frozen `METRIX_adaptive`:

| Metric | Macro (3 specimens) | Per-specimen values | LOSO range (2-specimen macro) | Jackknife SE | Descriptive 95% interval* |
|---|---:|---|---:|---:|---|
| Coverage | 0.9167 | 0.75 / 1.00 / 1.00 | 0.875–1.000 | 0.0833 | 0.558–1.275 (bound exceeds 1) |
| All-region MAE (pp) | 11.3152 | 8.32 / 13.11 / 12.51 (sorted) | 10.419–12.811 | 1.505 | 4.84–17.79 |
| Accepted MAE (pp) | 8.2005 | 3.17 / 8.32 / 13.11 | 5.747–10.716 | 2.870 | −4.15–20.55 |
| Accepted IoU | 0.5209 | 0.458 / 0.487 / 0.618 | 0.472–0.553 | 0.0492 | 0.309–0.733 |
| Wrong-stop / all | 0.5833 | 0.25 / 0.50 / 1.00 | 0.375–0.750 | 0.2205 | −0.365–1.532 |
| Wrong-stop / accepted | 0.6111 | 0.333 / 0.50 / 1.00 | 0.417–0.750 | 0.2003 | −0.251–1.473 |

\*Descriptive cluster-jackknife interval `macro ± t(0.975, df=2) × SE`, `SE = sqrt((k−1)/k × Σ(θ₋ᵢ − mean)²)`, k=3, t=4.3027; **not** a formal confidence interval or significance test; interval endpoints can leave the natural range because n=3 (coverage/LOSO values per-specimen listed in `h_loso_jackknife.csv`). Pair (always accept): accepted MAE per specimen 8.32 / 12.47 / 13.11, LOSO 10.399–12.791, jackknife SE 1.500.

## 6. (c) Per-ROI analysis: when detector change and dwell-time increase help or hurt

Data: `c_per_roi_view_effects.csv`, `c_view_effect_summary.csv`. Abs errors in pp (n=12 ROIs). Negative difference = second-named option lower absolute error.

| ROI | BSE-low | SE raw | SE cal | BSE-high | SE-high cal (explor.) | Stage-1 fused | Stage-2 fused | BSE high − low | SE cal − BSE low | Stage-2 − Stage-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AsCast_Detail_Nital | 51.1 | 3.7 | 29.7 | 51.4 | 27.2 | 40.4 | 40.5 | +0.3 | −21.3 | +0.2 |
| AsCast_Detail_Vilella | 3.3 | 22.2 | 3.8 | 5.3 | 5.9 | 0.3 | 0.8 | +2.1 | +0.6 | +0.5 |
| AsCast_Overview_Nital | 3.3 | 14.7 | 11.3 | 0.7 | 5.0 | 7.3 | 6.0 | −2.6 | +8.0 | −1.3 |
| AsCast_Overview_Vilella | 4.0 | 25.8 | 0.2 | 3.7 | 23.7 | 1.9 | 1.8 | −0.3 | −3.8 | −0.2 |
| Q980_0h_WC_Detail_Nital | 12.1 | 18.9 | 4.1 | 13.6 | 7.7 | 4.0 | 4.8 | +1.5 | −8.0 | +0.7 |
| Q980_0h_WC_Detail_Vilella | 17.0 | 13.2 | 9.8 | 13.9 | 11.9 | 7.8 | 6.4 | −3.1 | −7.1 | −1.5 |
| Q980_0h_WC_Overview_Nital | 27.0 | 30.2 | 7.2 | 27.0 | 10.4 | 17.1 | 17.1 | −0.0 | −19.8 | −0.0 |
| Q980_0h_WC_Overview_Vilella | 19.4 | 20.9 | 2.1 | 19.7 | 2.1 | 8.6 | 8.8 | +0.3 | −17.3 | +0.2 |
| Q980_9h_AC_Detail_Nital | 5.7 | 25.6 | 7.8 | 2.8 | 1.6 | 6.8 | 5.4 | −2.9 | +2.2 | −1.4 |
| Q980_9h_AC_Detail_Vilella | 20.6 | 38.9 | 21.1 | 22.1 | 39.9 | 20.9 | 21.6 | +1.5 | +0.5 | +0.7 |
| Q980_9h_AC_Overview_Nital | 13.1 | 34.3 | 16.6 | 1.9 | 16.1 | 14.8 | 7.3 | −11.1 | +3.5 | −7.5 |
| Q980_9h_AC_Overview_Vilella | 11.5 | 26.2 | 8.5 | 10.8 | 3.0 | 10.0 | 9.6 | −0.7 | −3.0 | −0.4 |

(Values rounded to 0.1 pp for display; full precision in CSV. Stage-1 fused = mean(raw BSE-low, calibrated SE); Stage-2 fused = mean(raw BSE-high, calibrated SE).)

- **High-dwell BSE:** helps 7/12 ROIs, hurts 5/12 (mean Δ −1.26 pp). Largest help `Q980_9h_AC_Overview_Nital` (−11.1 pp); helps modestly on `Q980_0h_WC_Detail_Vilella` (−3.1), `Q980_9h_AC_Detail_Nital` (−2.9), `AsCast_Overview_Nital` (−2.6); hurts on `AsCast_Detail_Vilella` (+2.1), `Q980_0h_WC_Detail_Nital` (+1.5), `Q980_9h_AC_Detail_Vilella` (+1.5), `Q980_0h_WC_Overview_Vilella` (+0.3), `AsCast_Detail_Nital` (+0.3). High dwell does not fix the gross `AsCast_Detail_Nital` failure (51.1 → 51.4 pp).
- **High-dwell SE (vs calibrated SE-low):** helps 6/12, hurts 6/12, mean +2.66 pp (on average worse); big harm on `AsCast_Overview_Vilella` (+23.5 pp) and `Q980_9h_AC_Detail_Vilella` (+18.8 pp). The exploratory `bse_high + calibrated se_high` fused policy is worse overall (MAE 13.41 pp, wrong-stop 0.833, cost 200% of always-high) — **negative result for using SE-high with the transferred offset**.
- **SE cross-check (calibrated SE vs BSE-low):** helps 7/12, hurts 5/12, mean −5.47 pp; largest help on AsCast_Detail_Nital (−21.3 pp) and Q980_0h_WC_Overview_Nital (−19.8 pp); hurts most on AsCast_Overview_Nital (+8.0 pp) and `Q980_9h_AC_Overview_Nital` (+3.5 pp).
- **Stage-2 upgrade vs stage-1 pair:** helps 7/12, hurts 5/12, mean −0.84 pp; largest help `Q980_9h_AC_Overview_Nital` (14.8 → 7.3 pp, still >5 pp); **no ROI changes its 5 pp tolerance status** (0/12 flips). The upgrade is a small, mixed refinement, not a rescue mechanism.

## 7. (d) Policy comparison

Data: `d_policy_comparison.csv`, `d_policy_per_specimen.csv`, `d_policy_per_roi.csv`, `d_policy_verification.json`, `d_immediate_abstain_tgrid.csv`. All policies use frozen fold models/predictions/calibration; T=0.70 fixed; no refit. The six frozen-equivalent policies reproduce frozen `rows.csv` exactly (max |prediction diff| 0.0; accepted/reason/requested/cost/error all match).

| Policy | n acc | Coverage | All-region MAE (pp) | Accepted MAE (pp) | All-region IoU | Accepted IoU | Wrong/all | Wrong/accepted | Total cost proxy | % of always-high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bse_low_only_accept_all (= frozen fixed low) | 12 | 1.00 | 15.67 | 15.67 | 0.480 | 0.480 | 0.75 | 0.75 | 5,033,164.8 | 3.8% |
| bse_high_only_accept_all (= frozen fixed high) | 12 | 1.00 | 14.41 | 14.41 | 0.566 | 0.566 | 0.67 | 0.67 | 130,862,284.8 | 100.0% |
| bse_only_gate_abstain_high | 12 | 1.00 | 14.41 | 14.41 | 0.566 | 0.566 | 0.67 | 0.67 | 130,862,284.8 | 100.0% |
| bse_only_gate_abstain_mean | 12 | 1.00 | 14.88 | 14.88 | 0.566 | 0.566 | 0.67 | 0.67 | 130,862,284.8 | 100.0% |
| se_calibrated_only_accept_all (= frozen) | 12 | 1.00 | 10.19 | 10.19 | 0.361 | 0.361 | 0.67 | 0.67 | 10,066,329.6 | 7.7% |
| pair_fused_accept_all (= frozen pair) | 12 | 1.00 | 11.30 | 11.30 | 0.480 | 0.480 | 0.67 | 0.67 | 10,066,329.6 | 7.7% |
| **pair_gate_immediate_abstain_no_upgrade** (post-hoc) | **11** | **0.92** | **11.30** | **8.20** | **0.480** | **0.521** | **0.58** | **0.61** | **10,066,329.6** | **7.7%** |
| high_pair_accept_all (= frozen high pair) | 12 | 1.00 | 10.46 | 10.46 | 0.566 | 0.566 | 0.67 | 0.67 | 135,895,449.6 | 103.8% |
| **adaptive_upgrade_T070** (frozen primary) | **11** | **0.92** | **11.32** | **8.20** | **0.480** | **0.521** | **0.58** | **0.61** | **20,552,089.6** | **15.7%** |
| exploratory_se_high_fused_accept_all | 12 | 1.00 | 13.41 | 13.41 | 0.566 | 0.566 | 0.83 | 0.83 | 261,724,569.6 | 200.0% |

Exact values: adaptive all-region MAE 11.3152, accepted MAE 8.2005, accepted IoU 0.5209, all-region IoU 0.4802; pair 11.3020 / 0.4801; immediate abstention 11.3020 / 8.2005 / 0.5209; se-calibrated 10.1937 / 0.3606; high pair 10.4639 / 0.5664; always-high 14.4059 / 0.5664; BSE-only high gate 14.4059; BSE-only mean gate 14.8768. **Macro vs micro (M9):** macro averaging (mean within each 4-ROI specimen, then equal-weight across 3 specimens) follows the official protocol; for frozen adaptive, pooled/micro across the 11 accepted ROIs is accepted MAE **8.6579 pp** (vs macro 8.2005), wrong-stop/accepted **7/11 = 0.6364** (vs macro 0.6111), accepted IoU **0.5121** (vs macro 0.5209). All-region MAE is 11.3152 both ways because each specimen has 4 ROIs. **Per-specimen pair-fusion caveat (M3):** the cheap pair is the most consistent positive result but improves 2 of 3 held-out specimens; on Q980_9h_AC pair all-region MAE 13.11 pp is worse than BSE-low 12.72 pp and BSE-high 9.40 pp (per-specimen table below).

Per-specimen (`d_policy_per_specimen.csv`):

| Policy | Specimen | Cov | All-region MAE (pp) | Accepted MAE (pp) | Accepted IoU | Wrong/all | Wrong/accepted | Total cost proxy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| adaptive_upgrade_T070 | AsCast | 0.75 | 12.51 | 3.17 | 0.618 | 0.250 | 0.333 | 13,841,203.2 |
| adaptive_upgrade_T070 | Q980_0h_WC | 1.00 | 8.32 | 8.32 | 0.487 | 0.500 | 0.500 | 3,355,443.2 |
| adaptive_upgrade_T070 | Q980_9h_AC | 1.00 | 13.11 | 13.11 | 0.458 | 1.000 | 1.000 | 3,355,443.2 |
| pair_gate_immediate_abstain_no_upgrade | AsCast | 0.75 | 12.47 | 3.17 | 0.618 | 0.250 | 0.333 | 3,355,443.2 |
| pair_gate_immediate_abstain_no_upgrade | Q980_0h_WC | 1.00 | 8.32 | 8.32 | 0.487 | 0.500 | 0.500 | 3,355,443.2 |
| pair_gate_immediate_abstain_no_upgrade | Q980_9h_AC | 1.00 | 13.11 | 13.11 | 0.458 | 1.000 | 1.000 | 3,355,443.2 |
| pair_fused_accept_all | AsCast | 1.00 | 12.47 | 12.47 | 0.495 | 0.500 | 0.500 | 3,355,443.2 |
| pair_fused_accept_all | Q980_0h_WC | 1.00 | 8.32 | 8.32 | 0.487 | 0.500 | 0.500 | 3,355,443.2 |
| pair_fused_accept_all | Q980_9h_AC | 1.00 | 13.11 | 13.11 | 0.458 | 1.000 | 1.000 | 3,355,443.2 |
| bse_only_gate_abstain_high | AsCast | 1.00 | 15.28 | 15.28 | 0.556 | 0.500 | 0.500 | 43,620,761.6 |
| bse_only_gate_abstain_high | Q980_0h_WC | 1.00 | 18.54 | 18.54 | 0.558 | 1.000 | 1.000 | 43,620,761.6 |
| bse_only_gate_abstain_high | Q980_9h_AC | 1.00 | 9.40 | 9.40 | 0.585 | 0.500 | 0.500 | 43,620,761.6 |
| high_pair_accept_all | AsCast | 1.00 | 12.27 | 12.27 | 0.556 | 0.500 | 0.500 | 45,298,483.2 |
| high_pair_accept_all | Q980_0h_WC | 1.00 | 8.16 | 8.16 | 0.558 | 0.500 | 0.500 | 45,298,483.2 |
| high_pair_accept_all | Q980_9h_AC | 1.00 | 10.97 | 10.97 | 0.585 | 1.000 | 1.000 | 45,298,483.2 |

(Adaptive AsCast total cost = 13,841,203.2 proxy units: base pair 3,355,443.2 + one high view 10,485,760. Full precision per-specimen rows for all 10 policies are in the CSV; row values above rounded to 2 dp.)

**Reading:** `pair_gate_immediate_abstain_no_upgrade` is defined post-hoc from the same frozen T=0.70 and frozen predictions; it is not frozen v1 and has not been validated prospectively. With that caveat, under replay at **T=0.70 only** it reduces the cumulative cost proxy from 20,552,089.6 to 10,066,329.6 — a **51.02% reduction** ((20,552,089.6 − 10,066,329.6)/20,552,089.6 = 0.51018; 15.7% → 7.7% of always-high) — while accepted MAE 8.2005 pp, coverage 11/12 (0.9167), accepted IoU 0.5209, wrong-stop/all 0.5833, wrong-stop/accepted 0.6111 and per-specimen accepted metrics are unchanged; all-region MAE is 11.3020 vs 11.3152 pp. The 51.02% saving is the cost identity of one `bse_high` view on the single escalated ROI (10,485,760 / 20,552,089.6 = 0.5102). The expensive step (buying `bse_high` after D_low > 0.70) did not improve any accept/abstain decision **at T=0.70** on this data: it only replaced the abstained ROI's reported pair estimate (error 40.39 pp) with the stage-2 fused estimate (error 40.55 pp), added 10,485,760 cost units, and flipped 0/12 tolerance statuses. **This is not evidence that high-dwell imaging is never useful:** escalation changes decisions at other thresholds (T-grid below), and the finding is retrospective on one escalated ROI. **Limitations:** wrong-stop remains high (7 accepted errors > 5 pp among 11 accepted; wrong-stop/all 0.5833 and wrong-stop/accepted 0.6111 macro, 0.6364 pooled; macro definitions per specimen); coverage is 11/12, not all; the cost proxy is `dwell_s × 1e6 × pixel_count`, not real acquisition time or electron dose; retrospective/post-hoc on an already-exposed outer test with effective n ≈ 3 specimens; it is a cost-proxy saving under replay, **not a free or unconditional improvement**. BSE-only stopping has no labelled decision signal here (all 12 gates pass). The exploratory SE-high fused policy is worse than both BSE-high-only and high pair and costs double always-high — no case for the unused SE-high view with the transferred offset.

**Supplementary T-grid 0.50–0.95: frozen adaptive upgrade vs post-hoc immediate abstention (`d_immediate_abstain_tgrid.csv`, `supp_summary.json`):** both policies use frozen outer artifacts; no refit/re-selection. Immediate abstention accepts stage-1 pair if D_low ≤ T else abstains (cost = low+SE pair always 10,066,329.6); adaptive rows are frozen per-T rows (including escalation decisions and stage-2 estimates).

| T | Adaptive cov | Adaptive all-region MAE | Adaptive accepted MAE | Adaptive wrong/all | Adaptive wrong/acc | Adaptive escalated | Adaptive cost | Immediate cov | Immediate accepted MAE | Immediate wrong/all | Immediate wrong/acc | Immediate cost | Decisions changed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.2500 | 10.464 | 2.067 | 0.000 | 0.000 | 12 | 135,895,449.6 | 0.0000 | n/a | 0.000 | n/a | 10,066,329.6 | 3 |
| 0.55 | 0.3333 | 10.429 | 8.310 | 0.083 | 0.333 | 8 | 93,952,409.6 | 0.3333 | 8.310 | 0.083 | 0.333 | 10,066,329.6 | 0 |
| 0.60 | 0.5000 | 10.429 | 9.822 | 0.250 | 0.611 | 8 | 93,952,409.6 | 0.3333 | 8.310 | 0.083 | 0.333 | 10,066,329.6 | 2 |
| 0.65 | 0.7500 | 10.449 | 8.812 | 0.417 | 0.611 | 5 | 62,495,129.6 | 0.5833 | 8.011 | 0.333 | 0.500 | 10,066,329.6 | 2 |
| 0.70 | 0.9167 | 11.315 | 8.200 | 0.583 | 0.611 | 1 | 20,552,089.6 | 0.9167 | 8.200 | 0.583 | 0.611 | 10,066,329.6 | 0 |
| 0.75 | 0.9167 | 11.315 | 8.200 | 0.583 | 0.611 | 1 | 20,552,089.6 | 0.9167 | 8.200 | 0.583 | 0.611 | 10,066,329.6 | 0 |
| 0.80 | 0.9167 | 11.315 | 8.200 | 0.583 | 0.611 | 1 | 20,552,089.6 | 0.9167 | 8.200 | 0.583 | 0.611 | 10,066,329.6 | 0 |
| 0.85 | 0.9167 | 11.315 | 8.200 | 0.583 | 0.611 | 1 | 20,552,089.6 | 0.9167 | 8.200 | 0.583 | 0.611 | 10,066,329.6 | 0 |
| 0.90 | 0.9167 | 11.315 | 8.200 | 0.583 | 0.611 | 1 | 20,552,089.6 | 0.9167 | 8.200 | 0.583 | 0.611 | 10,066,329.6 | 0 |
| 0.95 | 1.0000 | 11.302 | 11.302 | 0.667 | 0.667 | 0 | 10,066,329.6 | 1.0000 | 11.302 | 0.667 | 0.667 | 10,066,329.6 | 0 |

- At **T=0.70–0.90** the decisions are identical because no ROI has D_low between 0.684 and 0.925 — this is **data sparsity**, not evidence of robustness to threshold choice. At T=0.50–0.65 escalation changes accept/abstain outcomes (3/2/2 changed decisions); at T=0.95 no ROI escalates. Full per-threshold all-region MAE, accepted IoU and changed-ROI lists are in `d_immediate_abstain_tgrid.csv`; macro caveats and cost-proxy limitations apply throughout.

## 8. (e) Matched-cost and matched-coverage random controls (exact enumeration)

Data: `e_matched_cost_single_escalation.csv` (12), `e_matched_cost_coverage_144.csv` (144), `e_matched_coverage_pair_12.csv` (12), `e_control_summary.json`. All high-dwell views cost 10,485,760 and the sum of all 12 low+SE pairs is 10,066,329.6, so any single escalation anywhere gives exactly 20,552,089.6 — exact matching is closed-form, no seeds. **The 144 controls are a 12 × 12 enumeration grid of escalation choice × abstention choice, not independent draws; "percentiles" below are descriptive positions in that grid, not p-values or significance tests.**

**Summary distributions (mean ± sd, range):**

| Control set | n | Coverage | Cost each | Accepted MAE (pp) | All-region MAE (pp) | Accepted IoU | Wrong/all | Wrong/accepted |
|---|---:|---:|---:|---|---|---|---|---|
| Single escalation, cost-matched | 12 | 1.00 | 20,552,089.6 | 11.232 ± 0.187 (10.678–11.364) | same | 0.487 ± 0.008 (0.478–0.503) | 0.667 (fixed) | 0.667 (fixed) |
| Escalation × abstention, matched cost + coverage | 144 | 0.9167 | 20,552,089.6 | 11.232 ± 1.176 (7.576–12.719) | 11.232 ± 0.180 (10.678–11.364) | 0.487 ± 0.019 (0.460–0.544) | 0.611 ± 0.039 (0.583–0.667) | 0.667 ± 0.046 (0.611–0.722) |
| Pair abstention, coverage-matched only | 12 | 0.9167 | 10,066,329.6 | 11.302 ± 1.207 (8.2005–12.657) | 11.302 (fixed) | 0.480 ± 0.017 (0.461–0.521) | 0.611 ± 0.041 (0.583–0.667) | 0.667 ± 0.047 (0.611–0.722) |
| Frozen 20-seed equal-cost random (reference; only 4 distinct single-ROI subsets in AsCast fold) | 20 | 1.00 | 20,552,089.6 | 11.27 ± 0.06 (11.19–11.34) — seed SD overstates information; exact 12-ROI enumeration 11.232 ± 0.187 (10.678–11.364) | same (pooled across all 12) | 0.487 ± 0.004 | 0.667 | 0.667 |
| **METRIX_adaptive (frozen primary)** | — | **0.9167** | **20,552,089.6** | **8.2005** | **11.3152** | **0.5209** | **0.5833** | **0.6111** |

**Adaptive vs exact controls (counts of controls better / equal / worse; descriptive position in the enumeration grid — NOT p-values or significance tests; lower is better for MAE and wrong-stop, higher for IoU):**

| Metric | Single-escalation 12 (cov 1.00) | Matched cost+coverage 144 grid (cov 11/12; 12 × 12, not independent) | Pair abstention 12 (cov 11/12, cost 10.07M) |
|---|---|---|---|
| Accepted MAE 8.2005 pp | 0 / 0 / 12 better/equal/worse → position 0.000: coverage differs (1.00 vs 0.9167), not like-for-like | 7 / 1 / 136 → position 0.052: mainly reflects gate abstained on the single worst ROI (1/12 possible abstentions); **not a significance test** | 0 / 1 / 11 → same abstention as adaptive at half the cost (adaptive costs 2×) |
| All-region MAE 11.3152 pp | 8 / 1 / 3 → position 0.708 (adaptive worse than 8/12) | 96 / 12 / 36 → position 0.708 (96/144 controls lower all-region MAE) | 12 / 0 / 0 → position 1.000 (every pair abstention has all-region MAE 11.302, better than adaptive) |
| Accepted IoU 0.5209 | 0 / 0 / 12 → position 0.000 (coverage differs) | 10 / 1 / 133 → position 0.073 | 0 / 1 / 11 → position 0.042 |
| Wrong-stop / all 0.5833 | 0 / 0 / 12 → position 0.000 (coverage differs) | 0 / 96 / 48 → position 0.333 (96/144 tie because any abstention of one of the 8 wrong ROIs does the same) | 0 / 8 / 4 → position 0.333 |
| Wrong-stop / accepted 0.6111 | 0 / 0 / 12 → position 0.000 (coverage differs) | 0 / 48 / 96 → position 0.167 (48/144 tie) | 0 / 4 / 8 → position 0.167 |

**Single-escalation controls (all 12, cost 20,552,089.6, coverage 1.00):**

| Escalated ROI | Accepted = all-region MAE (pp) | Wrong-stop | Accepted IoU |
|---|---:|---:|---:|
| AsCast_Detail_Nital | 11.315 | 0.667 | 0.480 |
| AsCast_Detail_Vilella | 11.341 | 0.667 | 0.484 |
| AsCast_Overview_Nital | 11.194 | 0.667 | 0.491 |
| AsCast_Overview_Vilella | 11.289 | 0.667 | 0.485 |
| Q980_0h_WC_Detail_Nital | 11.364 | 0.667 | 0.490 |
| Q980_0h_WC_Detail_Vilella | 11.174 | 0.667 | 0.485 |
| Q980_0h_WC_Overview_Nital | 11.300 | 0.667 | 0.486 |
| Q980_0h_WC_Overview_Vilella | 11.315 | 0.667 | 0.483 |
| Q980_9h_AC_Detail_Nital | 11.182 | 0.667 | 0.503 |
| Q980_9h_AC_Detail_Vilella | 11.364 | 0.667 | 0.479 |
| Q980_9h_AC_Overview_Nital | 10.678 | 0.667 | 0.502 |
| Q980_9h_AC_Overview_Vilella | 11.271 | 0.667 | 0.478 |

**Honest reading.** Adaptive's low accepted MAE (8.2005 pp) comes mostly from abstaining the single 40.5 pp outlier. Among the 144 cost- and coverage-matched grid points (12 escalation choices × 12 abstention choices, **not independent draws**), 7 have lower accepted MAE, 1 ties and 136 are worse; this mainly reflects that the gate abstained on the single worst ROI (1 of 12 possible abstention choices; 1/12 ≈ 8.3% chance under random abstention). **It is not a significance test and is not evidence that the gate adds value over random.** With pair cost and matched coverage, the identical abstention choice matches adaptive's accepted metrics at half the cost; adaptive equals 1 of 12 and is worse than 11, and adaptive costs twice as much. On all-region MAE — which keeps the abstained estimate — adaptive is unremarkable: 96/144 grid points are lower, 12 equal, 36 higher; all 12 pair-cost abstention controls have lower all-region MAE (11.302 vs 11.315) because the stage-2 upgrade slightly worsened the abstained estimate and added cost. Wrong-stop/all (0.5833) and wrong-stop/accepted (0.6111) are at their lowest values in the 144 grid, but 96/144 (wrong/all) and 48/144 (wrong/accepted) tie because any abstention of one of the 8 wrong ROIs does the same. **Frozen seeded comparator caveat (M8):** `run_outer.py` draws escalated subsets from `fold_records` order with `rng.choice`; only the AsCast fold has escalation count 1, so seeds 0–19 sample among only 4 possible single-ROI subsets in that fold and the seed SD (±0.06) overstates information. Exact enumeration of all 12 single-ROI escalations (12 cross-fold choices) gives mean 11.232 ± 0.187 pp (range 10.678–11.364), coverage 1.00; the exhaustive enumeration above removes seed and ordering dependence (paired ordering fragility).

## 9. (f) Strict sequential replay audit and per-step trace

Data: `f_replay_trace.csv` (37 rows), `f_replay_audit_summary.json`; code `supp_audit.py`; tests in `tests/test_supp.py`. Implementation: every decision is driven step-by-step through the starter `Replay` API using a normalized image loader wrapped around a **label-poisoned dataset** whose `label()` raises on any access. `decide_final`/`FinalV1Model.evidence` signatures contain no label/truth parameter; labels are only used in training-time fitting with a guard that permits only training ROIs. **Code note:** the frozen `FinalV1Model.evidence` extracts evidence for all views including `bse_high` for every ROI before `decide_final` branches (outcomes unaffected because `decide_final` uses D_high only in the escalation branch; this replay + the workbench stage-1 adapter are the sequential-access proof).

Trace schema (Revised Plan §7): `fold_id, specimen_id, roi_id, step, acquired_view, observation_cost, cumulative_cost, fraction_hat, reliability_score, available_evidence, candidate_action, decision, reason_code, model_version` plus `d_low, d_high, mask_pair_iou_at_stop, threshold, se_offset, accepted_final, reported_fraction_final`. `model_version = METRIX-v1-frozen + supp-replay-audit-1.0`.

| Check | Result |
|---|---|
| Trace rows / ROIs | 37 rows / 12 ROIs (3 steps each; 4 for the one escalated ROI) |
| Allowed sequences | Only `bse_low → se_low` (11 ROIs) and `bse_low → se_low → bse_high` (`AsCast_Detail_Nital`); `se_high` never requested |
| `available_evidence` vs acquired views | Equal at every step; no future view listed |
| Candidate action vs next acquired view | Consistent at every ACQUIRE step; terminal rows have STOP + ACCEPT/ABSTAIN |
| Cost consistency | `observation_cost` sums to `cumulative_cost`; terminal cumulative equals frozen `cost_proxy` |
| Label access under poison loader | **0 attempts**; held-out guard test trips on attempted held-out label access |
| Deterministic rerun | Identical traces across two full runs (NaN-aware comparison) |
| Mismatches vs frozen `METRIX_adaptive` rows | **0** (accepted, prediction ≤1e-12, requested, cost ≤1e-6, reason, D_low/D_high, masks) |
| Terminal decisions | 11 ACCEPT (`RISK_BELOW_THRESHOLD`) + 1 ABSTAIN (`NO_USEFUL_VIEW`, `AsCast_Detail_Nital`, D_low 0.925 → D_high 0.924) |

Example trace excerpt (`AsCast_Detail_Nital`): step 0 ACQUIRE `bse_low` (INITIAL_VIEW_REQUIRED, cost 0); step 1 after `bse_low` (cost 314,572.8, fraction 0.1100) ACQUIRE `se_low` (PAIRED_CROSS_DETECTOR_CHECK); step 2 after `se_low` (cum 629,145.6, fused 0.2166, D_low 0.925) ACQUIRE `bse_high` (VIEW_DISAGREEMENT); step 3 after `bse_high` (cum 11,114,905.6, fused 0.2150, D_high 0.924) ABSTAIN (NO_USEFUL_VIEW). Full trace in `f_replay_trace.csv` and notebook 03.

## 10. (g) Leakage, model-selection provenance and inner/outer evaluation audit

Data: `g_provenance_audit.json`, `g_checks.csv` (17 checks, all pass), `g_provenance_table.csv`. Key results:

| Item | What was chosen where | Verified from artifacts |
|---|---|---|
| Normalization | per-image 1st/99th percentile clip (fixed starter preprocessing) | **verified** (code; re-derivation matches frozen rows 72/72 exactly) |
| Base predictor + polarity | Otsu per view; polarity by training-ROI mean IoU | **verified**: guarded fit accesses only training ROIs (80 label calls per fold); recomputed parameters equal frozen `summary.json`; all 4 views dark polarity in all 3 outer folds |
| Estimator family | Otsu retained; fitted-threshold and ridge risk-head candidates rejected | **verified (artifacts)**: `results/v1_inner` 10 configs, 1200 policy rows, 720 view rows; inner recomputed view MAE `otsu__none__sem`: bse_low 15.6679, se_low 22.8747, bse_high 14.4059; `otsu__offset__sem` se_low 11.6776 — matches freeze doc |
| SE additive offset | mean(ref − raw SE) over 8 cross-fitted training ROIs per outer fold; with image-only Otsu and no fitted threshold/polarity variation, the cross-fit offset reduces to the training-ROI residual mean | **verified**: offsets −26.0145 / −22.9985 / −17.7568 pp recomputed exactly; training label calls only in training ROIs |
| BSE uncalibrated; arithmetic-mean fusion | fixed design | **verified** (code; all 72 decision rows reproduced) |
| Reliability signal | D = 1 − IoU(BSE, SE) at low/high stage | **verified** (label-free implementation; inner gate AUROC re-derived 0.6875 from `mask_gate_instances.json`) |
| Threshold T = 0.70 | design frozen on training-only inner validation after an earlier evaluator-only diagnostic had exposed outer predictions/labels; frozen outer evaluation then run once (`docs/v1-freeze.md` date-only 16 Dec 2026) | **verified (inner artifacts) + documented (timing, date-only/self-attested; no git timestamps for diagnostic/freeze/outer run)**: inner gate at T=0.70 re-derived: coverage 0.9167 (22/24), accepted MAE 8.9969 pp, all-region MAE 11.6260 pp, wrong-stop 0.5833/0.6364, cost 41,104,179.2 (escalated 2 of 24) — matches freeze record; inner curve T grid shows T=0.70–0.90 identical (cov 0.9167, acc MAE 9.00, cost 41.1M) vs T=0.65 (cov 0.75, 8.45, 125.0M) and T=0.95 (cov 1.0, 11.61, 20.1M). `FinalConfig` default 0.70; `run_outer.py` never tunes T; frozen sensitivity grid reports all 10 thresholds; T=0.70 rows equal primary rows. All outer numbers are retrospective; the historical ordering/influence of exposure cannot be cryptographically proven. |
| Outer evaluation protocol | 3 specimen-held-out folds; decisions before evaluator reads labels | **verified (structural)**: 37 frozen policies recomputed from frozen rows exact (coverage, accepted MAE, IoU, wrong-stop both denominators, cost, n_accepted, n_rois); `policies_summary.csv` exact; row counts 84/240/120/110; random seed summary recomputed exact; `evaluate_final_decision` takes truth mask only in the evaluator after decisions. **Code note:** frozen `FinalV1Model.evidence` pre-reads `bse_high` for every ROI (outcomes unaffected; sequential-access proof is the poisoned-label replay plus the workbench stage-1 adapter). |
| Outer-test exposure | Earlier evaluator-only diagnostic printed outer predictions/labels for 12 ROIs | **documented only** (historical); disclosed in every report |
| Extended Dataset | NO-GO previously; now HOLD / CONDITIONAL GO; not used | **verified**: `data/processed/index.json` has 12 regions; no extended data in any result; no downloads/processing performed |
| Inner/outer separation | Inner validation restricted to training specimens per outer fold; guarded label loader | **verified**: inner protocol scope/guard strings + `run_v1_inner.py` guard code; inner artifacts only 24 fold-context rows / 12 ROIs, no outer outcomes |

**Remaining documented-only items:** exact wall-clock timing of the T=0.70 decision (freeze doc date vs outer run; no independent timestamp), the historical outer-exposure event itself, and the inner fused-pair figures quoted in `docs/METRIX-v1-freeze.md` §inner findings that are not all stored in `results/v1_inner` (mask-gate metrics are, and were re-derived exactly).

## 11. (h) Annotation-boundary sensitivity (±1–2 px reference erosion/dilation)

Data: `h_annotation_boundary_summary.csv` (7 policies × 5 perturbations), `h_annotation_boundary_per_roi.csv` (420 rows), `h_annotation_boundary_reference.csv`, `h_annotation_boundary_crossings.csv`. Method: reference mask eroded (negative k, carbide shrinks) or dilated (positive k, carbide grows) by 1 or 2 px with an 8-connected 3×3 element (border = matrix). Frozen predictions, decisions, IoU masks and SE offset are unchanged (decisions are label-free, so coverage is invariant). **Assumption-based sensitivity, not corrected truth.**

| Perturbation | Mean reference fraction | Adaptive all-region MAE (pp) | Adaptive accepted MAE (pp) | Adaptive accepted IoU | Adaptive wrong/all | Adaptive wrong/accepted | Adaptive tolerance crossings | Pair accepted MAE (pp) | Pair crossings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| erode 2 px | 0.3130 | 12.60 | 9.66 | 0.4957 | 0.667 | 0.694 | 3 | 12.59 | 3 |
| erode 1 px | 0.3236 | 11.94 | 8.90 | 0.5088 | 0.583 | 0.611 | 0 | 11.93 | 0 |
| original | 0.3344 | 11.32 | 8.20 | 0.5209 | 0.583 | 0.611 | 0 | 11.30 | 0 |
| dilate 1 px | 0.3441 | 10.80 | 7.65 | 0.5303 | 0.583 | 0.611 | 0 | 10.79 | 0 |
| dilate 2 px | 0.3539 | 10.61 | 7.51 | 0.5382 | 0.583 | 0.611 | 0 | 10.59 | 0 |

- Reference fraction changes by −2.14 pp (erode 2 px) to +1.95 pp (dilate 2 px) relative to original 0.3344.
- Adaptive accepted MAE remains lower than pair accepted MAE at every perturbation (7.51–9.66 vs 10.59–12.59 pp), and its ordering vs fixed controls is unchanged. Adaptive tolerance crossings at erode 2 px: `AsCast_Overview_Nital` 7.31→3.99 pp (wrong→not), `AsCast_Overview_Vilella` 1.92→6.10 pp (not→wrong), `Q980_0h_WC_Detail_Nital` 4.01→5.24 pp (not→wrong) → wrong-stop/accepted rises 0.611→0.694 (8 wrong of 11 accepted).
- Other policies are more sensitive in places: `METRIX_fixed_high` wrong-stop/accepted 0.667 → 0.583 (dilate 1–2 px) or 0.75 (erode 1–2 px); `METRIX_se_calibrated` 0.667 → 0.833 at dilate 2 px (4 crossings: `AsCast_Detail_Vilella` 3.85→5.10 pp; `Q980_0h_WC_Detail_Nital` 4.10→5.12; `Q980_0h_WC_Overview_Vilella` 2.15→5.40; `Q980_0h_WC_Overview_Nital` 7.16→4.13). Full crossing list in `h_annotation_boundary_crossings.csv`.
- **Caveat:** the frozen SE offset was fitted on original reference labels and is not refitted; reference masks are approximate; results depend on the assumed erosion/dilation model (8-connected 3×3). Treat as sensitivity, not truth.

## 12. Negative results, limitations and reproducibility

- **Negative / null results reported:** no fraction-specific uncertainty indicator beyond a fragile D_low; fraction gap, raw view range, threshold spread uninformative; errors do not increase with fraction level; high-dwell BSE helps only slightly more often than it hurts and never fixes the gross failure; high-dwell SE is on average worse; stage-2 upgrade flips zero tolerance statuses; BSE-only gate blind (accepts all 12); exploratory SE-high fused policy worse and 200% cost; adaptive all-region MAE ≈ always-accept pair; matched controls show adaptive's accepted-MAE advantage largely reflects abstaining the single 40.5 pp outlier and is not exceptional on all-region MAE; mask-disagreement gate misses systematic specimen bias (Q980_9h_AC all 4 wrong).
- **Limitations:** n = 12 ROIs in 3 specimens (effective n ≈ 3 specimens); outer test previously exposed; all outer/supplementary numbers retrospective/post-hoc; approximate annotations; single dataset/instrument (Helios NanoLab 10 kV SE/BSE low/high); replay cost proxy (`dwell_s × 1e6 × pixel_count`) not real acquisition time or electron dose; `se_high` exploratory uses transferred offset; annotation-boundary sensitivity is assumption-based; jackknife intervals descriptive only; nominal exact permutation p-values assume exchangeability of ROI labels, which is invalid under specimen clustering — they are downgraded to exploratory/unclustered, cannot claim specimen-generalizable significance, and the cluster-aware review (per-specimen AUROC, within-specimen stratified permutation, LOSO, jackknife) is descriptive with effective n = 3 specimens and confounded with ROI type/etchant/magnification; the no-Nital/LOSO sensitivity shows frailty; the 51.02% immediate-abstention saving holds at T=0.70 only on one escalated ROI and is a cost identity, not evidence high-dwell is never useful (escalation changes decisions at T=0.50–0.65); matched-control positions are descriptive grid positions (12×12 grid, not independent draws, not significance tests); macro metrics are primary with pooled/micro values footnoted (adaptive accepted MAE 8.6579 vs 8.2005, wrong-stop/accepted 7/11=0.6364 vs 0.6111); the equal-cost random seed SD arises from only 4 possible subsets in AsCast and exact 12-ROI enumeration is reported instead; frozen `FinalV1Model.evidence` pre-reads `bse_high` (outcomes unaffected; sequential access proven by poisoned-label replay/workbench).
- **Reproduce:**
  ```powershell
  $env:PYTHONPATH='src;.tools'; $env:PYTHONIOENCODING='utf-8'
  C:\Python314\python.exe -X utf8 scripts\supp_run_all.py       # results/supplementary/**
  C:\Python314\python.exe -X utf8 scripts\supp_plot_fixes.py    # results/supplementary/figures/*.png
  C:\Python314\python.exe -X utf8 scripts\run_notebook_03.py    # notebooks/03_METRIX_supplementary.ipynb (real outputs)
  C:\Python314\python.exe -X utf8 scripts\supp_build_figure_package.py  # deliverables package + ZIP
  C:\Python314\python.exe -X utf8 -m pytest tests -q
  ```
- **Companion docs:** `docs/VERIFICATION-REPORT.md` (exact test/run/preview evidence), `docs/EXPECTED-OUTPUT-CHECKLIST.md`, `docs/AMENDMENTS.md`, `docs/AWARD-ALIGNMENT.md`, `docs/METRIX-v1-results.md` (frozen v1), `deliverables/METRIX-Figure-Source-Package.zip`.
