# METRIX figure captions (Challenge 3.19 "Know when to stop")

**Exports.** Each figure is a PNG at 300 dpi plus a PDF. Style: shared `G:\michack-figures\shared\figure_style.py`, Times New Roman Bold throughout.
**Generator.** All figures come from `claude_u1/make_figures.py` (`C:\Python314\python.exe claude_u1\make_figures.py [figure numbers]`).

**How the masks were produced.**
- Masks are recomputed with the frozen METRIX v1 fold models. Each specimen-held-out fold uses `fit_final_v1` on the other two specimens, loaded through `workbench/engine_adapter.py` (cache `workbench/.cache/fold_models_v1.pkl`), then `model.base.predict_mask(NormalizedStore(roi, view), view)`.
- The masks are cached in `figures/.mask_cache.npz`.

**Verification** (`figures/verification.json`).
- The recomputed values are checked against `results/v1_outer/rows.csv`: BSE-low, SE-low (raw) and BSE-high mask fractions, reference fractions, and BSE-low IoU (METRIX_fixed_low).
- The maximum absolute difference is **0.0 for every field**. The engine's own frozen-row check matched 12/12 ROIs.

**Data.**
- Images: `G:\michack3-work\data\processed\images\<ROI>__<view>.npy`, display-normalised to the 1st–99th percentile.
- Reference annotation: `labels\<ROI>.npy`.
- Dwell times and crop sizes: `index.json`.

**Conventions.**
- Cost proxy = dwell [µs] × pixel count, summed over the requested views. It is a proxy, not acquisition time or electron dose.
- Tolerance is 5 pp. A *wrong stop* is an ACCEPT with |error| > 5 pp.
- "Error" means disagreement with the reference annotation. No figure can establish whether the annotation or the segmentation is physically correct.

**Units.** Area fractions are shown as percentages (%) of ROI pixels; errors and differences between fractions are in percentage points (pp). These are display conversions (×100) of the frozen fractions; no value was changed.

**Abbreviations.**
- BSE = back-scattered electron image; SE = secondary-electron image; -low = low dwell (0.3 or 0.5 µs), -high = high dwell (10 µs).
- Mask (BSE-low) = area fraction of the single-view Otsu mask. Fused BSE+SE = the v1 measurement, mean of the raw BSE fraction and the calibrated SE fraction (no pixel mask exists for it).
- $D_{\mathrm{low}}$ / $D_{\mathrm{high}}$ = mask disagreement, 1 − IoU between the BSE and SE-low masks (low- or high-dwell BSE). T = 0.70 is the frozen v1 acceptance threshold.
- IoU = intersection over union; TP/TN = true positive/negative; FP = false positive (mask only); FN = false negative (reference only).
- U1 = METRIX-U1, the non-probabilistic uncertainty-envelope variant; τ = its certification tolerance (pp); u_meas = image-only measurement uncertainty.
- MAE = mean absolute error (pp); pp = percentage points.

**Scale bars.** `G:\michack3-work\data\processed\index.json` region metadata contains only crop geometry, original image size, file ids and dwell times — **no verified pixel size; no scale bar** is drawn. Image sizes are given in pixels.

**Layout.** Specimen/ROI identifiers are written horizontally in a left text column under each panel label (specimen, then Detail/Overview, then etchant).

**ROI codes** used in Figs 4–6:
- Specimen: Cast = AsCast, 0h = Q980_0h_WC, 9h = Q980_9h_AC.
- D/O = Detail/Overview.
- N/V = Nital/Vilella (etchants). Hence DN/DV/ON/OV = Detail-Nital, Detail-Vilella, Overview-Nital, Overview-Vilella.

For example, 9h-DV = Q980_9h_AC_Detail_Vilella.

## Fig. 1 — `fig1_modalities.(png|pdf)`
Acquisition modalities for one ROI per specimen:
- (A) AsCast_Detail_Nital;
- (B) Q980_0h_WC_Overview_Nital;
- (C) Q980_9h_AC_Detail_Vilella.

Columns: SE-low, SE-high*, BSE-low, BSE-high and the binary reference annotation (white = carbide).
- The label under each image gives the dwell (µs) and the per-view cost proxy. Low dwell (0.3 or 0.5 µs) costs 0.31 or 0.52 × 10⁶; 10 µs costs 10.49 × 10⁶.
- The label under each reference panel gives the reference area fraction (%).
- *SE-high is not used by frozen METRIX v1 (never requested).

Cannot establish: physical scale (no pixel size is used), or which modality is "correct".

## Fig. 2 — `fig2_segmentation.(png|pdf)`
Segmentation against the reference annotation for one ROI per held-out specimen:
- (A) AsCast_Detail_Vilella;
- (B) Q980_0h_WC_Overview_Nital;
- (C) Q980_9h_AC_Overview_Vilella.

Columns:
- BSE-low input;
- BSE-low Otsu mask (yellow overlay);
- reference;
- FP/FN map (light grey TP; vermillion FP = mask only; blue FN = reference only; black TN).

The labels give the mask fraction (%), the reference fraction (%), |mask − reference| in pp, and IoU.
The displayed mask is a **single view**. The v1 measurement is the **fused** estimate, (BSE + calibrated SE)/2. The right-hand structured block gives "Mask (BSE-low)", "Fused BSE+SE", "Reference" and "Decision" separately:

| ROI | Mask BSE-low (|error|) | Fused BSE+SE (|error|) | Reference | v1 decision |
|---|---|---|---|---|
| AsCast_Detail_Vilella | 49.1 % (3.3 pp) | 45.5 % (0.3 pp) | 45.8 % | ACCEPT |
| Q980_0h_WC_Overview_Nital | 48.8 % (27.0 pp) | 38.9 % (17.1 pp) | 21.8 % | ACCEPT |
| Q980_9h_AC_Overview_Vilella | 33.1 % (11.5 pp) | 31.6 % (10.0 pp) | 21.6 % | ACCEPT |

Sources: recomputed masks; `rows.csv` (METRIX_adaptive).
Cannot establish: an IoU for the fused estimate, which has no pixel mask.

## Fig. 3 — `fig3_success.(png|pdf)`
All ROIs where frozen v1 METRIX_adaptive ACCEPTS with |error| ≤ 5 pp: **4 of 12**.

| Panel | ROI | Fused BSE+SE estimate | Reference | |Error| |
|---|---|---|---|---|
| (A) | AsCast_Detail_Vilella | 45.5 % | 45.8 % | 0.3 pp |
| (B) | AsCast_Overview_Vilella | 34.5 % | 32.5 % | 1.9 pp |
| (C) | Q980_0h_WC_Detail_Nital | 45.7 % | 41.7 % | 4.0 pp |
| (D) | Q980_0h_WC_Detail_Vilella | 43.6 % | 40.0 % | 3.6 pp |

Each row shows the BSE-low image, the BSE-low FP/FN map (with IoU), and a structured block: acquisition sequence (BSE-low → SE-low), cumulative cost proxy, Mask (BSE-low) %, Fused BSE+SE %, Reference %, |Error| (pp, of the fused estimate) and the decision ($D_{\mathrm{low}}$ ≤ T = 0.70 → ACCEPT).
All four stopped at low dwell. None is from Q980_9h_AC.
Source: `rows.csv`.
Cannot establish: that the policy *knew* these were good. The wrong stops in Fig. 4A have similar D_low.

## Fig. 4 — `fig4_failures.(png|pdf)`
Failure modes of frozen v1. Colour gives the outcome: green = accepted ≤ 5 pp, vermillion = wrong stop, open = abstained. Shape gives the specimen.

(A) Mask disagreement D_low (1 − IoU between the BSE-low and SE-low masks) against the |error| of the low-dwell fused estimate. Dashed line = T = 0.70; dotted line = 5 pp.
- All 7 wrong stops have D_low between 0.54 and 0.68, below T. Low D does not imply low error.

(B) Signed BSE-low error against signed calibrated-SE error. Shaded areas are the same-sign quadrants.
- 6 of the 7 wrong stops have same-sign BSE and SE errors (shared error), which detector agreement cannot detect.
- The exception is 0h-OV (BSE about +20 pp, SE about −2 pp).

(C) |Error| of the v1 output per ROI, grouped by specimen. The number under each specimen name is its accepted MAE: AsCast 3.2, Q980_0h_WC 8.3, Q980_9h_AC 13.1 pp. Hatched = abstained.

(D) Gross segmentation failure on AsCast_Detail_Nital.
- The BSE-low mask (11.0 %) captures only the dark boundary phase. The SE-low raw mask is 58.3 % (calibrated 32.3 %). The reference is 62.0 %.
- D_low = 0.92, so v1 requested BSE-high (D_high = 0.92) and then ABSTAINED.
- Always-accept pair fusion (Fused BSE+SE) accepts 21.7 %, a 40.4 pp wrong stop.

v1 wrong stops:

| ROI | Error |
|---|---|
| AsCast_Overview_Nital | 7.3 pp |
| Q980_0h_WC_Overview_Nital | 17.1 pp |
| Q980_0h_WC_Overview_Vilella | 8.6 pp |
| Q980_9h_AC_Detail_Nital | 6.8 pp |
| Q980_9h_AC_Detail_Vilella | 20.9 pp |
| Q980_9h_AC_Overview_Nital | 14.8 pp |
| Q980_9h_AC_Overview_Vilella | 10.0 pp |

Sources: `rows.csv` (METRIX_adaptive, METRIX_pair), recomputed masks.
**The images support "the measurement disagrees with the reference annotation". They cannot establish the physical cause (annotation error vs segmentation bias).**

## Fig. 5 — `fig5_additional_acquisition.(png|pdf)`
Value of additional acquisition (BSE-high, 10 µs).

(A) Per ROI:
- the initial low-dwell estimate (fused_low_se, open circle);
- the estimate updated with BSE-high (fused_high_se, square);
- the reference (star).

(B) Change in |error| after BSE-high (negative = improvement). Labels give |error| before→after in pp.

(C) Cost proxy of the low-dwell pair (light blue; 0.63 × 10⁶ at 0.3 µs, 1.05 × 10⁶ at 0.5 µs) plus BSE-high (+10.49 × 10⁶).

Area fractions in (A) are in %, differences in (B) in pp. Grey hatched rows/bars are **RETROSPECTIVE – not acquired by policy**. Frozen v1 escalated only Cast-DN (AsCast_Detail_Nital: 40.4 → 40.5 pp, then abstain).

(D) BSE-low and BSE-high images of Q980_9h_AC_Overview_Nital. This is the largest retrospective change: BSE mask 33.9 % → 18.9 %, Fused BSE+SE 35.7 % → 28.2 %, reference 20.9 %, |error| 14.8 → 7.3 pp.

(E) 256 × 256 px zooms (orange box) with the masks.

Across the 12 ROIs, adding BSE-high changes the within/outside-5 pp status for **0** ROIs.
Sources: `rows.csv` (fused_low_se, fused_high_se, requested); `claude_u1/results/u1_voi_retrospective.csv`; `view_cost`.
Cannot establish: prospective value of acquisition. Non-acquired rows are counterfactual replays of existing images.

## Fig. 6 — `fig6_uncertainty.(png|pdf)`
**Non-probabilistic ranges, not confidence intervals.** The METRIX-U1 trace is at τ = 5 pp.

(A) Per ROI, grouped by specimen (y axis: carbide area fraction, %, 0–100):
- the estimate f (pair fusion, black bar);
- the image-only range f ± u_meas, where u_meas = max(u_sens, u_det) (dark blue);
- the U1 envelope f ± half-width, where half-width = u_meas + training bias envelope, clipped to 0–100 % (light blue box);
- the reference (star): green = inside both, amber = outside the image-only range, vermillion = outside the U1 envelope.

Misses: image-only 6/12; U1 envelope 2/12 (Cast-DN, 9h-DV).

(B) U1 half-width (light) and u_meas (dark) in pp. The dashed line marks τ = 5 pp. Mean half-width is 21.6 pp and mean image-only half-width 8.7 pp, so U1 τ = 5 certifies no ROI. τ = METRIX-U1 certification tolerance (pp).
Sources: `claude_u1/results/u1_decision_traces.csv` (tau_pp = 5), `u1_comparison.csv`.
Cannot establish: coverage probability. The bias envelope comes from n = 2 training specimens per fold.

## Fig. 7 — `fig7_policy_comparison.(png|pdf)`
Policy comparison on 12 specimen-held-out ROIs (5 pp tolerance).
- (A) All-region macro MAE (pp; abstentions scored with the fallback estimate). The dashed line marks v1.
- (B) Accepted coverage.
- (C) Wrong stops (count out of 12).
- (D) Cumulative cost proxy over all 12 ROIs (×10⁶).

| Policy | MAE (pp) | Coverage | Wrong stops | Cost (×10⁶) |
|---|---|---|---|---|
| v1 adaptive | 11.32 | 0.92 | 7 | 20.6 |
| Immediate abstention (T = 0.70) | 11.30 | 0.92 (11/12) | 7 | 10.1 |
| Low-dwell pair | 11.30 | 1.00 | 8 | 10.1 |
| Always BSE-low | 15.67 | 1.00 | 9 | 5.0 |
| Always BSE-high | 14.41 | 1.00 | 8 | 130.9 |
| Calibrated SE | 10.19 | 1.00 | 8 | 10.1 |
| Training mean | 14.26 | 1.00 | 12 | 5.0 |
| Equal-cost random (20 seeds) | 11.27 ± 0.06 | 1.00 | 8.0 ± 0.0 | 20.6 |
| U1 τ = 5 (pre-registered) | 11.30 | 0.00 | 0 | 10.1 |
| U1 τ = 20 | 11.35 | 0.58 | 5 | 41.5 |
| U1 τ = 25 | 11.19 | 0.92 | 8 | 31.0 |

"Immediate abstention" acquires BSE-low + SE-low and accepts the fused pair if $D_{\mathrm{low}}$ ≤ 0.70, otherwise abstains at once (no BSE-high upgrade). It reproduces v1's decisions (same 11 accepts, same 7 wrong stops, same MAE to rounding) at half the cost (10.07 vs 20.55 × 10⁶), i.e. the single BSE-high upgrade in v1 bought nothing on this dataset. Source row: `results/supplementary/d_policy_comparison.csv`, policy `pair_gate_immediate_abstain_no_upgrade` (all_region_mae_pp 11.302, coverage 0.9167, wrong_stop_fraction_of_all 0.5833 → 7/12, total_cost_proxy 10,066,329.6).

**Variability statistics.** "Random (20 seeds)" is an equal-cost random acquisition policy; bars and labels are the mean ± SD (population SD, numpy default) across 20 seeds; error bars are drawn only when SD > 0. The spread is small because the realised randomness is small: across the 20 seeds there are only **4 distinct acquisition subsets in the AsCast fold** and a **single** realised subset in each of the Q980_0h_WC and Q980_9h_AC folds (checked from `random_rows.csv`, column `requested`). The SD therefore does not represent sampling uncertainty of the policy comparison; all other policies are deterministic (single value, no error bar).
Sources: `claude_u1/results/u1_comparison.csv` (exact values), `results/supplementary/d_policy_comparison.csv` (immediate abstention), plus `results/v1_outer/policies_summary.csv` and `random_rows.csv` (per-seed random values).
Cannot establish: statistical significance. n = 12 ROIs from 3 specimens.

## Fig. 8 — `fig8_requirements.(png|pdf)`
A requirements trace from each official Challenge 3.19 requirement to the measured number and the figure that shows it. PASS appears only where a number exists. Honest statuses:
- Wrong stops: "REPORTED (high)", 7/12.
- vs equal-budget random: **NOT BETTER on MAE** (11.32 vs 11.27 ± 0.06), with 1 fewer wrong stop (7 vs 8.0).
- "Recognize difficult cases, not discard nearly everything": PARTIAL for v1 (abstains 1/12 but makes 7 wrong stops) and FAIL for U1 τ = 5 (abstains on 12/12).
- Reliability score: PARTIAL (1 − D is not calibrated, and U1 ranges are non-probabilistic).

Cannot establish: compliance with any requirement not quantified in the frozen results.
