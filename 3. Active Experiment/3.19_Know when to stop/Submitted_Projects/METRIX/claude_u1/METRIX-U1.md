# METRIX-U1: what SEM agreement can and cannot support

> **Erratum (v1.0.1, 2026-12-18):** an independent re-check corrected five claims in this note. They are listed below and explained in [`METRIX-U1-CORRECTIONS-v1.0.1.md`](METRIX-U1-CORRECTIONS-v1.0.1.md). Numbers in `results/` are unchanged.
>
> 1. The 2/3 rank bound is withdrawn. The exchangeability premise fails.
> 2. The 82.7% common-mode share is an algebraic decomposition, not a physical attribution.
> 3. "BSE-high cannot help" is narrowed to the retrospective and training-predicted evidence.
> 4. f ± u_sens does not contain the threshold-perturbed estimates (0/12 ROIs).
> 5. "Certify" is replaced by "accept within the heuristic envelope".
>
> Corrected passages carry the tag **[v1.0.1]**.

**Method:** METRIX-U1 v1.0.0 (experimental; Claude-authored). **Branch:** `claude/metrix-u1` (worktree `G:\michack3-u1`), based on frozen `5b8a26e`.
**Owner decision (2026-12-18 07:52 ICT):** project owner replied "Approve as supplement" to: *Approve U1 as a supplementary uncertainty report next to frozen v1?* Scope: U1 is a supplementary uncertainty report and identifiability/value-of-observation finding. Frozen METRIX v1 stays the primary method and primary decision policy; U1 does not replace it.
**Status:** retrospective/exploratory. The outer test was exposed before the v1 freeze, so these results are not pristine external validation.
**Frozen v1 engine and canonical artefacts:** not modified. U1 calls the v1 fitting code read-only, and its Stage-1 estimate reproduces frozen `METRIX_pair` exactly (max |Δ| = 0.0).
**Pre-registration:** `PREREGISTRATION.md`, committed in `8fa60d0` before the U1 outer run.

## 1. Observation model and identifiability (Grand Challenge B)

For ROI *i* in specimen *s*, detector/dwell view *j*:

  y_ij = θ_i + b_s + b_j + ε_ij  (θ: true fraction; b_s: shared specimen bias; b_j: detector bias; ε: ROI-level noise)

**Proposition 1 (shared bias is invisible).** The joint law of every image-derived statistic of ROI *i* is unchanged by (θ_i, b_s) → (θ_i + c, b_s − c) for any c. Such statistics include detector differences, mask IoU, D = 1 − IoU and threshold sensitivity. So b_s, and with it the absolute error of any fusion, cannot be identified from any number of acquired SEM views that share b_s. Labelled training specimens identify b_s only for those specimens. Transferring that to a new specimen needs an exchangeability assumption.

**Proposition 2 (agreement measures only the differential mode).** For two detectors write y_1 = θ + c + d and y_2 = θ + c − d. Then the fused error is f − θ = c exactly, while |y_1 − y_2|/2 = |d|. Agreement bounds the fusion error only under an external assumption such as |c| ≤ κ|d|, and the data contradict that assumption:
- In training-only cross-fit residuals (24 records), Spearman ρ(|c|, |d|) = −0.09.
- RMS common mode is 15.8 pp; RMS differential mode is 7.7 pp.
- 82.7% of the three-view residual energy (BSE-low, calibrated SE-low, BSE-high) is common mode, and 48.7% of that sits at the specimen/model level. **[v1.0.1]** This is an algebraic decomposition. Counting two nearly identical BSE views inflates the share; for the fused pair it is 80.6%. It does not identify a physical cause such as annotation error, specimen bias, or SE-offset transfer.
- The identity f − θ = c holds numerically (max deviation 0.0).

**Counterexample (`test_shared_bias_non_identifiable_SYNTHETIC`).** Take identical images with two truths 13 pp apart. Every image-only rule, U1 included, returns the same output for both, so it is wrong within 5 pp in at least one of them. This proves only an algebraic possibility. It does **not** show the physical origin of the Q980_9h_AC error.

**Practical consequence.** Abstaining, or acquiring an *independent* measurement, is justified whenever the training-observed shared-bias magnitude is comparable to the tolerance. An independent measurement is one whose error is not common-mode with SEM thresholding: a chemically resolved phase map, a reference standard on the same specimen, or a second annotator. An extra SEM dwell or detector view is not independent in this sense. The training residual correlation between BSE-low and BSE-high is r = 0.973.

## 2. Uncertainty representation (Grand Challenge A)

U1 reports four separate components for each ROI. None of them is a confidence interval.

| Component | Definition | Source | Captures |
|---|---|---|---|
| `u_sens` | **[v1.0.1]** mean of the per-view half-ranges when each Otsu threshold moves by ±0.05 (normalised intensity). This is a magnitude: f ± u_sens does *not* contain the perturbed fused estimates (0/12 ROIs). See `results_v101/` for the actual asymmetric range | acquired images | threshold/segmentation sensitivity and image noise near the threshold |
| `u_det` | \|y_BSE − y_SE,cal\| / 2 | acquired images | cross-detector differential error |
| `B_train` | max over the 2 training specimens of \|specimen-mean cross-fitted residual\| | training labels only | training-observed shared/specimen bias |
| status | "NON-IDENTIFIABLE from acquired views" | Proposition 1 | shared bias for the new specimen |

The reported range is f ± (B_train + max(u_sens, u_det)). It is labelled "non-probabilistic sensitivity + training-observed bias envelope". ~~With n = 2 exchangeable training specimens, P(|b_new| ≤ max(|b_1|, |b_2|)) ≤ 2/3.~~ **[v1.0.1] Withdrawn.** B_train comes from single-specimen cross-fitted models, while the outer estimate uses a two-specimen model. These are different estimators, so the residuals are not exchangeable. The envelope carries **no probability statement**. A distribution-free 95% statement would in any case need at least 19 exchangeable specimens.

Training-only B_train for Stage 1: 11.6, 14.6 and 12.5 pp in the AsCast, Q980_0h_WC and Q980_9h_AC held-out folds.

## 3. Decision policy and value of information (Grand Challenge C)

All three actions use tolerance τ = 5 pp, fixed in advance:
- **ACCEPT** if B_train + u_meas ≤ τ.
- **REQUEST** a view *v* if its predicted half-width B_train,v + median_train(u_meas,v) ≤ τ. This is a decision-changing value-of-information test that uses training data only and needs no loss weights.
- **ABSTAIN** otherwise, with the dominant reason.

Access is strictly sequential. Stage 1 reads only `bse_low` and `se_low`; reading an unrequested view raises an error, and every read is logged in the traces. Outer labels are guarded during fitting and are read by the evaluator only after all of a fold's decisions are made.

## 4. Retrospective outer results (12 ROIs, 3 specimen-held-out folds)

| Policy | Coverage | All-region macro MAE | Accepted macro MAE | Wrong stops (5 pp) | Cost proxy (% of v1 adaptive) |
|---|---|---|---|---|---|
| Training average | 12/12 | 14.26 | 14.26 | 12 | 24.5% |
| Always BSE-low | 12/12 | 15.67 | 15.67 | 9 | 24.5% |
| Always BSE-high | 12/12 | 14.41 | 14.41 | 8 | 636.7% |
| Calibrated SE | 12/12 | 10.19 | 10.19 | 8 | 49.0% |
| Low-dwell pair | 12/12 | 11.30 | 11.30 | 8 | 49.0% |
| Frozen METRIX v1 adaptive (T = 0.70) | 11/12 | 11.32 | 8.20 (pooled 8.66) | 7 | 100% |
| Immediate abstention (T = 0.70) | 11/12 | 11.30 | 8.20 | 7 | 49.0% |
| Equal-cost random (mean of 20 seeds) | 12/12 | 11.27 | n/a | 8.0 (mean) | 100% |
| **U1, τ = 5 (pre-registered)** | **0/12** | 11.30 (estimate still reported) | undefined | **0** | **49.0%** |
| U1, τ = 20 (sweep) | 7/12 | 11.35 | 8.19 | 5 at 5 pp; 1 at τ | 202% |
| U1, τ = 25 (sweep) | 11/12 | 11.19 | 11.85 | 8 at 5 pp; 1 at τ | 151% |

Uncertainty semantics (descriptive, retrospective, n = 12):
- **Reference inside the U1 range:** 10/12, mean half-width 21.6 pp.
- **Reference inside the image-only range f ± u_meas:** 6/12, mean half-width 8.7 pp.
- **Misses:** AsCast_Detail_Nital (40 pp error; D = 0.92, a gross segmentation failure that v1's gate does flag) and Q980_9h_AC_Detail_Vilella (20.9 pp).
- **Specimen level:** 1/3 held-out specimens exceed their training envelope (Q980_9h_AC: 13.1 vs 12.5 pp). AsCast sits on the boundary (11.5 vs 11.6). **[v1.0.1]** This is a descriptive count only. No rank-bound interpretation applies.

Value of information:
- **Predicted (training only):** at τ = 5, predicted Stage-2 half-widths are 17–21 pp. **[v1.0.1]** So U1's training-predicted test does not expect BSE-high to change the decision, and U1 does not request it. This is a model prediction, not a demonstration.
- **Observed retrospectively:** BSE-high was *not acquired by U1* and was read for evaluation only. It improves error by a mean of 0.84 pp (median 0.09, range −0.75 to +7.49) at about 12.5× the Stage-1 per-ROI cost, and changes the 5 pp status of **0/12** ROIs. Prospective usefulness was not tested.
- At τ = 20–25 the test does request BSE-high for 2–3 ROIs. That is the regime where bias no longer dominates.

Pre-registered falsification checks:
- U1 inclusion (0.83) is greater than image-only inclusion (0.50): **not falsified**.
- No τ setting has a majority of accepted ROIs with error > τ (τ = 20: 1/7; τ = 25: 1/11): **not falsified**.

## 5. Interpretation

With this starter data, U1 accepts no ROI within 5 pp from SEM evidence alone **[v1.0.1: "certified" → "accepted within the heuristic envelope"]**. The binding uncertainty is a specimen-level common-mode bias of about 12–15 pp, which is visible in **training** data and invisible to detector agreement. METRIX v1's acceptances (7 of 11 wrong at 5 pp) are therefore not supported by the agreement evidence at 5 pp. U1 turns them into reported estimates with explicit uncertainty components and a bias status, at 49% of v1's cost. **[v1.0.1]** Its training-predicted test does not expect another SEM dwell to change the 5 pp decision, because the two BSE residuals correlate at r = 0.97. Retrospectively this held for 0/12 status changes. That does not prove the dwell carries no information. Stopping at the cheap pair and reporting the estimate with its separate sensitivity and bias terms is the action U1 takes. Requesting an independent measurement is justified only when one exists.

U1 does **not** lower MAE. At matched coverage (τ = 25, 11/12) its accepted MAE (11.85) is worse than v1's (8.20), because it accepts the 40 pp ROI that v1's mask gate rejects. Mask disagreement D does carry some gross-failure ranking signal: retrospective Spearman with |error| is 0.49, against −0.09 for u_det. Combining D with U1 was **not** pre-registered and is not claimed.

## 6. Limitations

- Only 3 specimens, so B_train rests on 2 specimens per fold.
- Reference masks are approximate and annotation uncertainty is not separately identifiable here. It is folded into B_train.
- The ±0.05 threshold perturbation is a fixed convention.
- The cost proxy is dwell × pixels.
- The outer data were exposed, so every outer number is retrospective.

## 7. Narration (about 20 s)

"Claude asked when SEM agreement can justify stopping. It proved that detector agreement sees only the differential part of the error, so a bias the detectors share is invisible. Training data alone show that shared bias is twelve to fifteen points, larger than the five-point tolerance. METRIX-U1 therefore reports each measurement with separate sensitivity and bias terms. It accepts no region at five points. It skips the expensive high-dwell scan because, in training, that scan's error tracked the cheap one closely; retrospectively the scan changed no five-point outcome."

## 8. Attribution

- **Claude (Opus 5.5, `claude-opus-5-5`, in this Claude Code desktop session):**
  - the common-mode/differential-mode derivation and identifiability propositions;
  - the U1 specification and pre-registration;
  - implementation (`metrix_u1.py`, `run_u1_outer.py`, `analyze_u1.py`, `test_u1.py`);
  - the retrospective run, the figure and this note.
- **Prior work U1 builds on:** the v1 estimator, calibration and comparators are the original deterministic METRIX v1. U1 is separate from the historical Claude Round 1 review.
- **Spend:** no Messages-API calls were made through `G:\michack-claude-v2\runner`, so the API ledger is unchanged at $0.006508. Claude Code session token usage is not metered by the project ledger and is not claimed here.
