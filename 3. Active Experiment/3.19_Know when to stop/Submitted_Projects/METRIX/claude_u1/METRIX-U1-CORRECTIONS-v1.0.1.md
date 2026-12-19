# METRIX-U1 v1.0.1 — verification addendum and claim corrections

**Date:** 2026-12-18, written about 08:30 ICT. **Author:** Claude (Opus 5.5, `claude-opus-5-5`, Claude Code desktop session).
**Scope:** an independent re-check of the METRIX-U1 v1.0.0 derivation, statistics and implementation, as requested by the final completion directive (§5).
**What did not change:**
- The v1.0.0 results in `claude_u1/results/` are byte-identical (SHA-256 values in `handoff_manifest.json`).
- The frozen v1 engine and frozen v1 results were not touched.
- New numbers live only in `claude_u1/results_v101/`, written by `claude_u1/verify_u1_v101.py`.

Reproduce:

```
python claude_u1/verify_u1_v101.py --data G:/michack3-work/data/processed
```

The script refits the three fold models with `fit_final_v1`, so expect about 1–2 minutes. It reproduces the v1.0.0 Stage-1 estimates exactly; see `fused` in `u1_v101_sensitivity.csv` against `estimate` in `u1_decision_traces.csv`.

## 5.1 Common-mode residual share is a decomposition, not a cause

The v1.0.0 claim was: "82.7% of the three-view residual energy is common mode".

What was checked: the arithmetic is correct. On 24 training cross-fit records:
- The three-view common-mode energy fraction is 0.827.
- For the two views the estimator actually fuses (BSE-low and calibrated SE-low), it is 0.806.

What is wrong is the interpretation. The three-view figure counts BSE-low and BSE-high as two separate views. Their residuals correlate at r = 0.973, so they are nearly one measurement, and this inflates the common share. The figure is an algebraic split of (reference − estimate) into a part shared across views and a part that differs between them. It does **not** measure the physical contribution of a specimen-dependent bias.

The shared part is a mix of several sources that three specimens cannot separate:
- error in the reference annotation;
- segmentation or threshold bias at the specimen level;
- error in transferring the SE calibration offset;
- etching or contrast effects.

**Corrected wording:** "About 81% of the training cross-fit residual energy of the fused BSE-low/SE-low pair is shared between the two detectors. Detector disagreement therefore cannot reveal it. Its physical origin is not identified."

## 5.2 The 2/3 rank bound is withdrawn

The v1.0.0 claim was: "With n = 2 exchangeable training specimens, P(|b_new| ≤ max(|b_1|, |b_2|)) ≤ 2/3."

The claim fails for three reasons:
1. **The inequality points the wrong way.** If |b_new|, |b_1| and |b_2| were exchangeable with no ties, the probability would be exactly 2/3, not at most 2/3.
2. **The exchangeability premise fails by construction.**
   - b_1 and b_2 are specimen-mean residuals of *single-specimen* cross-fitted models.
   - b_new is the residual of the *two-specimen* outer model.
   - These are different estimators, so the three quantities are not exchangeable even if the specimens are.
   - The data show the gap directly: the same specimen gets different single-specimen residuals depending on which other specimen trained the model. Q980_0h_WC gets −4.2 or −12.5 pp; AsCast gets +14.1 or +8.9 pp. The outer two-specimen residuals are +11.5 (AsCast), −8.3 (Q980_0h_WC) and −13.1 pp (Q980_9h_AC).
3. **It cannot be tested.** Three specimens are too few to test exchangeability.

**Correction:** all probabilistic language about the envelope is removed. B_train is a *training-observed magnitude* and nothing more. "1 of 3 held-out specimens fell outside their envelope" is a descriptive count. It is not evidence for or against calibration.

## 5.3 Usefulness of the additional BSE-high observation

The v1.0.0 note made two claims: "another SEM dwell cannot help", and BSE-high "can never change the decision". Four separate quantities were mixed together there.

| Quantity | Evidence | Value |
|---|---|---|
| Observed correlation | training cross-fit residuals, BSE-low vs BSE-high | r = 0.973 (24 records) |
| Training-predicted policy decision | U1 value-of-information test at τ = 5 pp | predicted Stage-2 half-width 17–21 pp > 5 pp, so U1 does not request BSE-high at τ = 5 |
| Retrospective measurement change | outer ROIs, BSE-high **not acquired by the U1 policy** and read only for evaluation | mean improvement +0.84 pp, median +0.09 pp; 7/12 ROIs improved; range −0.75 to +7.49 pp; 5 pp status changed for 0/12 |
| Prospective acquisition usefulness | — | **not tested** (no prospective acquisition exists) |

High correlation does not show that BSE-high carries no information. One ROI improved by 7.5 pp.

**Corrected claim:** "Under U1's training-predicted envelope, BSE-high is not expected to change the 5 pp decision. Retrospectively it changed no ROI's 5 pp status (0/12) at about 12.5× the Stage-1 cost per ROI. This does not establish that higher dwell is useless for other tolerances, specimens or segmenters."

## 5.4 Threshold-sensitivity term — implementation check

**Interpretation tested.** Does the symmetric range f ± u_sens contain the fused estimates obtained when the BSE and SE Otsu thresholds are each moved by ±δ (δ = 0.05 normalised intensity)?

**Result:** no, for **0/12** ROIs. This holds both for moving both thresholds the same way and for the full 3 × 3 perturbation grid. See `results_v101/u1_v101_sensitivity.csv`.

There are two reasons:
- **The interval is not centred.** u_sens is the *mean of the two per-view half-ranges*, so it equals half the fused range only when f sits exactly at the midpoint. It never does: the response is asymmetric by up to 1.45 pp.
- **u_sens can understate the spread.** The perturbed fused estimates spread by up to 7.9 pp below and 8.5 pp above f, versus u_sens of 3.6–8.3 pp.

Two other suspected causes were ruled out:
- **Calibration-offset clipping** of SE never triggered (0/12).
- **Clipping of the reported envelope to [0, 1]** affects only `AsCast_Detail_Nital`, where the lower bound sits at 0.0. Its displayed range is therefore asymmetric.

Because u_meas = max(u_sens, u_det), the image-only range f ± u_meas still covers the perturbation grid for only 4/12 ROIs.

**Correction:**
- *Terminology:* u_sens is renamed in prose to **"mean per-view threshold-sensitivity magnitude"**. It is *not* described as a range that contains the perturbed measurements.
- *Implementation:* a separately versioned v1.0.1 column (`v101_sens_lo`, `v101_sens_hi`) reports the actual asymmetric [min, max] of the fused estimate over the 3 × 3 grid.
- *Kept as-is:* the v1.0.0 decisions are unchanged. At τ = 5 the envelope is dominated by B_train (11.6–14.6 pp). An under-statement of 1.45 pp or less in u_sens cannot change any τ = 5 decision, because every ROI is already ABSTAIN.

## 5.5 Terminology

| Term in v1.0.0 | Status | Replacement |
|---|---|---|
| "certify", "certified", "certification" (prose) | unjustified: B_train is a heuristic, not a calibrated bound | "accept within the heuristic envelope" / "supported" |
| `certified_stage1`, `certified_stage2` (reason codes in the frozen v1.0.0 CSV) | kept for reproducibility | glossed as "envelope within tolerance (heuristic)" in the UI and docs |
| "confidence" | not used for U1. v1's `reliability_score = 1 − D` is a mask-agreement score, not a probability | — |
| "guaranteed", "validated" | not justified anywhere: n = 3 specimens, retrospective use of exposed outer data | "retrospective, descriptive" |
| "reliable measurement" | not justified at 5 pp for any ROI | "measurement with reported sensitivity and training-observed bias" |
| "uncertainty interval" | U1 ranges are non-probabilistic | "non-probabilistic sensitivity + training-observed bias envelope" |

## 5.6 Manifest

`handoff_manifest.json` now carries a `post_merge_status` block. It records:
- the actual merge (`651fac9` on `main`);
- this addendum;
- the v1.0.1 outputs and their checksums;
- Workbench integration status.

The original `owner_approval` record is preserved verbatim.

## Net effect on U1 conclusions

These conclusions still stand:
- **Detector agreement cannot detect a shared error.** This is Proposition 2, an algebraic identity.
- **The training-observed shared-bias envelope exceeds the 5 pp tolerance in every fold.** B_train is 11.6–14.6 pp.
- **No ROI is accepted at τ = 5.** That is 0 wrong stops at **0 coverage**, which is not superior performance.

These claims are withdrawn or weakened:
- the probabilistic 2/3 statement;
- the physical reading of the 82.7% figure;
- "BSE-high cannot help";
- the containment interpretation of u_sens;
- every instance of "certify" in prose.
