# METRIX — Scientific contribution (verified against frozen results, 2026-12-18)

All numbers come from `results/v1_outer/rows.csv`, `results/v1_outer/policies_summary.csv`, `claude_u1/results/*`, `claude_u1/results_v101/*` and `metrix_v2/results/*`. They were re-derived on 2026-12-18 at about 10:15 ICT.

**Scope:** 12 ROIs from 3 specimens, with specimen-held-out folds. The outer test was exposed before the freeze, so every outer number is **retrospective and descriptive**. No significance claim is made.

## 1. Detector agreement does not imply measurement accuracy

Frozen METRIX v1 accepts a region when the BSE-low and SE-low Otsu masks agree, that is, when D_low = 1 − IoU ≤ T = 0.70.

**Evidence.**
- All 7 of v1's wrong stops (accepted with |error| > 5 pp) have D_low between 0.54 and 0.68, inside the "agreement" region. Their errors range from 6.8 to 20.9 pp.
- In 6 of the 7, BSE-low and calibrated SE-low miss the reference in the **same direction**:

| ROI | BSE-low error (pp) | Calibrated SE-low error (pp) |
|---|---|---|
| Q980_9h_AC_Detail_Vilella | +20.6 | +21.1 |
| Q980_9h_AC_Overview_Nital | +13.1 | +16.6 |

**Why.** Write the two detector errors as a shared part c and a differential part d: y₁ = θ + c + d and y₂ = θ + c − d.
- The fused estimate's error is exactly c.
- Agreement only measures |d|.
- So no amount of agreement can bound c without an external assumption (Proposition 2, `claude_u1/METRIX-U1.md`).

In the training cross-fit, about 81% of the residual energy of the fused pair is shared between the detectors. This is an algebraic decomposition. It does not identify a physical cause, which could be any of:
- annotation error;
- specimen-level threshold bias;
- SE-offset transfer;
- etching or contrast.

**Specimen effect.** v1 accepted all four Q980_9h_AC ROIs, and all four are wrong. Accepted MAE is 13.1 pp for Q980_9h_AC, against 3.2 pp for AsCast and 8.3 pp for Q980_0h_WC.

## 2. More acquisition of the same modality does not remove a shared error

**Evidence.** The BSE-high view (10 µs dwell; its cost proxy is 10–17× that of the low-dwell pair for the same ROI) was read retrospectively for every ROI, including the ROIs the policy never asked for. It:
- changed the 5 pp within/outside status of **0 of 12** ROIs;
- had a mean |error| change of −0.84 pp (median −0.09);
- improved 7 ROIs, with a range of −7.5 to +0.7 pp.

On the one ROI where v1 itself requested BSE-high (AsCast_Detail_Nital), the error went from 40.4 to 40.5 pp, and D_high = 0.92 kept the ABSTAIN decision.

**Why.** In training, BSE-low and BSE-high residuals correlate at r = 0.97. A longer dwell reduces noise, which is part of d, but leaves the bias that both views share, which is part of c.

**Not established.** That higher dwell is useless in general. Prospective acquisition, other tolerances and other segmenters were not tested.

## 3. Reliability, coverage and cost interact

### At the frozen threshold T = 0.70
- v1 reaches an accepted MAE of 8.20 pp at 11/12 coverage. Nearly all of this gain comes from abstaining on **one** gross segmentation failure, AsCast_Detail_Nital: the BSE-low mask catches 11.0 % against a 62.0 % reference, a 40.5 pp error.
- Its all-region MAE of 11.32 pp equals the always-accept low-dwell pair (11.30 pp) and does not beat equal-cost random upgrades (11.27 ± 0.06 pp).
- **Immediate abstention** uses the same D_low gate without buying BSE-high. It gives identical decisions at half the cost proxy: 10.07 × 10⁶ vs 20.55 × 10⁶.

### Post-hoc threshold sweep
The sweep below is descriptive only; T was fixed before the outer run. Lowering T buys accepted accuracy only by giving up coverage and spending more.

| T | Coverage | Accepted MAE (pp) | Wrong stops | Cost proxy (× 10⁶) |
|---|---|---|---|---|
| 0.50 | 0.25 | 2.07 | 0 | 135.9 |
| 0.65 | 0.75 | 8.81 | 5 | 62.5 |
| 0.70–0.90 | 0.92 | 8.20 | 7 | 20.6 |
| 0.95 | 1.00 | 11.30 | 8 | 10.1 |

### Two degenerate results
- **U1 at τ = 5 pp** declines every ROI, because the training-observed shared-bias envelope (11.6–14.6 pp) is larger than the tolerance. Its 0 wrong stops come at **0 coverage**, which is *not* superior.
- **METRIX-v2** has three variants, pre-registered and fitted on training data only. None beats equal-cost random or a coverage-matched random gate. The training-fitted fusion weight was unstable (w = 0 to 0.75 across folds) and worsened all-region MAE to 13.06 pp.

## 4. What METRIX demonstrates experimentally

1. **A working sequential stop/acquire/abstain loop.** It runs on recorded SEM views, with:
   - strict replay: unacquired views cannot be read;
   - per-step decision traces;
   - a documented dwell-based cost proxy;
   - specimen-held-out evaluation against all required comparators.
   It runs in the notebooks and the live Workbench.
2. **The loop reliably catches gross segmentation failures.** Here that is the 40.5 pp AsCast_Detail_Nital case.
3. **Detector agreement is the wrong stopping signal for shared, specimen-level bias.** This is shown both algebraically and empirically, and it is why most stops were wrong.
4. **The cheapest informative action is a complementary detector, not more dwell.** The calibrated SE-low view is the best single estimator (all-region MAE 10.19 pp). The low-dwell pair gets 11.30 pp at 7.7 % of the always-high cost.
5. **An independent reference signal is needed to know when to stop at 5 pp.** That could be a chemically resolved phase map, a reference standard on the same specimen, or a second annotator. More of the same SEM evidence is not enough.

## 5. Unresolved limitations

- **Sample size.** n = 3 specimens, 12 ROIs, so the effective sample size is about 3. Within-specimen effects are confounded with ROI type, etchant and magnification.
- **Exposed outer test.** All outer results are retrospective. U1 and v2 were developed after the exposure.
- **Approximate references.** Reference masks are approximate annotations, so "error" means disagreement with the annotation. Annotation uncertainty cannot be separated out.
- **Cost proxy.** The cost is dwell × pixels. It is not acquisition time or electron dose. Replay omits drift, damage, registration and overhead.
- **No verified pixel size**, so no physical scale bars.
- **Uncalibrated reliability measures.** D and U1 ranges are not calibrated probabilities or confidence intervals.
- **Untested settings.** Prospective acquisition, other instruments and other segmenters were not tested.
