# SE Before High Dwell: Uncertainty-Driven Stopping for SEM Carbide Measurement

**Microscopy Hackathon 3 — Challenge 3.19 (*Know when to stop*) · Solo Entry**  
Codebase: extends `DL4EM/michack3-reliable-sem` (MIT) · Dataset: HCCI SEM Subset, Zenodo `21931379` (CC BY 4.0)

---

## 1. Why Intensity Baselines Fail on HCCI SEM

Global gray-level thresholds and simple quality gates fail on the 12 public HCCI regions of interest (3 specimens × 4 views) for two physical reasons compounded by a steep cost asymmetry:

1. **Contrast polarity inversion (`AsCast_Detail_Nital`, GT `62.05%`)**: Eutectic carbide interiors in BSE match the metallic matrix brightness, leaving only a dark etched boundary trench. Otsu predicts ~11% on both `bse_low` (`-51.05 pp`, `IoU = 0.13`) and `bse_high` (`-51.37 pp` at 33x dwell cost). Low-dwell secondary electrons (`se_low`, `0.3 µs`) recover topographic phase contrast and drop Otsu error to `-3.71 pp` (`IoU = 0.589`).
2. **Rough etched matrix texture (`Q980_0h_WC`, `Q980_9h_AC`)**: Eutectic carbides form smooth islands and networks, whereas the etched matrix contains sub-micron precipitates and pores that darken local BSE intensity and inflate Otsu estimates by `+12` to `+36 pp`.
3. **Asymmetric acquisition cost**: Under the starter `Replay` cost proxy (`dwell_us × crop_pixels`), `bse_low` and `se_low` cost `0.42M` each (`0.3–0.5 µs`), whereas `bse_high` costs `10.49M` (`10 µs`, 20–33x higher). Acquiring `se_low` before `bse_high` adds complementary relief contrast at ~13× lower cost than `bse_low + bse_high`.

---

## 2. Method

### Within-image physics-texture features and linear classifier
Each image is downsampled `2x` (`512×512`) and mapped to **32 within-image features** (`src/reliable_sem/features.py`) computed per image: smoothed intensities (`σ = 1, 4, 10, 24`), image-wise CDF quantile maps (`q_s4, q_s10`), Difference-of-Gaussians and quantile contrast, shot-noise-corrected local standard deviations (`σ = 2, 5, 12`, via Laplacian MAD), gradient magnitudes and quantiles, disk morphological opening/closing/top-hat/gradient (`r = 5, 14`), and Laplacian-of-Gaussian (`σ = 2, 6, 14`). Multi-detector stages append **5 cross-detector channels** (`bse - se` quantile, texture, gradient differences, and agreement).

Pixel masks come from **L2-regularized logistic regression** (`alpha = 20.0`, standardized features, **fixed Bayes threshold `0.50`**) followed by morphological cleanup (`min_area = 400`, `hole_area = 800` at `1024×1024`). Three alternatives performed worse in full 3-fold Leave-One-Specimen-Out (LOSO) ablations (`bse_low+se_low` / `+bse_high` MAE): inner 1-specimen CV threshold tuning (`12.30` / `12.12 pp`), `HistGradientBoosting` (`14.84` / `12.95 pp`), and a soft `logreg+hgb` ensemble (`13.09` / `11.29 pp`), vs **`11.47` / `10.51 pp`** for fixed-`0.50` `logreg`.

### Epistemic + aleatoric uncertainty and sequential `Replay` policy
Every training fold fits two single-specimen sub-models (`M_specA`, `M_specB`) inside each training fold (`uncertainty.py`). On any test ROI:
- **Boundary ambiguity** (`calib_band_pp`): `0.5 * P(0.30 < p < 0.70) * 100`.
- **Epistemic spread** (`epistemic_std_pp`): standard deviation of `M_specA` and `M_specB` predicted fractions (in `pp`).
- **Trench geometry penalty** (`trench_risk_pp`, Stage 1 only): `max(0, (perim/area - 0.10) * 150)`.

Stage risks combine in quadrature (`risk_1 = sqrt(calib_band_pp^2 + epistemic_std_pp^2 + trench_risk_pp^2)`; `risk_2, risk_3 = sqrt(calib_band_pp^2 + epistemic_std_pp^2)`). Cross-detector disagreement (`det_disagree_pp = |f(bse_low) - f(se_low)| * 100`) is excluded from `risk_2` (including it dropped Stage-2 Spearman correlation from `+0.68` to `+0.24`) and instead drives a **conflict guard** before Stage 3:

1. Start with `bse_low`: if `risk_1 <= 5.0 pp`, **accept** immediately (`0.42–0.52M`).
2. Otherwise request `se_low` and run the fused model: if `risk_2 <= 5.0 pp`, **accept** (`0.63–1.05M`).
3. If `det_disagree_pp > 20 pp`, **abstain** without paying for `bse_high` (saves `10.5M` on polarity-inverted regions). Otherwise request `bse_high` and **accept** if `risk_3 <= tau_abstain` (`5.0` or `6.5 pp`); otherwise **abstain**.

---

## 3. 3-Fold LOSO Results (12 HCCI ROIs, `tol = 5.0 pp`)

| Policy / Method | Coverage | Cost (M) | Macro MAE (pp) | Macro IoU | Wrong-Stop (Acc / All) |
|---|---:|---:|---:|---:|---:|
| `starter_training_mean` | 1.00 | 0.42 | 14.26 | — | 1.00 / 1.00 |
| `starter_otsu_low` | 1.00 | 0.42 | 15.67 | 0.480 | 0.75 / 0.75 |
| `starter_otsu_qgate` (50% upgrade) | 1.00 | 5.66 | 15.09 | 0.525 | 0.75 / 0.75 |
| `starter_otsu_qgate_abstain` | 0.33 | 5.66 | 35.33 | 0.297 | 1.00 / 0.33 |
| `starter_otsu_high` | 1.00 | 10.91 | 14.41 | 0.566 | 0.67 / 0.67 |
| `ours_bse_low` | 1.00 | 0.42 | 16.15 | 0.576 | 0.83 / 0.83 |
| `ours_se_low` | 1.00 | 0.42 | 11.88 | 0.437 | 0.67 / 0.67 |
| `ours_low_fused` (`bse_low+se_low`) | 1.00 | 0.84 | 11.47 | 0.633 | 0.50 / 0.50 |
| `ours_high_fused` (`+bse_high`) | 1.00 | 11.32 | 10.51 | 0.651 | 0.42 / 0.42 |
| `seq_low_dwell_strict` (`tau=5.0`) | 0.33 | 0.80 | **3.12** | **0.856** | **0.00 / 0.00** |
| `seq_low_dwell_abstain` (`tau=6.5`) | 0.58 | 0.80 | **3.64** | **0.818** | 0.12 / 0.08 |
| `seq_full_strict` (`tau=5.0, guard=20`) | 0.42 | 6.91 | **2.91** | 0.840 | **0.00 / 0.00** |
| `seq_full_abstain` (`tau=6.5, guard=20`) | 0.50 | 6.91 | **3.40** | 0.817 | 0.17 / 0.08 |
| `seq_full_abstain_noguard` | 0.50 | 7.79 | 3.40 | 0.817 | 0.17 / 0.08 |

*20-seed equal-budget random 50% upgrades (`5.66M`): Otsu `14.97 ± 0.56 pp` (`IoU 0.532`), logreg `15.30 ± 0.66 pp` (`IoU 0.593`).*

1. **Error–cost–coverage trade-off (Fig. 1)**: Adding cheap `se_low` cuts full-coverage MAE from `16.15` to `11.47 pp` at `0.84M`, beating every static starter control and 20-seed random upgrade at 7–13× lower cost. Under selective stopping, `seq_low_dwell_strict` achieves `3.12 pp` MAE, `0.856` IoU, and `0%` wrong stops at `33%` coverage for `0.80M` — 7.1x cheaper and 11.3x lower error than `starter_otsu_qgate_abstain` (`35.33 pp` at `5.66M`). Raising the abstention limit to `tau = 6.5 pp` lifts low-dwell coverage to `58%` (`7/12` ROIs) at `3.64 pp` MAE (`1` wrong stop).
2. **Uncertainty ranking flips sign (Fig. 2)**: Starter `QualityGate` is anti-correlated with true held-out error (Spearman $\rho = -0.68, p = 0.015$). Our score yields $\rho = +0.64$ ($p = 0.026$) on Stage 1, $+0.68$ ($p = 0.015$) on Stage 2, $+0.88$ ($p = 0.0002$) on Stage 3, and $+0.72$ ($p = 0.008$) on the 3-stage trajectory.
3. **Trace-level behavior (Fig. 3)**: `Q980_0h_WC_Detail_Vilella` stops at `bse_low` (`3.5 pp` error, `0.52M`, saving 96% dwell); `Q980_9h_AC_Detail_Nital` upgrades to `se_low` and drops from `9.2 pp` to `1.5 pp` (`0.63M`, `IoU = 0.92`); `AsCast_Detail_Nital` triggers the `>20 pp` BSE/SE conflict guard (`33.4 pp` disagreement) and abstains at `0.63M`, saving `10.5M`; `AsCast_Overview_Nital` escalates to `bse_high` and still abstains (`12.7 pp > 6.5 pp` risk) rather than reporting a `19.4 pp` error.

---

## 4. Pre-Kickoff Disclosure and Attribution

When `AsCast` is held out, both training specimens (`Q980_0h_WC`, `Q980_9h_AC`) have dark BSE carbides, so the controller abstains on polarity-inverted `AsCast` regions at `tau <= 6.5 pp` rather than issuing high-error estimates. Before official hackathon kickoff (`Dec 15, 2026, 10:00 AM EST`), I set up the environment, reproduced the starter baselines on the 48-image subset, diagnosed the failure modes, and drafted an initial feature-segmentation prototype. During the official hackathon window (`Dec 15–17 EST`), I completed the backbone and threshold ablations, the uncertainty score, the conflict-guarded sequential policy, the 20-seed comparisons, unit tests (`30/30`), figures, and documentation.

Code extends `DL4EM/michack3-reliable-sem` under MIT; HCCI data is CC BY 4.0 (Bachmann, Stiefel, Müller, & Mücklich, 2026, Zenodo DOI `10.5281/zenodo.21931379`).
