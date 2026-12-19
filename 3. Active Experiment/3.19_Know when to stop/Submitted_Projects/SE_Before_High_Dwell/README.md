# SE Before High Dwell: Uncertainty-Driven Stopping for SEM Carbide Measurement

Submission for **Microscopy Hackathon 3 — Challenge 3.19 (*Know when to stop*)**, built on the [DL4EM starter repository](https://github.com/DL4EM/michack3-reliable-sem).

The task is to measure the 2D area fraction of eutectic carbides in high-chromium cast iron (HCCI) across three held-out specimen conditions, then decide on each region of interest (ROI) whether to accept the estimate, request another SEM view through `Replay`, or abstain.

## Why intensity baselines fail here

Inspection of the 12 public HCCI ROIs exposes two physical failure modes and a steep acquisition-cost asymmetry:

1. **Contrast polarity inversion (`AsCast_Detail_Nital`, GT `62.05%`)**: Carbide interiors in BSE match the matrix gray level, leaving only a dark etched boundary trench. Otsu predicts ~11% (`-51.05 pp` on `bse_low`; `-51.37 pp` on `bse_high` at 33x dwell cost), whereas low-dwell secondary electrons (`se_low`, `0.3 µs`) reveal surface topography and reduce Otsu error to `-3.71 pp` (`IoU = 0.589`).
2. **Rough etched matrix (`Q980_0h_WC`, `Q980_9h_AC`)**: Carbides form smooth islands and networks while the etched matrix contains precipitates and pores. Global gray-level thresholds over-segment the matrix by `+12` to `+36 pp`.
3. **Detector cost asymmetry**: `bse_low` and `se_low` cost `0.3–0.5 µs` (`0.42M` mean cost proxy each), while `bse_high` costs `10 µs` (`10.49M`, 20–33x higher). Acquiring `se_low` before `bse_high` adds boundary and relief contrast at ~13× lower cost than `bse_low + bse_high`.

## Main results (3-fold LOSO via `Replay`, `tol = 5.0 pp`)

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

Key numbers across the 12 held-out ROIs:

- **Low-dwell multimodal fusion (`bse_low + se_low`)** lowers full-coverage MAE from `16.15 pp` (`bse_low` alone) and `14.26 pp` (`training_mean`) to **`11.47 pp`** (`IoU = 0.633`) at `0.84M` cost, outperforming 20-seed equal-budget 50% random upgrades (`otsu`: `14.97 ± 0.56 pp`, `logreg`: `15.30 ± 0.66 pp` at `5.66M`).
- **Selective stopping beats the starter gate**: at matching `33%` coverage, `seq_low_dwell_strict` cuts error from `35.33 pp` to **`3.12 pp`** (IoU `0.856`), removes all wrong stops (`0.00` vs `1.00`), and costs **`0.80M`** (7.1x cheaper than `5.66M`). Relaxing abstention to `tau = 6.5 pp` increases coverage to `58%` (`7/12` ROIs) at `3.64 pp` MAE (`1` wrong stop).
- **Risk calibration reverses the starter failure**: Spearman correlation between predicted risk and true held-out error moves from `starter_qgate` **$\rho = -0.68$** ($p = 0.015$) to **$+0.64$** at Stage 1 (`bse_low`), **$+0.68$** at Stage 2 (`+se_low`), **$+0.88$** at Stage 3 (`+bse_high`), and **$+0.72$** across the 3-stage sequential trajectory.

![Error and IoU vs Acquisition Cost](docs/figures/fig1_error_cost_pareto.png)
*Figure 1: Measurement MAE and segmentation IoU vs. mean acquisition cost proxy (log scale), compared against starter controls and 20-seed equal-budget random upgrades.*

![Selective Risk-Coverage Curves](docs/figures/fig2_risk_coverage.png)
*Figure 2: Selective conditional MAE, wrong-stop rate (`>5 pp`), and Spearman rank correlation vs. true held-out error across 12 ROIs.*

![Per-ROI Sequential Decision Traces](docs/figures/fig3_decision_traces.png)
*Figure 3: Four held-out decision paths: (1) early accept on `bse_low` (`3.5 pp`, `0.52M`), (2) rescue by cheap `se_low` (`9.2 -> 1.5 pp`, `0.63M`), (3) conflict abstention on `AsCast_Detail_Nital` saving `10.5M`, and (4) `bse_high` escalation followed by abstention.*

## Method

### 1. Image-only features and segmentation (`src/reliable_sem/features.py`, `models.py`)
Each SEM view is downsampled (`2x`, `512×512`) and represented by **32 within-image features** computed per image: multi-scale smoothed intensity (`σ = 1, 4, 10, 24`), image-wise CDF quantile maps (`q_s4, q_s10`), Difference-of-Gaussians and quantile contrast (`dog_1_10, dog_4_24, dog_4_48, q_diff_4_24`), shot-noise-corrected local standard deviation and log-texture bands (`σ = 2, 5, 12` plus ratio), gradient magnitude and gradient quantiles, disk morphological opening/closing/top-hat/gradient (`r = 5, 14`), and Laplacian-of-Gaussian (`σ = 2, 6, 14`). Multi-detector models append **5 cross-detector channels** (`bse - se` quantile, texture, and gradient differences plus spatial agreement).

Pixel probabilities are predicted by **L2-regularized logistic regression** (`alpha = 20.0` / `C = 0.05`, standardized features, **fixed Bayes threshold `0.50`**) and cleaned morphologically (`min_area = 400`, `hole_area = 800` on `1024×1024`).

**Ablation choices (3-fold LOSO, fixed vs tuned thresholds and nonlinear models)**:

| Backbone | Threshold | `bse_low` MAE / IoU | `se_low` MAE / IoU | `bse_low+se_low` MAE / IoU | `+bse_high` MAE / IoU |
|---|---|---:|---:|---:|---:|
| `logreg` (selected) | `0.50` fixed | 16.15 / 0.576 | 11.88 / 0.437 | **11.47 / 0.633** | **10.51 / 0.651** |
| `logreg` | inner 1-spec CV | 14.58 / 0.595 | 10.72 / 0.478 | 12.30 / 0.616 | 12.12 / 0.620 |
| `hgb` | `0.50` fixed | 17.14 / 0.560 | **10.16** / 0.472 | 14.84 / 0.615 | 12.95 / 0.653 |
| `logreg + hgb` | `0.50` fixed | 17.40 / 0.568 | 11.11 / 0.452 | 13.09 / 0.636 | 11.29 / **0.667** |

Fixed-`0.50` `logreg` transfers better across specimen contrast shifts than inner 1-specimen threshold tuning (`11.47` vs `12.30 pp`) and tree ensembles (`hgb` `14.84 pp`), and avoids single-view tree variance on `AsCast`.

### 2. Aleatoric + epistemic risk and sequential stopping (`uncertainty.py`, `policy.py`)
At Stage 1 (`bse_low`), predicted error risk (in percentage points) combines boundary ambiguity (`calib_band_pp = 0.5 * P(0.30 < p < 0.70) * 100`), inter-specimen ensemble spread (`epistemic_std_pp = std([f(M_specA), f(M_specB)]) * 100`), and thin-trench geometry (`trench_risk_pp = max(0, (perim/area - 0.10) * 150)`) in quadrature:

`risk_1 = sqrt(calib_band_pp^2 + epistemic_std_pp^2 + trench_risk_pp^2)`

At Stages 2 (`+se_low`) and 3 (`+bse_high`), `risk_k = sqrt(calib_band_pp^2 + epistemic_std_pp^2)` is evaluated on the fused model. Cross-detector disagreement (`det_disagree_pp = |f(bse_low) - f(se_low)| * 100`) is kept outside the Stage-2 risk score (including it degraded Stage-2 Spearman correlation from `+0.68` to `+0.24` by penalizing ROIs where fusion actually fixed `se_low` errors) and used instead as a **conflict guard** before Stage 3:

```text
bse_low ─► risk_1 <= 5.0 pp ──────────────────────────► ACCEPT (0.42–0.52M)
        │
        └─► request se_low ─► risk_2 <= 5.0 pp ────────► ACCEPT (0.63–1.05M)
                           │
                           ├─► |f_bse - f_se| > 20 pp ─► ABSTAIN (saves 10.5M)
                           │
                           └─► request bse_high ─► risk_3 <= tau ─► ACCEPT / ABSTAIN
```

## Repository structure

| Path | Role |
|---|---|
| `src/reliable_sem/{core,benchmark,download,demo}.py`, `tests/test_{core,download}.py` | Upstream starter interface, `Replay`, baselines, and tests (unmodified) |
| `src/reliable_sem/features.py` | 32 within-image features + 5 BSE/SE cross-detector channels + `.npz` feature cache |
| `src/reliable_sem/models.py` | Per-fold `MultiViewSegmenter` (`logreg`, `hgb`, `rf`, `ensemble`) and cleanup |
| `src/reliable_sem/uncertainty.py` | `FoldModelBundle`, inter-specimen sub-models, and stage risk estimator |
| `src/reliable_sem/policy.py` | `Replay`-bound sequential policies and 20-seed equal-budget random comparator |
| `scripts/run_block2_segmentation.py` | Multi-view segmentation benchmark and visual comparison sheet |
| `scripts/run_block3_stopping.py` | Full ablation, strategy comparison, risk-coverage sweeps, and `fig1..fig3` |
| `tests/test_block2.py`, `tests/test_block3.py` | Unit tests covering feature isolation, no-leakage folds, uncertainty, and `Replay` invariants |
| `docs/submission_summary.pdf` | 2-page project summary (TeX source in `docs/submission_summary.tex`) |
| `docs/figures/` | Tracked publication figures `fig1..fig3` |

## Reproduce locally

Requires Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Download and prepare the 48-image starter HCCI subset (~290 MiB via HTTP Range)
python scripts/download_data.py

# 2. Reproduce starter controls
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu

# 3. Run multi-view segmentation and sequential stopping benchmarks + figures
python scripts/run_block2_segmentation.py
python scripts/run_block3_stopping.py

# 4. Run full test suite (30 tests, 0 warnings)
pytest -q
```

Cached downsampled features are written to `results/cache/features_ds2.npz` on the first run; subsequent `run_block3_stopping.py` runs complete in ~12 seconds on CPU.

## Pre-kickoff disclosure and notes

- **Held-out `AsCast` polarity flip**: When `AsCast` is held out, both training specimens (`Q980_0h_WC`, `Q980_9h_AC`) have dark BSE carbides, so the controller abstains on polarity-inverted `AsCast` regions at `tau <= 6.5 pp` rather than issuing high-error estimates.
- **Pre-kickoff disclosure**: Before official kickoff (`2026-12-15 10:00 AM EST`), I set up the environment, reproduced the starter baselines on the 48-image subset, diagnosed the failure modes, and drafted an initial feature-segmentation prototype. During the official hackathon window (`Dec 15–17 EST`), I completed the backbone and threshold ablations, the uncertainty score, the conflict-guarded sequential policy, the 20-seed random comparator, unit tests, figures, and documentation.

## Data and code rights

Code in this repository extends [DL4EM/michack3-reliable-sem](https://github.com/DL4EM/michack3-reliable-sem) under the **MIT License** ([LICENSE](LICENSE)). The public HCCI SEM dataset is licensed under **CC BY 4.0** by its original creators:

> Bachmann, B.-I., Stiefel, M., Müller, M., & Mücklich, F. T. (2026). *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study* (v1). Zenodo. https://doi.org/10.5281/zenodo.21931379
