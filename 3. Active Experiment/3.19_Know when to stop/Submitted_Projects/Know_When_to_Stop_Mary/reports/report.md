# Know when to stop: report (DRAFT OUTLINE)

> Outline only. Numbers below come from the reported Colab run (Step 6) and
> must be checked against `summary.json` / `decision_trace.csv` before submitting.

## 1. Task and data
- Eutectic-carbide area fraction, high-Cr cast iron, 48-image public subset
  (3 specimens x 4 regions x 4 views), Zenodo DOI 10.5281/zenodo.21931379 (CC BY 4.0).
- **Data attribution (CC BY 4.0):** B.-I. Bachmann, M. Stiefel, M. Müller, F. T. Mücklich,
  *HCCI SEM dataset v1*, Zenodo, 14 August 2026, https://doi.org/10.5281/zenodo.21931379,
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  **Changes:** we use the challenge's 48-image subset (`data/selection.csv`), cropped to
  1024 x 1024 registered regions, with binary eutectic-carbide masks derived from the
  original multi-class annotations by the starter download script. Our trained models are
  derived from these data.
- Protocol: 3 specimen-held-out folds, tolerance 5 pp, equal-weight macro over specimens,
  official `Replay` cost and `summarize`.

## 2. Method
- Detector: U-Net (GroupNorm, base 16), 5-seed ensembles, separate BSE and SE models
  (settings: `src/stop_policy/config.py`).
- Policy: `bse_low` -> `se_low` -> answer = mean; accept if |BSE - SE| <= 5 pp, else abstain.
- Why this signal: on inner records (training specimens only) disagreement correlated
  0.77 with error; ensemble spread did not (test: 0.04).

## 3. Results (official summarize)
| policy | MAE (pp) | IoU | coverage | wrong stop / accepted | wrong stop / all | cost |
|---|---|---|---|---|---|---|
| training_mean | 14.26 | n/a | 100% | | | |
| always_low | | | 100% | | | |
| always_high | | | 100% | | | 10,905,190 |
| random upgrades, 25% budget (20 seeds) | | | 100% | | | |
| random upgrades, 50% budget (20 seeds) | 7.14 (6.65-7.53) | | 100% | | | 5,662,310 |
| random upgrades, 75% budget (20 seeds) | | | 100% | | | |
| random upgrades, 100% budget (= always_high) | | | 100% | | | 10,905,190 |
| starter quality gate (starter threshold model; starter run) | 22.35 | | 100% | | | |
| starter quality gate + abstain (starter threshold model; starter run) | 50.90 | | 8% | | | |
| ours_accept_all | 6.26 | | 100% | 58% | 58% | 838,861 |
| **ours_T5** | **4.40** | | **50%** | **33%** | **25%** | 838,861 |

IoU for our policy = mean of the bse_low-mask and se_low-mask IoU (the answer averages two
fractions, so no single mask produces it). Empty cells: fill from the final notebook run.

Coverage curve: T3 25%/3.81, T5 50%/4.40, T8 58%/4.66, T10 75%/4.77, T15 83%/5.53.

Per specimen (T5): AsCast 25% / 2.58; Q980_0h_WC 75% / 7.23; Q980_9h_AC 50% / 3.37.

Figure: `figures/error_cost_coverage.png`. Decision trace: `decision_trace.csv`.

## 4. Examples: when the extra view helped, and confident errors
Selected automatically by `stop_policy.policy.pick_examples` from the decision trace
(figures: `figures/example_*.png`; fill in from the notebook's Step 4 / Step 5 output).
- **se_low helped** (averaged answer at least 2 pp better than bse_low alone):
- **Error caught** (bse_low off by > 5 pp, policy abstained):
- **Confident wrong stop** (accepted, but off by > 5 pp):
- **Needless abstain** (abstained, but within 5 pp):

## 5. Diagnosis
- Retained austenite (only in Q980_0h_WC) is predicted as carbide, so BSE and SE agree
  and are both wrong: all 3 wrong stops come from that specimen.
- Boundary convention (dark rims) causes smaller systematic errors.

## 6. Limitations (state honestly)
- The request step is fixed, not adaptive; high-dwell views are never used.
- Disagreement is a ranking signal, not a calibrated uncertainty.
- An error shared by both detectors (shared bias) is not detected.
- The training recipe (Step 1.5) was designed after seeing the earlier Step 1.4 test results.
- Inner checks used 3-member ensembles; final models use 5.
- Only 12 test regions: all percentages are coarse.

## 7. Reproduce
Trained models (30 `.pt` files):
https://drive.google.com/drive/folders/1FaXHWOjQNshxBOOP4Cke7H3b8Ph-KHZa?usp=sharing
Put them in the work folder (Colab: `MyDrive/michack_models_v2`; local: `results/stop_policy/`;
or set the `STOP_POLICY_DIR` environment variable). Missing models are trained automatically.

```
uv pip install -r requirements.txt -r requirements-extra.txt
python scripts/train_ensembles.py      # loads saved models, trains missing ones
python scripts/make_inner_records.py   # inner records + summary
python scripts/run_policy.py           # policy, controls, trace, plot
```
or run `notebooks/02_know_when_to_stop.ipynb` top to bottom.
