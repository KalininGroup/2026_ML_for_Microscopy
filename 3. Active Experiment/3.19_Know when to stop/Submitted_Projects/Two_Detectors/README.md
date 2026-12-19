# Two cheap detectors beat one slow one: knowing when to stop in SEM carbide measurement

**Microscopy Hackathon 3, challenge 3.19: Know when to stop.**
Sakibul Islam Sazzad, University of Central Florida (solo, student team).

The task: measure the eutectic-carbide area fraction of high-chromium cast iron from SEM. Then decide
whether to **accept** the number, **request another view** (low/high dwell, BSE/SE), or **abstain**.
Data: the starter's public subset of the HCCI dataset, 12 registered regions from 3 specimens.
Evaluation: the starter's own protocol. One specimen is held out at a time, and the cost proxy is
dwell µs × pixels with every requested view charged.

## Findings

1. **A texture-aware segmenter beats every starter control.** A gradient-boosted pixel classifier on
   multiscale texture features reaches **13.2 pp** mean absolute error from low-dwell BSE alone. The
   starter's best low-dwell control reaches 15.7 (Otsu) or 20.1 (fitted threshold), and the
   no-image training mean reaches 14.3. The reference masks were made with WEKA-style trainable
   segmentation, so features of the same family are a natural match.
2. **A second detector helps; more dwell does not.** Adding low-dwell SE costs as much as the
   low-dwell BSE frame itself and lowers the error to **12.9 pp**. High-dwell BSE costs 20–33× more
   and makes it worse (14.5 pp). So does upgrading random regions to high dwell (15.0 ± 0.5 pp over
   20 seeds), and so does recording all four views (13.5 pp at 26× the cost of the two low-dwell views). On these data, extra
   electrons do not resolve what limits the measurement, which is whether the specimen looks like
   the training specimens.
3. **Detector disagreement is a usable risk signal.** The gap between the BSE-only and the SE-only
   estimate predicts the error of the joint estimate on the training folds (Spearman ρ = 0.48,
   p = 0.017, 24 cross-fitted regions). It still points the same way on the held-out specimens
   (ρ = 0.33, 12 regions).
4. **The stopping policy works where its training data are representative, and fails visibly where
   they are not.** On the two quenched specimens it accepts 5 of 8 regions with 0.3–7.2 pp errors
   and abstains on the three regions with 14–18 pp errors. On the as-cast specimen it accepts a region it
   should not: one huge carbide fills most of the frame, the model has never seen anything like it,
   and it predicts 0 %.

## Results (specimen held out; ROIs averaged within a specimen, then over specimens)

| Method | Views paid | Fraction MAE (pp) | Coverage | MAE of accepted (pp) | Mean cost |
|---|---|---:|---:|---:|---:|
| Starter: training mean | BSE low | 14.26 | 1.00 | 14.26 | 0.42 M |
| Starter: always low (Otsu / fitted) | BSE low | 15.67 / 20.06 | 1.00 | | 0.42 M |
| Starter: always high (Otsu / fitted) | BSE low + high | 14.41 / 20.97 | 1.00 | | 10.9 M |
| Starter: quality gate + abstain (Otsu / fitted) | mixed | | 0.33 / 0.08 | 35.3 / 50.9 | 5.7 M |
| **Ours: BSE low** | BSE low | **13.23** | 1.00 | 13.23 | 0.42 M |
| **Ours: BSE low + SE low** | 2 low | **12.92** | 1.00 | 12.92 | 0.84 M |
| Ours: + BSE high | 3 | 14.49 | 1.00 | 14.49 | 11.3 M |
| Ours: all four views | 4 | 13.48 | 1.00 | 13.48 | 21.8 M |
| Ours: random BSE-high upgrade (20 seeds) | mixed | 15.02 ± 0.49 | 1.00 | | 5.7 M |
| **Ours: agreement policy (abstain)** | adaptive | | **0.67** | **11.71** | 7.8 M |
| Post-hoc: + plausibility gate | adaptive | | 0.58 | 6.53 | 7.8 M |

Per held-out specimen, the two-detector model's MAE is 27.2 (as-cast), 7.5 and 4.1 pp. The as-cast
specimen dominates the average.

The plausibility gate abstains when an estimate falls outside 0.5–1.5× the carbide-fraction range of
the training regions. It was **added after seeing the as-cast failure**, so it is reported
separately and is not part of the pre-declared method.

## The method

**Segmentation (`s01_predict.py`).** Each image is normalized by its own 1st/99th percentiles and
binned to 512 px. The features are Gaussian, local standard deviation, gradient magnitude and
Laplacian at σ = 1–32 px, plus the local mean of high-frequency texture at 4–64 px, for 29 features
per view. They are averaged onto a 256 px grid. A `HistGradientBoostingClassifier` is trained per
view combination on 12,000 pixels per training region. Its probability map is smoothed (σ = 2) and
thresholded at 0.5, and the carbide fraction is the area above threshold.

Predictions are **cross-fitted twice**:
- outer: the held-out specimen;
- inner: the two training specimens predict each other.

The policy is therefore tuned only on honest out-of-specimen errors. No held-out mask touches
training, thresholds or the policy.

**Policy (`s02_policy.py`).**
1. Low-dwell BSE is always acquired.
2. Low-dwell SE is requested next. If the BSE-only and SE-only estimates agree within τ, the joint
   estimate is accepted.
3. If they disagree, the policy either abstains, or requests high-dwell BSE and accepts only if the
   new estimate agrees with step 2 within τ.

The branch and τ are chosen per outer fold, on the inner folds, by a rule fixed in advance: the
lowest accepted-region MAE among settings that report at least half the regions. Chosen settings:
as-cast held out → abstain, τ = 0.29; Q980 0 h → upgrade, τ = 0.02; Q980 9 h → upgrade, τ = 0.04.

## Figures

- `figures/fig1_examples.png`: three held-out regions (BSE, SE, reference mask, predicted probability).
- `figures/fig2_error_vs_cost.png`: MAE against the cost proxy, for this work and the starter controls.
- `figures/fig3_coverage_tradeoff.png`: coverage against accepted error over the whole τ sweep. The
  sweep is for display only; the operating point comes from the training folds.
- `figures/fig4_disagreement.png`: detector disagreement against error.

## Limits

- 12 regions from 3 specimens is a very small test. One region (as-cast, detail, Nital) moves the
  mean by 5 pp.
- The 5 pp tolerance is the starter's, and most regions miss it with any method here.
- The cost is the starter's proxy, not instrument time or dose.
- The reference masks are approximate expert-corrected annotations.

## Run it

```bash
git clone https://github.com/DL4EM/michack3-reliable-sem.git
cd michack3-reliable-sem && pip install -e . && python scripts/download_data.py   # 48-image subset
cd .. && git clone <this repo> && cd mic3-know-when-to-stop
ln -s ../michack3-reliable-sem/data/processed data/processed
pip install -r requirements.txt
OMP_NUM_THREADS=1 python run_all.py      # ~6 min on 2 CPU cores
```

`know_when_to_stop.ipynb` shows the results and the decision trace. `results/starter_*_summary.json`
are the starter's own baseline runs, kept for the comparison.

## Files

| File | What it does |
|---|---|
| `s01_predict.py` | features, the doubly cross-fitted classifier, per-region estimates, held-out maps |
| `s02_policy.py` | the stopping policy, the controls (fixed views, training mean, 20 random-upgrade seeds), all metrics |
| `s03_figures.py` | the four figures |
| `run_all.py` | everything, in order |

## Data and credit

- Data: HCCI SEM dataset, Bachmann, Stiefel, Müller and Mücklich, Zenodo
  [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0. It is not
  redistributed here; the starter's downloader fetches it.
- The selection, crop and cost rule are from the challenge starter (DL4EM/michack3-reliable-sem, MIT).
- My code is MIT.

All work was done during the official hackathon window (December 15–17, 2026).
