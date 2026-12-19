# Contact prediction on held-out retractions

**XGBoost reduced mean absolute error by 28.3% relative to picking the lowest force sample.** Its mean error was 5.20 samples, or 10.19 nm, and its median was 2 samples. The adaptive rule gave the highest agreement within five samples but more than doubled the number of errors over 50 samples. That tradeoff motivates the XGBoost default.

![Five model results and a force minimum baseline. XGBoost had 8 errors over 50 samples, compared with 19 for adaptive and 31 for the baseline.](../benchmarks/performance.png)

## What the scores measure

Each of the **2,398 distinct retraction traces** has 306 samples and one or two human annotations. Every annotation contains exactly one contact sample, with state 0 before it, 1 at contact and 2 afterward. Sample numbering starts at 1 in acquisition order. Of the 3,800 annotations, 2,804 belong to 1,402 twice-annotated traces. The paired marks differ by a median of 4 samples and a mean of 7.11.

We matched repeated traces by the complete force signal and verified their displacement coordinates. Each unique trace supplied one supervised training example. When two readers marked different locations, each contributed half the target probability. The models use the force sequence and sample positions. They never receive file names, pixel IDs, annotations or grid IDs as features.

Seven folds each held out one complete displacement grid, identified by rounding the 306 coordinates in nm to six decimals. These grids serve as proxies for acquisition groups. A held-out grid was absent from both supervised training and raw pretraining for that fold. Each trace contributed one held-out prediction per method. The bundled inference weights were subsequently fit on the full training set. Scoring those weights on the training curves would give an optimistic estimate.

* **Mean absolute error (MAE)** averages the distance to each human mark. Error in nm uses the measured displacement at both indices.
* **Within ±5** is the percentage of individual marks at most five samples from the predicted point. A twice-annotated trace contributes two comparisons.
* **Major miss** means more than 10 samples from every available mark on a trace. The counts over 30 and 50 use the same nearest-mark rule. Each trace counts once at each threshold.
* **Fixed** and **new** track individual traces that cross the major-miss threshold relative to XGBoost. A prediction may get substantially worse without crossing that threshold.

## Results

| Method | MAE, samples | Within ±5 | Major misses | Fixed | New | Over 50 |
|---|---:|---:|---:|---:|---:|---:|
| Force minimum | 7.247 | 70.11% | 264 | 36 | 112 | 31 |
| Smoothed minimum | 7.055 | 72.89% | 248 | 38 | 98 | 31 |
| **XGBoost** | **5.198** | **79.24%** | **188** | — | — | **8** |
| Compact CNN | 5.285 | 79.00% | 193 | 29 | 34 | 18 |
| Residual CNN | 5.264 | 79.89% | 183 | 22 | 17 | 19 |
| U-Net from scratch | 5.323 | 79.84% | 179 | 33 | 24 | 19 |
| Pretrained U-Net | 5.377 | 79.37% | 182 | 39 | 33 | 19 |
| **Adaptive ensemble** | **5.258** | **80.63%** | **184** | **18** | **14** | **19** |

The adaptive ensemble changed 694 predictions. It brought 114 marks within five samples and moved 61 outside that tolerance, a net gain of 53. All 11 new errors over 50 samples occurred on the largest grid, where 1,198 curves account for almost half of the evaluation set. XGBoost agreement within five samples ranged from 60.25% to 87.50% across grids. The pooled results above weight each annotation or trace equally according to the metric.

The [full comparison](../benchmarks/performance.csv) also includes two median ensembles and two experimental switching rules. The raw and smoothed minima use the lowest sample before and after Gaussian smoothing with a standard deviation of five samples. The median ensembles use XGBoost, the compact CNN and either the residual CNN (`trio`) or the pretrained U-Net (`pretrained_trio`). The selective rule adds neural support and force recovery checks. The event gate scores local force windows. It corrected two major misses, introduced none at that threshold and increased one error from 29 to 69 samples.

### A closer look at 16 difficult curves

The diagnostic group consists of 16 prior XGBoost failures with two human marks at most five samples apart. Selecting failures favors alternative methods. These curves cannot provide an independent estimate of performance.

| Method | MAE on 32 marks | Fixed among 16 | Fixed on other 2,382 | New on other 2,382 |
|---|---:|---:|---:|---:|
| XGBoost | 22.50 | — | — | — |
| Compact CNN | 13.38 | 9 | 20 | 34 |
| Residual CNN | 17.19 | 5 | 17 | 17 |
| U-Net from scratch | 15.25 | 7 | 26 | 24 |
| Pretrained U-Net | 11.81 | 10 | 29 | 33 |
| Adaptive ensemble | 17.06 | 5 | 13 | 14 |

Pretraining helped on these 16 but raised overall MAE and the total number of major misses relative to training the same U-Net from scratch. We retain the pretrained model as a second opinion.

## Review workload and noise

Under the standard policy, **review** selects curves where the XGBoost and pretrained U-Net predictions differ by more than 10 samples. The separate **ensemble_review** diagnostic tests whether the range of the three model picks or the range of the compact CNN and three individual U-Net picks exceeds 10 samples.

| Flag | Curves flagged | XGBoost major misses flagged | Adaptive major misses flagged | Difficult curves flagged |
|---|---:|---:|---:|---:|
| `review` (standard) | 110 (4.59%) | 47 of 188 | 41 of 184 | 10 of 16 |
| `ensemble_review` | 159 (6.63%) | 56 of 188 | 50 of 184 | 10 of 16 |

The narrower queue includes all ten difficult curves the pretrained U-Net corrected. Automatically switching to the U-Net on all 110 disagreements would fix 32 major misses and introduce 25. The flags prioritize inspection. Shared errors can still occur when models agree. We have no measured accuracy for a human-assisted workflow.

### How much work can pass through automatically?

We split the held-out adaptive predictions into three mutually exclusive groups using only model outputs. The width is the distance in samples between the 10th and 90th percentile boundaries decoded from XGBoost scores. It is uncalibrated.

| Group | Curves | Marks within ±5 | Major errors | Over 50 samples |
|---|---:|---:|---:|---:|
| XGBoost and U-Net differ by more than 10 | 110 | 72 / 182 (39.56%) | 41 (37.27%) | 3 |
| Gap at most 10, width above 10 | 885 | 914 / 1,352 (67.60%) | 133 (15.03%) | 15 |
| Gap and width both at most 10 | 1,403 | 2,078 / 2,266 (91.70%) | 10 (0.71%) | 1 |

The standard queue includes only the first group. Its major-error rate was about six times the rate among the other two groups combined (143 of 2,288, or 6.25%). It identified 22.28% of all major adaptive errors and 3 of 19 errors above 50 samples.

The [strict policy](../README.md#route-ambiguous-curves-to-a-person) sets `review` to true for the first two groups. It routed 995 curves to review, capturing 174 of 184 major errors (94.57%) and 18 of 19 errors above 50 samples. The remaining 1,403 curves (58.51%) qualified for automatic processing. Since all adaptive switches require a width above ten, this group uses unchanged XGBoost picks.

The number eligible for automation on grids 1 through 7 was 198/200, 684/1,198, 100/200, 2/200, 138/200, 147/200 and 134/200 respectively. This is an exploratory analysis on the same seven grids. Check the rule against fresh, independently labeled acquisitions before relying on these rates.

### Noise sensitivity

In five matched trials, we added independent zero-mean Gaussian noise with a standard deviation of 0.05 nN to each sample. A prediction moved by more than five samples in 0.71% of XGBoost cases, 0.51% of pretrained U-Net cases and 0.88% of adaptive cases, averaged across trials. Requiring all five noisy adaptive picks to remain within five samples of the clean adaptive pick prevented five new major misses but lost five fixes. Stability under this perturbation is a sensitivity measure. It does not establish correctness or cover every instrument noise pattern.

## Training record

XGBoost used 80 boosting rounds with seed 42. The compact CNN trained for 18 epochs and the residual CNN for 20 epochs, each with seed 100. The paired U-Net experiment trained two variants with three seeds (801, 802, 803), seven held-out grids and one full-data refit per seed and variant. This produced 48 fits, including the six full-data fits.

For self-supervision, seven scans provided 1,835,008 raw traces. Removing 2,398 supervised pixels left **1,832,610 eligible unlabeled traces** for each full-data pretrained fit. Each fold also excluded its entire held-out scan. No AI-generated contact positions entered training. Each full-data pretraining pass took 14,318 batches of up to 128 traces, masking six spans of 8–24 samples per trace. The model reconstructed the missing signal relative to linear interpolation. A fresh prediction head then trained with the transferred network for 20 supervised epochs, using augmentation, smoothed contact targets and a penalty for distant predictions. The reference variant trained for the same 20 epochs from scratch.

![Full-data training losses for the masked reconstruction and supervised tasks. The shaded range shows the spread across three seeds.](../benchmarks/training.png)

These plots show training objectives for the full-data refits. The shaded areas show only variation among seeds. Held-out agreement comes from the separate fold models in the results table.

## Reproducing the figures

Run the following commands in the repository root. The original plots used Matplotlib 3.10.3.

```bash
python -m pip install ".[figures]"
python benchmarks/plot.py
```

The plotting script reads only the aggregate tables. The benchmark exports omit the raw curves, individual predictions and annotations. Repeating the original fits and independently recalculating accuracy requires the original data.

| Table | Contents |
|---|---|
| [performance.csv](../benchmarks/performance.csv) | Overall, seven grids, diagnostic 16 and remaining curves. The `within` columns are fractions. The `over` columns count traces except where marked `labels`. |
| [review.csv](../benchmarks/review.csv) | Review counts and potential switches. `server_flag` corresponds to `ensemble_review`, and `xgb_vs_pretrained` to standard `review`. |
| [adaptive_review.csv](../benchmarks/adaptive_review.csv) | Adaptive outcomes for each filter. `wide_only` is the group with width above 10 and gap at most 10. Within-five counts use annotations. Other error counts use curves. |
| [noise.csv](../benchmarks/noise.csv) | Trial 0 is clean. Trials 1–5 use the same random draws across methods. Movement fractions compare each method with its own clean output. |
| [training.csv](../benchmarks/training.csv) | Full-data U-Net losses over three seeds. Each pretraining entry averages up to 100 consecutive steps. Fine-tuning entries are epoch averages. |
| [baseline_training.csv](../benchmarks/baseline_training.csv) | Full-data training logs for XGBoost, compact CNN and residual CNN. Losses have different objectives, so compare changes within each model. |

## Scope

These scores reflect repeated experimentation on the same seven grids. A new acquisition is needed to evaluate the selected pipeline independently. Every benchmark trace has an annotated contact, so the study cannot estimate false alarms on contact-free curves. Approach curves, other sampling schemes and real-time control remain unvalidated.
