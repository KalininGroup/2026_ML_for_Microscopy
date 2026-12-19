# How far off is this displacement?

**Use the forecast to choose what to check. Keep a person in the loop.** In one Sm-BFO composition, 38 of the 85 U-Net measurements with a predicted upper radius of 10 pm or less failed the acceptance rule. Across the whole library, 100 of 740 failed. A wrong site identity counts as failure even if its vector happens to be close.

[Open the offline map](Map.html) · [Executed notebook](Uncertainty.ipynb) · [Frozen protocol](Protocol.md) · [Literature and competing designs](Evidence.md) · [Reproduce the study](Reproduce.md)

Open the downloaded HTML file locally. Choose **sm_10_0** or **sm_10_1**, select **Below tolerance** and then **Reveal reference**. Compare these with **sm_0_1** and the SrTiO₃ frames. The view uses precomputed predictions. The separate [local command](Reproduce.md) accepts an unlabelled scan. No image upload is required.

![Prediction error and radius coverage on five Sm-BFO compositions and two references from one SrTiO3 acquisition](Coverage.png)

## What we predicted

Take the position of a central column minus the mean of four corners. We predicted how far this filtered vector would lie from a fitted reference, in picometres. An error forecast of 6 pm and an observed discrepancy of 9 pm give an absolute forecast error of 3 pm. This is different from measuring an atom to 3 pm accuracy.

The model sees the raw pixels, the pixel scale and a fixed detector's outputs before and after smoothing. It compares each filtered position with a local intensity centroid in the original image, then accounts for whether those differences reinforce or cancel. It computes features for all linked candidates. References nominate the centres used in the audit. The estimator has no chemical labels. Its radius is an empirical upper bound on a nonnegative vector error, with a 90% coverage target.

## Where the prediction worked

We reused 13 windows in five composition groups from one Sm-BFO library. Each group in turn stayed out of training and calibration. Of 5,615 complete reference cells, 4,979 had a linked U-Net proposal and 4,662 retained all identities. We kept incorrect sets in the primary assessment. Of the 4,979 linked proposals, 2,476 met the full rule. The table averages the five composition results equally. Rows refer to the same linked U-Net pool.

| Forecast | Mean absolute forecast error (pm) | Coverage | Mean upper radius (pm) | Usable when keeping half |
|---|---:|---:|---:|---:|
| Training median | 7.72 | 90.5% | 25.49 | 52.7% |
| Detector features alone | 7.12 | 90.7% | 29.36 | 52.5% |
| Direct quantile model | 6.62 | 88.6% | 25.01 | 53.7% |
| Direct centroid discrepancy | 5.50 | 89.0% | 24.36 | 61.9% |
| Pixel features shuffled within field | 5.83 | 90.4% | 24.28 | 51.2% |
| Without signed propagation | 4.66 | 90.8% | 21.73 | 59.8% |
| Full model | **4.37** | 89.8% | 20.70 | **62.8%** |

The full forecast reduced MAE by 20.4% relative to the strongest of eight prespecified controls, direct centroid disagreement. The reduction held in all five groups. Excluding the coarser field from training and scoring gave 4.50 versus 5.75 pm. The unsigned ablation came closer to the full forecast and achieved better 90th-quantile loss (1.19 versus 1.28 pm). Keeping half the proposals per field, the full model gained 9.57 percentage points over the previous fixed rule and only 0.91 over direct centroid disagreement. The gain over this last comparator was 25 additional usable measurements in 2,494 slots when pooled. Do not equate the forecast gain with a comparable gain in useful work.

**The calibration and generality criteria failed.** Coverage varied from 79.6% to 98.4% across the five groups against an 85–95% requirement for each. The simple intensity centroid itself was closer to the supplied fit in every composition by median displacement error. The model may be learning to reproduce the fit. On 2,318 linked starter proposals, direct centroid discrepancy beat the full predictor, 3.90 versus 4.29 pm. The starter made no linked proposals on the coarse field. The different detector pools preclude a head-to-head detector ranking.

We also checked whether disagreement had a direction shared across a window. On exact raw U-Net sets, the median fraction of squared error attributable to the window's mean error vector was 55.3%. The filtered median was 46.2%. A common translation cancels in this measurement. We have no evidence identifying the owner of the remaining offset.

[U-Net results](results/unet.json) · [Starter results](results/starter.json) · [Signed offsets by window](results/offset.csv) · [Per-query forecasts](results/unet.csv)

## What broke on another material

We tested five individual frames from a separate 25-frame SrTiO₃ scan stack. The other frames formed two disjoint averages. Predictions for all test frames were saved and hashed before we fitted the references. The 501 common cells, observed repeatedly, constitute **one acquisition**. There are no independent physical labels. These numbers describe repeatability only.

| U-Net result on 2,500 linked queries | Reference A | Reference B |
|---|---:|---:|
| Forecast MAE, full model | 4.08 pm | 4.08 pm |
| Forecast MAE, measured vector length alone | 1.92 pm | 1.94 pm |
| Coverage of the 90% radius | 61.64% | 62.40% |
| Usable raw measurements out of 2,505 opportunities | 1,639 | 1,650 |
| Usable filtered measurements out of 2,505 opportunities | 1,691 | 1,699 |

Two checks disqualify a positive transfer claim. First, the 90th percentile of disagreement between reference vectors was 5.55 pm, above our fixed 5 pm ceiling. Second, 90% of the reference A displacements were at most 5.27 pm. This near-zero case favors predicting error by vector length alone. The older model underestimated errors here. We have kept the original thresholds. The starter had only 50 linked proposals with A and 49 with B. No specimen-level guarantee follows.

[Recorded inputs](Lock.json) · [Prediction hashes](transfer/sealed.json) · [Reference checks](transfer/reference.json) · [Both detectors and per-frame results](transfer/summary.json)

## Scope and credit

This extends the earlier [challenge benchmark](../benchmark/README.md) and [five-site study](../cells/README.md). Their limitations and original scores stand. The model does not replace the challenge image scorer. Valency MCP aided literature discovery. See the [review record](Evidence.md).

The map adapts [Ghosh et al., Sm-BFO](https://doi.org/10.5281/zenodo.4555979) and [Rama Vasudevan and Gerd Duscher, Pycroscopy supplementary data](https://doi.org/10.5281/zenodo.8190744) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include cropped or contrast-scaled frames, alignment, derived positions, fitted vectors and overlays. See [detector, challenge and data credits](../identity/Data.md). Original model weights and raw stacks are excluded.