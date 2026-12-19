# Same measurements, four reference choices

[Change the reference offline](Compare.html) · [Executed notebook](Reference%20swap.ipynb) · [Protocol](Protocol.md) · [Review record](Design-review.json)

The most useful question to ask about a 90% radius is **which reference was used to check it?** We held the raw images, detector outputs, selected cells and predictions fixed. We changed the vector that counted as the answer. In the same acquisition the coverage changed by more than 50 percentage points.

| Reference for the same 2,465 queries | Inside the radius | Coverage | Forecast MAE | Vector length alone | Centroid difference alone |
|---|---:|---:|---:|---:|---:|
| Gaussian fit to the input frame | 2,465 | 100.0% | 1.87 pm | 4.89 pm | 0.98 pm |
| Ten separate frames, average A | 1,520 | 61.7% | 4.07 pm | 1.92 pm | 5.30 pm |
| Ten other frames, average B | 1,536 | 62.3% | 4.07 pm | 1.94 pm | 5.27 pm |
| Gaussian fit to the next test frame, wrapping round | 1,155 | 46.9% | 5.84 pm | 4.46 pm | 7.18 pm |

[Compare all 12 forecasts](results/arms.csv) · [Five frames](results/frames.csv) · [Individual measurements](results/paired.csv) · [Locked design](Protocol.md) · [Earlier experiment](../uncertainty/README.md)

## A reversal in which forecast wins

On all five test frames the full model beat vector length for both absolute forecast error and upper quantile loss against a fit to that same frame. Against the separate averages, the simple length rule had lower mean absolute error. The averages were close to zero. The choice of scoring target can reverse the practical recommendation without changing the material. The local centroid disagreement was better still on the same-frame target. Both estimates use the same pixels as that fit.

The experiment supports a contribution from the reference choice. It cannot separate every source of error or establish physical accuracy. Perfect coverage here is **overcoverage** by our criterion. All five frames missed the 85–95% band. Counting every unavailable query as a miss leaves 2,465/2,505 or 98.4% on the same-frame test. The original references failed a precision check before this analysis. Their disagreement at the 90th percentile was 5.55 pm against a 5 pm ceiling.

## Why the scores diverge

For a fixed detector vector v, single-frame fit s and separate average fit a, the mean squared discrepancy against A was 90.73 pm². It splits into 16.40 pm² for v against s, 69.40 pm² for s against a and a signed cross term of +4.93 pm². This is a geometric identity. It does not allocate causal blame or show that the fits are unbiased.

We tested a possible remedy. Widening the radius by the observed difference between two measured vectors increased mean width from 9.55 to 20.23 pm. Against average A, coverage rose from 61.7% to 97.6%. At the same average width, uniform widening gave a **lower** quantile loss, 1.20 vs 1.23 pm. B agreed on the ordering. The extra measurement did not justify this correction. Matching here uses known unit identities, another barrier to deployment.

## Scope and reproducibility

One SrTiO₃ stack, five single-frame tests, two ten-frame averages. From 501 reference cells and 2,505 possible queries, 2,500 had common centre matches and all five individual fitted peaks in the first pass. We required exact original identities and complete data across all five views, retaining 493 cells. Neighbours share columns and the frames share one acquisition. This is post hoc work on an opened data source. No independent specimen-level inference follows.

Run `python -I -B check.py` here for the standard-library arithmetic check. For the full replay follow [the earlier data conversion instructions](../uncertainty/Reproduce.md) for stack.npy. Use NumPy 2.5.1 and SciPy 1.18.0 with Python 3.12. Run `python -I -B audit.py path/to/stack.npy fresh-results`. The two local executions produced five byte-identical result files. The [hash record](Lock.json) is a local audit trail. The script reuses the saved registration and sealed U-Net proposals. It refits individual Gaussian peaks without seeding positions from references.

[Valency searches](Searches.json) surfaced [work on non-rigid registration](https://arxiv.org/abs/1901.01709). We kept the preceding translation-only approach to avoid changing two things at once. Residual scan distortion is a limitation. Credit to [Vasudevan and Duscher](https://zenodo.org/records/8190744) for the frame stack, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis adds fits, links and numerical comparisons. [Earlier sources and licences](../identity/Data.md).

The reference swap and the cyclic control came out of design review. The loss comparison was added there too, since any wide radius can cover shared pixel noise.