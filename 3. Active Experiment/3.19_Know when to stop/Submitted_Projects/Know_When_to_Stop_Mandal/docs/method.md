# How the controller makes a measurement

[Run the experiment](../README.md) · [Decision code](../sem319/policy.py) · [Rebuild the models](rebuild.md)

## Data and test design

The HCCI v1 selection contains 12 registered fields with four exposures each. Each of three specimens contributes a detail and an overview for both Nital and Vilella etches. We fit classifiers on eight centre crops from two specimens and predict on the third. We repeat this for each held specimen. The [fold inventory](../data/models.json) records the donor fields, backbone hashes and seeds.

A position is a 1,024 × 1,024 crop. The [location table](../data/locations.csv) gives its upper-left pixel in the original frame and a digest of the image bytes for each available controller action. Join results on `scan`, `panel` and `window`. The scan number identifies the quick BSE file. The [field index](../data/fields.json) maps it to the other views.

| Panel | Positions per field | Use |
|---|---:|---|
| `centre` | 1 | Original registered crop, window 0 |
| `interior` | 16 | Four positions on each axis at 1/8, 3/8, 5/8 and 7/8 of the available displacement |
| `edge` | 16 | A second grid at 0, 1/3, 2/3 and 1 of the displacement |
| `shift1` | 8 | Four additional interior crops (0–3) and four near boundaries (4–7) |
| `shift2` | 8 | Four later near-corner and four interior positions (1–8) |

The `development` row in `metrics.csv` pools `interior` and `edge`. Those grids informed the handling of model disagreement. The additional placements are distinct but can share pixels with each other and the development set. Only one specimen represents each treatment.

## Two estimates from one quick image

[Readouts](../sem319/readouts.py) convert each model's 64 × 64 score grids into area fractions. [Interpolation](../sem319/pixels.py) uses half-pixel centres and fixed rounding to reproduce the original decoder.

**DINOv3** uses a linear classifier on frozen patch features. We compute the mean sigmoid probability, the fraction at or above 0.5 and the fraction above a local Otsu split of the logits. The first point is halfway between the lowest and highest reading. Half the range measures disagreement. To assess split stability, we recompute the cutoff four times, leaving out a different quadrant each time, and apply every cutoff to the entire image.

**DINOv2** uses a logistic estimate of patch occupancy and a neighbour estimate balanced across the two donors. We compare the mean probability, the fraction of patch probabilities at or above 0.5 and the mean neighbour estimate. When both alternatives lie within 5 pp of the mean probability, we take the median. Otherwise we split the probability grid with a 128-bin Otsu threshold. The revision is the absolute change from the original probability mean. A flat map cannot support a report by itself.

## Acquisition order

Each [ledger](../sem319/observations.py) starts empty. A quick BSE costs 0.3 or 0.5 units. SE costs the same as the corresponding quick BSE. Long BSE costs 10.0. One unit represents 1,048,576 pixel-microseconds. The same charge applies whether the result is reported or held. A 0.5 cap permits just the initial image, 1.0 permits SE, and 10.5 permits either follow-up. Every method starts with its own budget.

1. **Check the quick BSE.** If the initial DINOv3 split is undefined, its radius exceeds 5 pp or a usable DINOv2 reading differs by more than 5 pp, try a fixed-regularisation classifier. Compare its soft mean and local split. If still unstable, smooth the same image at Gaussian σ = 1 and then 2 pixels as needed. On each filtered image, both quick-trained and long-trained heads must give stable splits. The quadrant spreads, cross-head difference and long-head hard-versus-local difference must each be at most 10 pp. No additional image is charged.
2. **Handle unreliable inputs.** If DINOv3 remains unstable or the occupancy map is flat, request long BSE when affordable. Prefer its local split when stable. Otherwise a usable DINOv2 map and a nondegenerate long split can support the mean of the two fixed-threshold counts if those counts agree within 5 pp. If the check fails, withhold the result. The provisional estimate uses the median of revised occupancy, long fixed count and long local split when that fallback is available.
3. **Bound a remaining disagreement.** If the two usable estimates still differ by more than 5 pp, constrain their mean to the original DINOv3 range only when the range was stable and the revised DINOv3 point stayed within 5 pp of its midpoint. Report only if every original reading and the revised DINOv3 point are within 5 pp of the result and quadrant spread is at most 10 pp. Otherwise flag it.
4. **Confirm a large occupancy revision.** When the models agree and DINOv2 moved by more than 5 pp, request quick SE. Report the revised BSE fraction only if SE agrees within 5 pp. If a necessary view exceeds the budget, withhold the estimate.
5. **Average stable readings.** In the remaining case, report their mean.

The [controller](../sem319/policy.py) sees readouts, prices and a budget. It receives no field identifiers, coordinates or annotations. The numerical diagnostic in `score_pp` depends on the branch described by `score_type`. It measures disagreement rather than a calibrated error probability.

## Outlines and scoring

The [mask code](../sem319/masks.py) ranks the two contributing BSE maps for a combined estimate. For a paid SE check, it uses the checked DINOv3 scores and DINOv2 probabilities to place exactly the revised DINOv2 pixel count. SE only affects release. Ties use row-major order. The standalone DINOv2 mask visualises patch classifications and may differ in area from its scalar estimate.

On field 708 at the centre, both old and revised outlines mark 262,656 pixels. The number of incorrectly classified pixels falls from 65,967 to 36,223. Across the centres and development grids, 30 outlines changed, 18 on held results. All 30 gained overlap. Mean intersection over union (IoU) rose from 0.81957 to 0.82535.

[Replay](../sem319/replay.py) saves orders and hashes before [scoring](../sem319/scoring.py) reads any test layers. A SHA-256 digest checks consistency with the recorded bytes. It provides no independent timestamp. Each model archive contains potential observations, including views the policy may never buy. The ledger restricts access to paid views. For a custom analysis, load a mask by its trace digest.

```python
from pathlib import Path
import numpy as np
from sem319.files import rows

folder = Path("runs/example")  # Use the directory printed by the CLI.
order = rows(folder / "trace.csv")[0]
with np.load(folder / "masks.npz", allow_pickle=False) as archive:
    mask = np.unpackbits(archive[order["mask_sha256"]]).reshape(1024, 1024)
print(mask.mean(), order["estimate"])
```

A field is correct when its issued estimate is at most 5 pp from the annotation. `wrong_reported` divides misses by issued reports. `wrong_all` divides them by all positions. Coverage is reports divided by positions. Empty denominators produce blank cells. All-position MAE retains provisional estimates. Reported-only MAE and coverage must be read together.

## Comparisons and limits

[Figure 2](figure2.md) holds the Otsu gate’s purchases fixed across both estimators on `shift2`. The two estimators see identical BSE views on every crop. The matched-cost schedules below instead change the locations of the extra scans while preserving the adaptive controller’s bill.

- [Standalone controls](../sem319/controls.py) run DINOv3 with selective long scans and DINOv2 with SE confirmation. The full verification compares 588 positions × 3 methods, plus 108 positions × 3 extra controls, giving 2,088 decisions. The extra controls are a quick-only cap, a quick mean on the SE branch and a forced long scan. They have no stored outline. Their hypothetical charges never enter the combined method's bill.
- [Matched schedules](../sem319/schedules.py) group the second shifts into 24 blocks of four fields by specimen and window. A–D denote Nital detail, Nital overview, Vilella detail and Vilella overview. Every reassignment keeps the long count and the SE counts at each price. Fixed priorities place SE first, then long BSE. Uniform allocation averages all valid assignments per block. The experiment conditions on observed spending and uses potential outcomes retrospectively.
- [Interval fitting](../sem319/uncertainty.py) uses 264 archived inner-fold measurements per held specimen. One donor trained the probes that measured the other, in both directions. The fit reconstructs donor errors from the binary layers and estimates risk with penalised logistic regression. Within each risk band, the radius is the error at sorted rank `ceil(0.9 × (n + 1))`. Groups below ten use the pooled donor sample. Repeated crops are dependent. Treat the observed 82/96 coverage as descriptive.
- [Verification](../sem319/verify.py) also recounts stored starter estimates, before-and-after masks and earlier common reports. On 65 common reports in the first shift check, MAE fell from 2.837 to 1.985 pp. The earlier order records serve as fixed comparisons. The [raw registration check](../sem319/alignment.py) tests nine landmarks without moving any crop.
