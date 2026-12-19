# Finding 08 · HAADF and ADF exports lose the intensity scale between frames

**Team** TEAM ONE

**TEM-view commit** `54f8bba11a448ea0872020695580ede2923d27b8`

**Discovery** [Fable 5.2, H3, tool record 31](../../results/native/fable.json). [Independent review](../../results/native/reviews/fable-31.json) used helium bubbles in silicon as an internal thickness reference.

## Reproduce

Run `python repro.py`. The minimal comparison below prints the matrix level and relative depression inside the bubbles. The full script checks three smoothing widths and both high-angle and annular dark-field detectors.

```python
import numpy as np
from scipy.ndimage import gaussian_filter
import temview_kit as tk
t = tk.connect()
for nm in (4, 16):
    t.set(mode="stem", specimen="hesi", kV=200, corrector=True,
          detector="haadf", convergence_mrad=22, fov_nm=8,
          thickness_nm=nm, realistic=False, dose=400, defocus_nm=0)
    im = t.acquire().arrays["image"]
    lo, hi = np.percentile(gaussian_filter(im, 6), [2, 98])
    print(nm, hi, 1-lo/hi)
```

## What should happen

For approximately incoherent thin-specimen scattering, the matrix signal is proportional to the path length $t$. A cavity removes a fixed depth $d$, so its relative dip is approximately $d/t$. Both measurements use the same material, detector, grid, dose and focus. This comparison avoids an assumed universal atomic-number exponent and does not require the absolute detector gain.

| Detector | Matrix level at 4 → 16 nm (a.u.) | Relative dip at 4 → 16 nm | Ratio from dip | Ratio from matrix |
|---|---:|---:|---:|---:|
| HAADF | 0.10838 → 0.10871 | 0.4717 → 0.1142 | 4.13 | 1.003 |
| ADF | 0.10835 → 0.10868 | 0.5245 → 0.1317 | 3.98 | 1.003 |

![Internal and external thickness scales](figure.png)

Each image is 224 × 224 pixels with 0.357 Å pitch. After smoothing at 4, 6 or 8 pixels, the 98th percentile estimates the matrix and the second percentile samples the dim regions. [All six comparisons](data.json) retain a roughly fourfold internal thickness response while the matrix stays within 5% of its initial value. The [Valency paper on quantitative HAADF](https://doi.org/10.1016/j.ultramic.2009.05.010) motivated quantitative intensity comparisons. The cavity model is a separate control. The original cross-material power-law estimate is too assumption-dependent to use as evidence.

## How much it matters

The export is labelled in arbitrary units. The problem is the missing conversion between frames, not a claim that arbitrary units must be absolute electron counts. A student comparing mean brightness across a thickness series would miss a fourfold difference visible through an internal reference. Within-frame contrast is still useful.

## Suggested fix

`js/sim.js:399–403` divides each scattering-power map by its own frame maximum before mixing and convolution. `js/export.js:18–20` exports the resulting image without these divisors. The original, unscaled mixture cannot generally be recovered from one mixed array. [Sonnet's candidate](../../results/native/locks/fable-31/sonnet.patch) replaces the maxima with two fixed gains and passed the independent reviewer and regression suite.

The [separate submission patch](../../patches/08-haadf-normalization.patch) fixes the reference gains to the model's single-Si weights $14^{1.2}$ and $14^{1.7}$. This makes the reference explicit. In the 6 px test the matrix ratios become 3.26 (HAADF) and 3.99 (ADF), consistent within the declared log tolerance of 0.3. The model still includes sublinear column weighting and thermal effects. These are comparable relative units for fixed settings, not calibrated counts. Test with `python repro.py --check-fix`.
