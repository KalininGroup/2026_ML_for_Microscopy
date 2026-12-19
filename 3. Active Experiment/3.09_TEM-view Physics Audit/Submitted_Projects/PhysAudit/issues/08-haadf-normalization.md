# HAADF and ADF exports lose the intensity scale between frames

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

The matrix level changes by 0.3% when a silicon specimen becomes four times thicker. Normalizing the scattering maps independently for each frame removes the common intensity scale.

## Reproduce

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

[Full analysis](../findings/08-haadf-normalization/REPORT.md) · [Standalone check](../findings/08-haadf-normalization/repro.py) · [Proposed patch](../patches/08-haadf-normalization.patch)
