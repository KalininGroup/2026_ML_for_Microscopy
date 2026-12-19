# The Ronchigram export omits the active aperture and angular scale

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

The alignment aperture is independent of the STEM convergence command. Please export its semi-angle and angular pixel scale so measurements from this view can be interpreted.

## Reproduce

```python
import numpy as np
import temview_kit as tk
tem = tk.connect()
images = []
for angle in (12, 36):
    tem.set(mode="ronch", specimen="si", kV=200, defocus_nm=-130,
            corrector=False, realistic=False, convergence_mrad=angle)
    shot = tem.acquire()
    print(tem.state()["convergence_mrad"], shot.meta["state"]["alpha"], shot.meta["calibration"])
    images.append(shot.arrays["pattern"].copy())
print(np.array_equal(*images))  # True
```

[Full analysis](../findings/06-ronchigram-aperture/REPORT.md) · [Standalone check](../findings/06-ronchigram-aperture/repro.py) · [Proposed patch](../patches/06-ronchigram-aperture.patch)
