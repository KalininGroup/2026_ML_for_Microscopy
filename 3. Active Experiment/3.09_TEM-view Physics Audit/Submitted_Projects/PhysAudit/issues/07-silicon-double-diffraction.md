# Silicon diffraction misses the 002 intensity from multiple scattering

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

At 200 kV through 20 nm of Si [110], the 002/111 ratio is 0.000143. Independent Bloch waves and abTEM predict 0.209 and 0.231. A limited axial silicon propagation patch recovers 0.213.

## Reproduce

```python
import numpy as np
import temview_kit as tk
t = tk.connect()
t.set(mode="diff", specimen="si", kV=200, thickness_nm=20,
      camera_length_mm=1000, realistic=False)
t.set(zone_axis=[1, 1, 0])
s = t.acquire()
p = s.arrays["pattern"]
d = 1 / (5.431 * s.meta["calibration"]["k_per_px_invA"])
print(t.state()["specimen_name"], "002 offset in pixels", 2*d)
print("002 and 111 maxima", p[125:131,178:185].max(), p[87:94,151:158].max())
```

[Full analysis](../findings/07-silicon-double-diffraction/REPORT.md) · [Standalone check](../findings/07-silicon-double-diffraction/repro.py) · [Proposed patch](../patches/07-silicon-double-diffraction.patch)
