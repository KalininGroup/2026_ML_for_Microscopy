# fake sample so the app can be tried before the real data is in place
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(1)
out = Path("data/demo")
out.mkdir(parents=True, exist_ok=True)

y, x = np.mgrid[:256, :256]
height = 8 * gaussian_filter(rng.standard_normal((256, 256)), 8) * 8
height += 6 * np.exp(-((x - 180) ** 2 + (y - 70) ** 2) / 300)
phase = ((x - 70) ** 2 + (y - 170) ** 2 < 900) * 0.4 + 1.0
gy, gx = np.gradient(height)

for name, slope in [("q1", gx), ("q2", gy), ("q3", -gx), ("q4", -gy)]:
    np.save(out / f"{name}.npy", phase * (1 + 0.4 * slope) + rng.normal(0, 0.03, x.shape))
np.save(out / "topo.npy", height)
np.save(out / "eds_Zn.npy", phase + rng.normal(0, 0.1, x.shape))
print("demo data written to", out)
