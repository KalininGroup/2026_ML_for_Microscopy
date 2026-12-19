# TEM-view: headless `acquire()` returns noise-free images that do not depend on dose

Possible evidence for TEM-view challenge 4 (physics audit), or a GitHub issue with the "hackathon" label
("Physics bug" template). This is a draft for the user to post; it has not been posted.

## What was tested
- TEM-view at the hackathon's pinned commit `54f8bba11a448ea0872020695580ede2923d27b8`, with the kit's own patch applied.
- The kit's `temview_kit.connect()` headless driver, Node v24, Windows 11.
- STEM HAADF of `sto` (5 nm field) and TEM of `au` (20 nm field, defocus -60 nm), 200 kV, `realistic=True`.

## Observation
- Two consecutive `acquire()` calls, including `acquire(steps=5)`, return bit-identical arrays.
- `dose=10` and `dose=10000` return bit-identical arrays.
- The state reports `clarity: "real"` and the metadata's footprint reports a dose, yet the data carry no shot noise.

## Cause (from reading the code)
Shot noise for TEM/STEM images is applied in `js/render2d.js` (`paint(...)`, option `noise`), the display layer.
The acquisition path returns the underlying noise-free field. Other modes add Poisson noise in the data path
(for example `holography.js`, `lorentz.js`, `tomo.js`, EDS/EELS in `sim.js`), so TEM/STEM imaging is the exception.

## Why it matters
Any dose study, detection-limit test or noise-aware analysis scripted against the twin sees no noise and no dose
dependence. Results would look better than the physics allows. Challenge 3 provides pre-simulated data at four doses,
so it may not be affected; this note concerns live acquisition only.

## Reproduce (run from the kit folder, `PYTHONUTF8=1` on Windows)
```python
import numpy as np, temview_kit as tk
tem = tk.connect()
tem.set(mode="stem", specimen="sto", kV=200, detector="haadf", fov_nm=5, dose=10, realistic=True)
a = tem.acquire().arrays["image"]; b = tem.acquire(steps=5).arrays["image"]
tem.set(dose=10000); c = tem.acquire().arrays["image"]
print(np.array_equal(a, b), np.array_equal(a, c))   # True True
```

## Suggested fix
Apply the same Poisson model used for display (`P.poisson((v / mean) * N) / N * mean`, with N set by dose and
pixel size) in the acquisition path when `clarity == "real"`, with a seedable RNG for reproducibility.

## Side note (Windows)
The kit's driver reads Node's stdout with the system code page, so `tem.info()` fails with a `UnicodeDecodeError`
(cp1252) on Windows. Setting `PYTHONUTF8=1`, or passing `encoding="utf-8"` in the kit's `subprocess.Popen`, fixes it.
