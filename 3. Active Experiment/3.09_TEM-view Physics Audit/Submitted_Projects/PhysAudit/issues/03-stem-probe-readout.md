# The STEM probe export omits the effective source width without labelling the distinction

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

The coherent probe should be identified explicitly. Its FWHM stays at 0.522 Å while silicon image SD falls by 40%.

## Reproduce

```python
import numpy as np
import temview_kit as tk
t = tk.connect()
t.use_preset("generic200")
t.set(mode="stem")
t.set(specimen="si", kV=200, convergence_mrad=25, corrector=True,
      defocus_nm=0, detector="haadf", realistic=False)
t.aberrations(Cs_um=5)
shots = []
for s in [.05, 3]:
    t.set_profile(dict(t.profile(), sourceSize=s))
    shots.append(t.acquire().arrays)
print(np.array_equal(*(a["probe"] for a in shots)))  # True
print([a["image"].std() for a in shots])  # about 0.084 and 0.050
```

## Measurement impact

Using this array as the effective point-spread function understates the model width by 0.35 Å at 0.7 Å source size and by 2.60 Å at 3 Å. This affects resolution estimates and deconvolution. The measured invariance is independent of the assumed source shape.

## Suggested fix

`computeProbe` stores the coherent intensity in `js/sim.js:326–364`. The finite-source Gaussian acts later on the scan image at `js/sim.js:417–418`. `collectData` exports the earlier array as `probe` with units “intensity” (`js/export.js:21`).

Preserve the existing array and mark it as coherent in metadata. Include the source FWHM in Å. Optionally export a second effective probe by blurring a padded copy of the intensity with pixel sigma `sourceSize / (2.355 * sim.probe.dx)`, preserving integrated flux. Keep the scan path unchanged to avoid double blur. Regression tests should verify that the coherent width stays fixed while the effective width grows.

[Full evidence and standalone replay](https://github.com/TEAM-ONE-AI/mic3-temview-audit/tree/main/findings/03-stem-probe-readout) · [Patch](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/patches/03-stem-probe-readout.patch) · [Validation](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/results/patch_validation.json)
