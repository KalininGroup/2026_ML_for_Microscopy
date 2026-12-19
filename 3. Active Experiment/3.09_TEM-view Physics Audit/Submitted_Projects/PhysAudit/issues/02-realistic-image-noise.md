# Six realistic acquisition modes export the ideal signal

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

Independent realistic frames should differ. The maximum difference is zero. SAED, CBED, HAADF-STEM, 4D-STEM and Ronchigram exports also equal their ideal buffers.

## Reproduce

```python
import numpy as np
import temview_kit as tk
t = tk.connect()
print(t.info()["settings"]["realistic"])
t.set(mode="tem")
t.set(specimen="au", kV=200, dose=10, realistic=True)
a = t.acquire().arrays["image"]
t.step(1)
b = t.acquire().arrays["image"]
print(t.state()["clarity"], np.max(abs(a-b)))
```

## Measurement impact

At 10 e⁻/Å² the TEM counting example has roughly 0.88 RMS on a mean near one. The exported images give zero frame noise. Students using these arrays to estimate exposure requirements or the benefit of averaging can infer unlimited precision. Diffraction integration and 4D virtual-detector measurements also lose all counting uncertainty in these exports. Absolute count calibration for those arrays is unspecified.

## Suggested fix

`js/export.js:14–20` takes the images directly from `sim.tem.img` and `sim.stemImg.img`. Only the renderer supplies the dose-dependent count budget (`js/render2d.js:251–253,356–359`) and samples Poisson noise inside `paint` (line 88). A realistic display can therefore accompany a noise-free recording.

The pattern branches of `js/export.js:50–54,59–64` similarly forward arrays. The patch draws a fresh ideal counting exposure at export, leaves the simulator buffers intact, recomputes the TEM FFT and derives the virtual image and center of mass from the same noisy 4D cube. Display and export can still be separate draws. The script checks the exported x center of mass directly against that cube.

This is a minimal counting model. For TEM/STEM it assumes normalized incident intensity. Patterns use the full field as illuminated area and unity collection, and 4D uses the scan-cell area. These explicit assumptions are useful for testing independence and dose scaling. A calibrated camera model still needs detector efficiency, illuminated area and gain.

[Full evidence and standalone replay](https://github.com/TEAM-ONE-AI/mic3-temview-audit/tree/main/findings/02-realistic-image-noise) · [Patch](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/patches/02-realistic-image-noise.patch) · [Validation](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/results/patch_validation.json)
