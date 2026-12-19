# Finding: Six realistic acquisition modes export the ideal signal

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Reproduce

Run `python repro.py` for the dose sweep, seeded controls and a ten-mode comparison. The following prints the public setting description and a zero difference.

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

## What should happen

The setting promises “shot noise and real detectors”. [Grob et al. (2013)](https://pubmed.ncbi.nlm.nih.gov/23747527/) use stochastic single-electron responses to characterize TEM cameras. For independent equal exposures the single-frame noise variance is half the variance of their difference. An ideal unit-gain counter with $N=D p^2$ incident electrons per pixel and normalized intensity $I$ gives $\sigma=\sqrt{\langle I\rangle/N}$. The comparison below simulates independent Poisson pairs on the same ideal arrays.

| Dose (e⁻/Å²) | Incident e⁻/px | TEM control RMS | HAADF control RMS | Both exports RMS |
|---:|---:|---:|---:|---:|
| 10 | 1.28 | 0.876 | 0.199 | 0 |
| 100 | 12.76 | 0.278 | 0.0633 | 0 |
| 1000 | 127.55 | 0.0877 | 0.0199 | 0 |

![Paired noise RMS in arbitrary signal units](figure.png)

All 50,176 pixels are identical between exposures and to the corresponding ideal image in every row. There is no intervening reset between real exposures. The control RMS agrees with the counting prediction within 1%. Native 0.357 Å pixels are compared directly without Fourier filtering or resampling. A gain or detector MTF can change the RMS in arbitrary units. The decisive observation is exact equality, independent of gain. The registered excess factor is zero, outside 1.195 ± 50%. We make no quantitative DQE or MTF claim from a zero residual.

### A ten-mode check separates missing noise from repeated noise

At 200 kV and 100 e⁻/Å² we compare realistic arrays to both an ideal acquisition and a second realistic acquisition after a time step, extending the single-frame variance–mean screen across all ten acquisition modes. Slopes below are from that single-frame screen. An absent residual has no defined slope.

| Mode and specimen | Export | Real vs ideal | Real vs repeat | Slope |
|---|---|---|---|---:|
| TEM, Au | image | identical | identical | — |
| HAADF-STEM, Au | image | identical | identical | — |
| SAED, Au | pattern | identical | identical | — |
| CBED, Si | pattern | identical | identical | — |
| 4D-STEM, Au | raw cube and virtual image | identical | identical | — |
| Ronchigram, Au | pattern | identical | identical | — |
| Holography, Au | hologram | changed | identical | 0.998 |
| Lorentz TEM, Au setting | image | changed | identical | 1.029 |
| EELS, Si | spectrum | changed | changed | 1.025 |
| EDS, SrTiO₃ | spectrum | changed | changed | 1.073 |

The raw cube check compares 6,553,600 values. The earlier variance–mean screen used the 1,600-value virtual image. [Finding 04](../04-frozen-exposures/REPORT.md) tests the two repeated noisy frames separately. EELS and EDS pass both screens. Neither test establishes a complete detector model.

## How much it matters

At 10 e⁻/Å² the TEM counting example has roughly 0.88 RMS on a mean near one. The exported images give zero frame noise. Students using these arrays to estimate exposure requirements or the benefit of averaging can infer unlimited precision. Diffraction integration and 4D virtual-detector measurements also lose all counting uncertainty in these exports. Absolute count calibration for those arrays is unspecified.

## Suggested fix

`js/export.js:14–20` takes the images directly from `sim.tem.img` and `sim.stemImg.img`. Only the renderer supplies the dose-dependent count budget (`js/render2d.js:251–253,356–359`) and samples Poisson noise inside `paint` (line 88). A realistic display can therefore accompany a noise-free recording.

The pattern branches of `js/export.js:50–54,59–64` similarly forward arrays. The patch draws a fresh ideal counting exposure at export, leaves the simulator buffers intact, recomputes the TEM FFT and derives the virtual image and center of mass from the same noisy 4D cube. Display and export can still be separate draws. The script checks the exported x center of mass directly against that cube.

This is a minimal counting model. For TEM/STEM it assumes normalized incident intensity. Patterns use the full field as illuminated area and unity collection, and 4D uses the scan-cell area. These explicit assumptions are useful for testing independence and dose scaling. A calibrated camera model still needs detector efficiency, illuminated area and gain.

[Candidate patch](../../patches/02-realistic-image-noise.patch) · [Before and after checks](../../results/patch_validation.json). Run `make verify-patches` at the audit root to test the combined patch set in a temporary checkout.
