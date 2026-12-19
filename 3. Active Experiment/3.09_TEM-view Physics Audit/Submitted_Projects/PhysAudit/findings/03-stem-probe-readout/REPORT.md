# Finding: The STEM probe export omits the effective source width without labelling the distinction

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Reproduce

Run `python repro.py` for all eight source widths. This check compares the two endpoints.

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

## What should happen

[Verbeeck et al. (2012)](https://pubmed.ncbi.nlm.nih.gov/22796557/) identify source broadening as a resolution limit. The public field specifies effective source FWHM in Å. Under the registered Gaussian model, convolve the **intensity** of the coherent aperture probe with a Gaussian of $\sigma=s/2.35482$. The script uses a 25 mrad circular aperture at 200 kV, zero defocus and phase $\pi C_s\lambda^3 k^4/2$ with $C_s=5$ µm.

| Source FWHM (Å) | Effective model (Å) | Export (Å) | Image SD (a.u.) |
|---:|---:|---:|---:|
| 0.05 | 0.527 | 0.522 | 0.0844 |
| 0.70 | 0.869 | 0.522 | 0.0752 |
| 1.50 | 1.636 | 0.522 | 0.0611 |
| 3.00 | 3.126 | 0.522 | 0.0505 |

![Effective and exported probe widths](figure.png)

The complete probe array is bitwise invariant while image contrast responds. Six of eight widths fail the effective-probe prediction. A coherent probe is a valid diagnostic. The problem is that the export describes it only as intensity, leaving users unable to distinguish it from the effective response by its label. This comparison does not imply that source blur is absent from the scan.

We measure connected half-maximum area as an equivalent diameter using 8× Fourier interpolation. The intensity bandwidth (1.99 Å⁻¹) is below Nyquist (5 Å⁻¹). The 12.8 Å probe field spans over four times even the broadest model FWHM. Doubling the model field to 25.6 Å at 0.025 Å pitch changes the width by less than 0.006 Å. The registered finer-pitch calculation also gives 3.126 Å at the upper endpoint. See tests/test_probe.py for Airy recovery.

## How much it matters

Using this array as the effective point-spread function understates the model width by 0.35 Å at 0.7 Å source size and by 2.60 Å at 3 Å. This affects resolution estimates and deconvolution. The measured invariance is independent of the assumed source shape.

## Suggested fix

`computeProbe` stores the coherent intensity in `js/sim.js:326–364`. The finite-source Gaussian acts later on the scan image at `js/sim.js:417–418`. `collectData` exports the earlier array as `probe` with units “intensity” (`js/export.js:21`).

Preserve the existing array and mark it as coherent in metadata. Include the source FWHM in Å. Optionally export a second effective probe by blurring a padded copy of the intensity with pixel sigma `sourceSize / (2.355 * sim.probe.dx)`, preserving integrated flux. Keep the scan path unchanged to avoid double blur. Regression tests should verify that the coherent width stays fixed while the effective width grows.

[Candidate patch](../../patches/03-stem-probe-readout.patch) · [Before and after checks](../../results/patch_validation.json). Run `make verify-patches` at the audit root to test the combined patch set in a temporary checkout.
