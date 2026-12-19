# Finding: Current instability is overweighted in the TEM temporal envelope

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Reproduce

Run `python repro.py` from this folder. This shorter check shows the RMS readback for two physically matched settings. The script also fits the images independently.

```python
import temview_kit as tk
t = tk.connect()
t.use_preset("generic200")
t.set(mode="tem")
for current, voltage in [(0, 2e-5), (1e-5, 1.1588011792e-5)]:
    t.set(specimen="bio", kV=300, corrector=True, fov_nm=10, defocus_nm=-10, realistic=False)
    t.set_profile(dict(t.profile(), Cc=.5, dE=.05, dII=current, dVV=voltage))
    print(t.acquire().meta["optics"]["focal_spread_A"])  # 122.69, 141.80
```

## What should happen

[Hu & Tanaka (2000)](https://pubmed.ncbi.nlm.nih.gov/11110471/) identify energy, voltage and current instability as resolution limits. The relative coefficients below follow from the magnetic lens scaling in Reimer & Kohl, *Transmission Electron Microscopy*, 5th ed., §2.3. The Valency passage motivates the variables. It does not specify their coefficients.

For fixed lens geometry, focal length scales as $U(1+U/1022)/I^2$ with $U$ in kV. Log differentiation gives voltage sensitivity $f=(1+U/511)/(1+U/1022)$ and current sensitivity −2. With independent RMS fluctuations and a common chromatic scale, the variance is
$\Delta^2=C_c^2[f^2((\sigma_E/E)^2+v^2)+4x^2]$, where $v=\sigma_V/V$ and $x=\sigma_I/I$.
Setting $v=\sqrt{(20\times10^{-6})^2-4x^2/f^2}$ holds the variance fixed, independent of the overall definition of Cc. The energy spread stays at 0.05 eV FWHM and cancels. Both stability fields are labelled RMS.

We fit the log power ratio against $-\pi^2\lambda^2 k^4$ with an intercept. Its slope is the excess RMS focal variance. Each cell gives **image fit / prediction with an extra factor f on current**, in Å². The matched prediction is zero throughout.

| kV | 5 ppm | 7.5 ppm | 10 ppm |
|---|---:|---:|---:|
| 80 | 374 / 376 | 840 / 846 | 1492 / 1505 |
| 200 | 905 / 885 | 2036 / 1992 | 3616 / 3541 |
| 300 | 1308 / 1263 | 2943 / 2843 | 5223 / 5054 |

![Excess focal variance at three voltages](figure.png)

All nine nonzero points fail. The identical 200 kV control gives 0 Å². Fit errors in data.json describe regression scatter in correlated bins, not independent exposures. The 10 nm field gives 12 cycles at the lower cutoff (0.12 Å⁻¹). Upper cutoffs are at most 0.569 Å⁻¹ against Nyquist 1.12 Å⁻¹. We reselect the biological specimen before each acquisition to avoid dose history. Synthetic recovery is in tests/test_optics.py.

**Independent propagation check.** Run `python campaign/check_multislice.py` at repo root. On graphene at 300 kV and 10 ppm, abTEM needs the 1/e half-width $\sqrt{2}\Delta$. Overriding both requests with the independently derived width 173.52 Å gives a first-ring amplitude ratio of 1.000. Retaining the exported test width 200.54 Å gives 0.6263–0.6269 (analytic narrow-ring limit 0.6255). We integrate Hann-windowed power from 0.44 to 0.50 Å⁻¹ and take its square root. The range covers 10 and 14 nm fields and quick/full presets at 0.1 Å per pixel. This tests field and preset convergence at fixed pitch. abTEM takes the supplied spread as input, so it checks propagation only. See [measurements](../../results/audit/multislice.json).

## How much it matters

At 300 kV the matched pair differs by 19.11 Å RMS and loses about 37% of the first-ring amplitude in the propagation control. In the current-dominated limit the stability budget overweights current by 22.7%, inflating the information-limit spacing by 10.8%. The effect shrinks when energy spread dominates.

## Suggested fix

In `js/profile.js:47–51`, `focalSpread` multiplies the whole square root by `rel`. Move the factor onto the voltage and energy terms and update the equation comment.

```js
return pr.Cc * 1e7 * Math.hypot(rel * sE, rel * pr.dVV, 2 * pr.dII);
```

This preserves the existing Cc convention for pure energy and voltage fluctuations. The TEM envelope (`js/sim.js:250`) and metadata (`js/export.js:136`) share the helper. Keep the 1/e conversion in `js/abtem.js:38`. Regression check the matched pairs against 75 Å², including the zero-current control.

[Candidate patch](../../patches/01-lens-current.patch) · [Before and after checks](../../results/patch_validation.json). Run `make verify-patches` at the audit root to test the combined patch set in a temporary checkout.
