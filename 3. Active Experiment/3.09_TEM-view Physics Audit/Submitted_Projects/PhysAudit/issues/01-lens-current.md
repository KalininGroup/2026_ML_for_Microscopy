# Current instability is overweighted in the TEM temporal envelope

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

Both settings should give 122.69 Å RMS. The second returns 141.80 Å.

## Reproduce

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

## Measurement impact

At 300 kV the matched pair differs by 19.11 Å RMS and loses about 37% of the first-ring amplitude in the propagation control. In the current-dominated limit the stability budget overweights current by 22.7%, inflating the information-limit spacing by 10.8%. The effect shrinks when energy spread dominates.

## Suggested fix

In `js/profile.js:47–51`, `focalSpread` multiplies the whole square root by `rel`. Move the factor onto the voltage and energy terms and update the equation comment.

```js
return pr.Cc * 1e7 * Math.hypot(rel * sE, rel * pr.dVV, 2 * pr.dII);
```

This preserves the existing Cc convention for pure energy and voltage fluctuations. The TEM envelope (`js/sim.js:250`) and metadata (`js/export.js:136`) share the helper. Keep the 1/e conversion in `js/abtem.js:38`. Regression check the matched pairs against 75 Å², including the zero-current control.

[Full evidence and standalone replay](https://github.com/TEAM-ONE-AI/mic3-temview-audit/tree/main/findings/01-lens-current) · [Patch](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/patches/01-lens-current.patch) · [Validation](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/results/patch_validation.json)
