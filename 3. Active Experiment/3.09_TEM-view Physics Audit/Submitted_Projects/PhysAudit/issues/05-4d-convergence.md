# 4D-STEM records one convergence angle and reports another

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

Both values should be 30 mrad. The readback is 17 mrad while the measured disc gives 29.70 mrad.

## Reproduce

```python
import temview_kit as tk
t = tk.connect()
t.set(mode="stem")
t.set(specimen="gr", kV=300, corrector=True)
t.set(convergence_mrad=17)
t.set(mode="4d")
t.set(convergence_mrad=30)
t.acquire()
print(t.state()["convergence_mrad"], t.abtem_request()["optics"]["semiangle_mrad"])
```

## Measurement impact

A 30 mrad acquisition labelled 17 mrad misstates the aperture by 43%. A diffraction-limited width inferred using the inverse semi-angle would be 76% too large. Users can recover the correct semi-angle from the exported abTEM request.

## Suggested fix

The scripting state builder at `js/scripting.js:124` always returns `S.alpha`. The active pupil in `js/sim.js:180` uses `S.alpha4d` for 4D-STEM. Select the same mode-specific value in the state builder, as the connection metadata already does in `js/connect.js:21`. Leave the beam calculation and conventional STEM settings unchanged.

[Full evidence and standalone replay](https://github.com/TEAM-ONE-AI/mic3-temview-audit/tree/main/findings/05-4d-convergence) · [Patch](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/patches/05-4d-convergence.patch) · [Validation](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/results/patch_validation.json)
