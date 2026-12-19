# Four realistic exposures retain the noise of one in holography and Lorentz TEM

TEM-view `54f8bba11a448ea0872020695580ede2923d27b8` · Hackathon challenge 4 · TEAM ONE

Independent recordings should differ. All four frames match exactly in both off-axis holography and Lorentz TEM.

## Reproduce

```python
import numpy as np
import temview_kit as tk
t = tk.connect()
t.set(mode="oah")
t.set(specimen="au", kV=200, dose=100, realistic=True)
a = t.acquire().arrays["hologram"]
t.step(20)
print(np.array_equal(a, t.acquire().arrays["hologram"]))
```

## Measurement impact

A user averaging four acquisitions gets twice the noise RMS expected for independent exposures. Pair subtraction instead gives a spurious zero noise estimate. If the interface is intended to expose a cached frame, it needs an explicit new-exposure operation or frame identifier so callers can tell.

## Suggested fix

In `js/sim.js:1782–1789` the off-axis and Lorentz solvers run only when marked stale. They draw noise inside the solvers (`js/holography.js:115` and `js/lorentz.js:216–220`). The scripting acquisition at `js/scripting.js:196–199` can therefore reuse an earlier noisy buffer. Mark the relevant solver stale before settling each realistic scripted recording. Leave repaint and ideal-mode caching alone. Test normal acquisition steps, including the frame-average check above.

[Full evidence and standalone replay](https://github.com/TEAM-ONE-AI/mic3-temview-audit/tree/main/findings/04-frozen-exposures) · [Patch](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/patches/04-frozen-exposures.patch) · [Validation](https://github.com/TEAM-ONE-AI/mic3-temview-audit/blob/main/results/patch_validation.json)
