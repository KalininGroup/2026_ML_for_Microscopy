# Finding: Four realistic exposures retain the noise of one in holography and Lorentz TEM

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Reproduce

Run `python repro.py`. The two-exposure test below returns True. For Lorentz TEM substitute mode `ltem` and key `image`.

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

## What should happen

[Grob et al. (2013)](https://pubmed.ncbi.nlm.nih.gov/23747527/) motivate a stochastic camera response. For independent acquisitions at constant signal, noise variance in the average is $\sigma^2/N$. A static specimen does not freeze counting noise. We required at least one changed sample in each pair. The four-frame average and mode-toggle tests below are follow-up controls.

| Export at 100 e⁻/Å² | Native samples | Changed in repeat | Four-frame noise RMS / single | Expected |
|---|---:|---:|---:|---:|
| Off-axis hologram | 50,176 | 0 | 1.000 | 0.500 |
| Lorentz TEM image | 262,144 | 0 | 1.000 | 0.500 |

![Averaging retains the same noise](figure.png)

We subtract the ideal array at the same settings, take four exposures with 1, 1, 5 and 20 extra time steps, then confirm the ideal array is unchanged. All noisy arrays differ from ideal. Switching to ideal and back produces an independent-looking residual in each case (absolute correlation below 0.05). The correlation varies per run. This distinguishes reuse from the missing noise in [02](../02-realistic-image-noise/REPORT.md). The single-frame variance–mean slopes, 0.998 and 1.029, cannot establish temporal independence. We compare native pixels directly, without resampling or spatial-frequency fitting.

## How much it matters

A user averaging four acquisitions gets twice the noise RMS expected for independent exposures. Pair subtraction instead gives a spurious zero noise estimate. If the interface is intended to expose a cached frame, it needs an explicit new-exposure operation or frame identifier so callers can tell.


## Suggested fix

In `js/sim.js:1782–1789` the off-axis and Lorentz solvers run only when marked stale. They draw noise inside the solvers (`js/holography.js:115` and `js/lorentz.js:216–220`). The scripting acquisition at `js/scripting.js:196–199` can therefore reuse an earlier noisy buffer. Mark the relevant solver stale before settling each realistic scripted recording. Leave repaint and ideal-mode caching alone. Test normal acquisition steps, including the frame-average check above.

[Candidate patch](../../patches/04-frozen-exposures.patch) · [Before and after checks](../../results/patch_validation.json). Run `make verify-patches` at the audit root to test the combined patch set in a temporary checkout.
