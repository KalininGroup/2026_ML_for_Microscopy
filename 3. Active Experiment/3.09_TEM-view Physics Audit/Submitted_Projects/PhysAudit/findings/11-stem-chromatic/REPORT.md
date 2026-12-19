# Finding: STEM images and probe ignore chromatic aberration (`Cc · dE`)

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`<br>
**Autonomous discovery:** Discovered by Fable 5.2 (`fable-61`) in [results/unhobbled/](../../results/unhobbled/REPORT.md); independently patched by all three models (`3/3` PASS, `107/107` regression controls).

## Reproduce

Run `python repro.py` from this folder for four chromatic focal-spread settings (`1.65–759 Å`). This check increases `Cc · dE` by `460×` and shows the STEM graphene lattice contrast and probe array stay invariant:

```python
import numpy as np, temview_kit as tk
t = tk.connect(); base = t.profile()
for dE, Cc in ((0.05, 0.1), (3.0, 10.0)):
    t.set_profile({**base, "sourceSize": 0.05, "dE": dE, "Cc": Cc})
    t.set(mode="stem", specimen="gr", kV=200, convergence_mrad=22,
          defocus_nm=0, fov_nm=4, detector="haadf", thickness_nm=2, realistic=False)
    a = t.acquire(); p = a.arrays["probe"]
    print(round(a.meta["optics"]["focal_spread_A"], 1), round(float(a.image.std()), 5), round(float(p.max()/p.sum()), 6))
```

## What should happen

Chromatic aberration creates a Gaussian defocus distribution of RMS width $\Delta = C_c\sqrt{(f_{\text{rel}}\sigma_E/E)^2 + (f_{\text{rel}}\sigma_V/V)^2 + (2\sigma_I/I)^2}$ that incoherently averages the STEM probe intensity over defocus, attenuating high-frequency contrast transfer $T_{\text{chrom}}(k) = \frac{1}{\pi q_\alpha^2}\int_{A(\mathbf{q})A(\mathbf{q}+\mathbf{k})} \exp\!\left(-\tfrac{1}{2}(\pi\lambda\Delta)^2(|\mathbf{q}+\mathbf{k}|^2-|\mathbf{q}|^2)^2\right)d^2\mathbf{q}$. At `200 kV`, `22 mrad`, increasing $\Delta$ from `1.65 Å` to `759 Å` should drop the `2.13 Å` graphene lattice amplitude to `4.7%` of its low-$\Delta$ value.

| Setting | `dE` (eV) | `Cc` (mm) | Reported Δ (Å) | Expected 2.13 Å ratio | TEM-view 2.13 Å ratio | Probe peak / sum |
|---|---:|---:|---:|---:|---:|---:|
| Low | 0.05 | 0.1 | 1.65 | 1.000 | 1.000 | 0.023378 |
| Default | 0.70 | 1.2 | 28.65 | 0.819 | **1.001** | 0.023378 |
| Mid | 1.50 | 4.0 | 162.20 | 0.215 | **1.001** | 0.023378 |
| High | 3.00 | 10.0 | 759.24 | **0.047** | **1.001** | **0.023378** |

![STEM lattice amplitude vs chromatic focal spread](figure.png)

## How much it matters

Even at the default `200 kV` instrument profile (`dE = 0.7 eV`, `Cc = 1.2 mm`), chromatic damping cuts `2.13 Å` transfer by `~18%`; at low voltage (`60–80 kV`) or large `Cc`/`dE` (monochromator-off comparison), chromatic blur is the dominant STEM resolution limit. Omitting it makes STEM resolution appear immune to energy spread and chromatic aberration.

## Suggested fix

In `js/sim.js`, `computeProbe` and `computeSTEM` evaluate the STEM probe at a single nominal defocus and never read `sim.focalSpread()`. Average the incoherent probe intensity over a symmetric Gaussian defocus quadrature (`Δf ± w_i Δ`) before scanning, preserving unit flux.

Verified AI-authored patches (each passing this repro, independent peer-review witness & null control, and `107/107` regression controls): [Sonnet patch](../../results/unhobbled/locks/fable-61/sonnet.patch) · [Opus patch](../../results/unhobbled/locks/fable-61/opus.patch) · [Fable patch](../../results/unhobbled/locks/fable-61/fable.patch).
