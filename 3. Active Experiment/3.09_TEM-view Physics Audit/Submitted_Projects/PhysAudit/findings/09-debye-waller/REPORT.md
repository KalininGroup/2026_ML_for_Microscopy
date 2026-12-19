# Finding: Low-order Bragg spot intensities increase with temperature in SAED

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`<br>
**Autonomous discovery:** Independently discovered by Sonnet 5.5 (`sonnet-33`) and Fable 5.2 (`fable-57`) in [results/unhobbled/](../../results/unhobbled/REPORT.md); independently patched by all three models (`3/3` PASS, `107/107` regression controls).

## Reproduce

Run `python repro.py` from this folder for all five temperatures (`10–900 K`). This check shows Au `(200)` growing by `+19.6%` on heating:

```python
import numpy as np, temview_kit as tk
t = tk.connect()
yy, xx = np.mgrid[0:256, 0:256]
def I200(T, holder):
    t.set(mode="diff", realistic=False, specimen="au", thickness_nm=2.0,
          zone_axis=[0, 0, 1], holder=holder, temperature_K=T, camera_length_mm=1000)
    a = t.acquire(); p = np.asarray(a.arrays["pattern"], float)
    d2 = 2 / (a.meta["calibration"]["k_per_px_invA"] * 4.078)
    return float(p[np.hypot(xx - (127.5 + d2), yy - 127.5) < 9].sum())
print(I200(900, "heat") / I200(10, "lhe"))  # 1.196 (must be < 1.0)
```

## What should happen

Thermal vibrations damp Bragg spot intensities via the Debye–Waller factor $I_{\mathbf{g}}(T) = I_{\mathbf{g}}(0)\exp(-2 B(T) s^2)$ with $s = |\mathbf{g}|/2 = 1/(2d)$ and $B(T) = 8\pi^2 \langle u^2(T) \rangle$. Heating a thin crystal from `10 K` to `900 K` must strictly **reduce** every Bragg reflection intensity.

| Temperature (K) | Holder | Au `(200)` rel. to 10 K | Au `(220)` rel. to 10 K |
|---:|---|---:|---:|
| 10 | `lhe` | 1.000 | 1.000 |
| 100 | `ln2` | 1.007 | 1.002 |
| 300 | `room` | 1.049 | 1.014 |
| 600 | `heat` | 1.123 | 1.030 |
| 900 | `heat` | **1.196** | **1.046** |

![Au SAED Bragg intensity vs temperature](figure.png)

## How much it matters

Both Au `(200)` (`+19.6%`) and `(220)` (`+4.6%`) get monotonically brighter as the specimen heats from `10 K` to `900 K`. Students or automated workflows fitting Debye–Waller $B$-factors from individual Bragg reflections infer an unphysical negative thermal displacement parameter.

## Suggested fix

In `js/sim.js`, `projectMaps` splats thermally broadened atoms using unit-peak Gaussians (`exp(-r²/(2σ²))`) rather than area-conserving Gaussians (`1/(2πσ²) exp(-r²/(2σ²))`), causing integrated projected potential (and therefore low-order Bragg amplitudes) to grow $\propto \sigma^2(T)$ with temperature, overwhelming Debye–Waller damping. Normalize the Gaussian splat weight to conserve integrated projected potential across temperature.

Verified AI-authored patches (each passing this repro, independent peer-review witness & null control, and `107/107` regression controls): [Opus patch](../../results/unhobbled/locks/sonnet-33/opus.patch) · [Sonnet patch](../../results/unhobbled/locks/sonnet-33/sonnet.patch) · [Fable patch](../../results/unhobbled/locks/sonnet-33/fable.patch).
