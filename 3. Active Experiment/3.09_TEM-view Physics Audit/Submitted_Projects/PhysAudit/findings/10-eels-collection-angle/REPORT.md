# Finding: EELS metadata `t_over_lambda` ignores collection semi-angle β

**Team:** TEAM ONE<br>
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`<br>
**Autonomous discovery:** Discovered by Sonnet 5.5 (`sonnet-72`) in [results/unhobbled/](../../results/unhobbled/REPORT.md); independently patched by all three models (`3/3` PASS, `107/107` regression controls).

## Reproduce

Run `python repro.py` from this folder for five collection angles (`5–100 mrad`). This check compares the spectrum log-ratio against `meta["calibration"]["t_over_lambda"]`:

```python
import numpy as np, temview_kit as tk
t = tk.connect()
for beta in (5, 20, 100):
    t.set(mode="eels", specimen="si", realistic=False, eels_range="low",
          eels_dispersion=0.25, thickness_nm=50, kV=200, eels_beta_mrad=beta,
          eels_detector="direct", eels_current_pA=1)
    a = t.acquire(); S = np.asarray(a.arrays["spectrum"], float); c = a.meta["calibration"]
    E = c["energy_start_eV"] + np.arange(len(S)) * c["energy_eV_per_channel"]
    tl = float(np.log(S[E > -4].sum() / S[(E > -4) & (E < 3.5)].sum()))
    print(beta, round(tl, 3), c["t_over_lambda"])  # spectrum moves 0.342 -> 0.572; meta frozen at 0.434
```

## What should happen

By the Malis–Cheng–Egerton (1988) parameterization, the total inelastic mean free path $\lambda(\beta, E_0, Z)$ decreases with collection semi-angle $\beta$ ($\lambda^{-1} \propto \ln(2\beta E_0 / E_m)$), so the relative thickness $t/\lambda$ increases with $\beta$. TEM-view’s EELS spectrum generator already scales plural scattering with $\beta$, so the exported calibration `t_over_lambda` must report the same $\beta$-dependent value rather than a fixed 20 mrad reference.

| Collection β (mrad) | Spectrum log-ratio $\ln(I_{\text{tot}}/I_{\text{ZLP}})$ | Exported `meta["t_over_lambda"]` | Relative error |
|---:|---:|---:|---:|
| 5 | 0.342 | 0.434 | **+27.1%** |
| 10 | 0.394 | 0.434 | +10.1% |
| 20 | 0.447 | 0.434 | −2.9% |
| 50 | 0.518 | 0.434 | −16.2% |
| 100 | 0.572 | 0.434 | **−24.1%** |

![EELS t/lambda vs collection angle beta](figure.png)

## How much it matters

Exported `t_over_lambda` disagrees with the simulated low-loss spectrum by `+27%` at `5 mrad` and `−24%` at `100 mrad`. Any thickness calibration or plural-scattering benchmark comparing log-ratio extraction against the exported ground-truth metadata receives an inconsistent reference whenever $\beta \neq 20\text{ mrad}$.

## Suggested fix

In `js/export.js:85`, `t_over_lambda` exports the raw fixed-$\beta$ (`20 mrad`) `site.tau` instead of the $\beta$-scaled model thickness computed in `sim.eelsModel` (`js/sim.js:1335`). Export the same `tau` used to synthesize the spectrum.

Verified AI-authored patches (each passing this repro, independent peer-review witness & null control, and `107/107` regression controls): [Sonnet patch](../../results/unhobbled/locks/sonnet-72/sonnet.patch) · [Opus patch](../../results/unhobbled/locks/sonnet-72/opus.patch) · [Fable patch](../../results/unhobbled/locks/sonnet-72/fable.patch).
