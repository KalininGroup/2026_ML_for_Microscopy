# Finding: `dose` has no effect on TEM images (no shot noise), and is silently clamped at 20000

**Team:** Gokul Krishna, Kartick Biswas, Abhishek Kumar, Khushal Girish Hatkar (Indian Institute of Science)
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (TEMVIEW_COMMIT)

## Reproduce

```python
import numpy as np, temview_kit as tk
tem = tk.connect()
for dose in (50, 1e5):
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, dose=dose, fov_nm=20, defocus_nm=-60)
    print("state dose", tem.state()["dose"])          # 50, then 20000 (not 1e5)
    tem.aberrations(A1=(10, 30))
    A, B = (np.asarray(tem.acquire().image, float) for _ in range(2))
    print(dose, A.mean(), A.std(), (A - B).std())      # identical at both doses; diff-std = 0
```
(`python c4_audit/noise_probe.py`)

Output: dose 50 gives mean 0.9834, std 0.4137, diff-std 0. A requested dose of 1e5 (state reads 20000) gives mean 0.9834, std 0.4137, diff-std 0. Two acquisitions are bit-identical, and the image does not depend on dose.

## What should happen

Shot noise is Poisson: for N counts per pixel the variance equals the mean, so var(A - B) / 2 = mean(A) in counts at every dose, and the SNR scales as sqrt(dose). In `mode="diff"` the twin does this (spots vanish at dose 5), so the TEM path is inconsistent with the diffraction path. The C3 challenge README says the organisers added Poisson noise afterwards to their CTF cases (integer counts, mean = dose), which confirms the twin's TEM images themselves are noise-free.

## How much it matters

- Who notices: a student learning that SNR scales with dose, or anyone testing a low-dose algorithm on TEM-view images. They get noise-free images labelled with a dose, and a request above 20000 is silently changed.
- Measured effect: our own C3 CTF fitter scored 96.9 / 95.6 on "dose 50/200/1000" self-test cases that were in fact noise-free. With Poisson noise added by hand it scores 95.7 / 94.3, and the dose-50 cases drop the most (96.4 -> 93.2, 95.1 -> 92.1).

## Suggested fix

In the TEM acquisition path (`js/sim.js` TEM image output, or the kit's `acquire`), scale the image to counts at the requested dose and draw Poisson samples, as the diffraction path already does. Report or raise an error when a dose is clamped, instead of changing it silently.
