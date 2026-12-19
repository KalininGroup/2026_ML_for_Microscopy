# Finding: kinematically forbidden (mixed-parity) reflections appear in Au [001] diffraction

**Team:** Gokul Krishna, Kartick Biswas, Abhishek Kumar, Khushal Girish Hatkar (Indian Institute of Science)
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (TEMVIEW_COMMIT)

## Reproduce

```python
import numpy as np, temview_kit as tk
tem = tk.connect()
tem.set(mode="diff", specimen="au", kV=200, camera_length_mm=800, dose=1e6, zone_axis=[0, 0, 1], thickness_nm=5)
a = tem.acquire(); img = np.asarray(a["pattern"], float); k = float(a.calibration["k_per_px_invA"])
# find spots, convert radius to |g| = r * k, and compare with Au (a = 4.078 A): 110 at 0.347 1/A, 200 at 0.490, 310 at 0.776
```
(`python c4_audit/forbidden_probe.py` indexes the spots and flags the forbidden ones; `python c4_audit/forbidden_int.py` gives peak heights per |g|.)

Result: spots at |g| = 0.346 1/A (110 type) and 0.77 1/A (310 type), both mixed parity. Peak heights: 110 about 9e4 and 310 about 1e4, against 4.3e7 for 200, i.e. 0.2 % and 0.02 %. The same test on Si [001] and [011] gives no forbidden spots.

## What should happen

For a perfect fcc crystal, F(hkl) = 0 for mixed h, k, l, both kinematically and in the full dynamical solution: the face-centring translation is exact, so no multiple-scattering path can create these reflections in a [001] zone. They should be absent unless a surface, shape or strain effect is modelled on purpose.

## How much it matters

- The intensity is small (0.2 %), but the spots are visible on a log display, which is how diffraction patterns are usually shown.
- It breaks spot-indexing algorithms that rely on systematic absences; our own C3 diffraction matcher had to tolerate them.
- A student learns the wrong absence rule for fcc. Low severity.

## Suggested fix

If the Au pattern is built from a projected 2D net or a finite-particle approximation, build it from the 3D `CRYST.au` structure factors, as Si already is, or document the approximation in the UI.

Related finding: real Si shows the opposite problem. Diamond-forbidden reflections that real crystals do show through double diffraction are missing in the twin (F5).
