# Finding: the HAADF image of SrTiO3 does not depend on specimen thickness (BF, TEM and diffraction of the same specimen do)

**Team:** Gokul Krishna, Kartick Biswas, Abhishek Kumar, Khushal Girish Hatkar (Indian Institute of Science)
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (TEMVIEW_COMMIT)

## Reproduce

```python
import numpy as np, temview_kit as tk
tem = tk.connect()
for t in (5, 20, 80):
    tem.set(mode="stem", specimen="sto", kV=200, thickness_nm=t, detector="haadf", fov_nm=3, convergence_mrad=25)
    im = np.asarray(tem.acquire().image, float)
    print(t, tem.state()["thickness_nm"], im.mean(), im.std())
```
(`python c4_audit/thick_all.py` also runs Au HAADF, SrTiO3 BF, TEM and diffraction. We repeated it in the order 80, 5, 40 to rule out a stale cache.)

| specimen, signal | t = 5 nm | 20 nm | 80 nm |
|---|---|---|---|
| sto HAADF mean / std | 0.0594 / 0.0608 | 0.0594 / 0.0608 | 0.0594 / 0.0608 |
| sto BF mean / std | 0.993 / 0.009 | 0.951 / 0.047 | 0.801 / 0.098 |
| sto TEM mean / std | 0.992 / 0.108 | 0.950 / 0.320 | 0.802 / 0.533 |
| sto diff mean | 3.50e5 | 3.42e5 | 2.86e5 |
| au HAADF mean | 0.0255 | 0.0551 | 0.140 |

`state()["thickness_nm"]` follows the setting in every case.

## What should happen

Incoherent high-angle scattering is proportional to the number of scatterers along the beam at small thickness, then grows sublinearly. The twin does this for Au (mean x2.2 from 5 to 20 nm, x5.5 from 5 to 80 nm). HAADF thickness and atom counting depend on it (e.g. LeBeau et al., quantitative STEM). A constant signal from 5 to 80 nm is not physical.

## How much it matters

- Who notices: a student or researcher testing thickness-dependent quantification or atom counting on SrTiO3. They would conclude that HAADF does not depend on thickness, and the kit gives no warning.
- Size: at 80 nm the expected intensity is several times the 5 nm value (cf. 5.5x for Au); the twin gives 1.0x.

## Suggested fix

The sto grain-boundary specimen probably takes its column weights from a fixed cell. Scale the splat weight by thickness, as in the `au` path, where `zExp` = 0.85 sets the sublinear growth.
