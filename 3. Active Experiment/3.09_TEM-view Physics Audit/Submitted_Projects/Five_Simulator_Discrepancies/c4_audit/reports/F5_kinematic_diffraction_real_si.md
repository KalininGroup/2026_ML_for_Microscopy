# Finding: diffraction is kinematic. Against a real Si [011] pattern there is no double diffraction, high orders are 46-279x too weak, and there is no diffuse background

**Team:** Gokul Krishna, Kartick Biswas, Abhishek Kumar, Khushal Girish Hatkar (Indian Institute of Science)
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (TEMVIEW_COMMIT)

## Reproduce

Real data: Si single crystal, SAED on [011], FEI Titan, 300 kV, nominal camera length 478 mm, Ceta binned 8x (`c1_trackB_realdata/crystal/0197 - Camera Ceta 480 mm.emd`). Twin at the profile fitted to that pattern (camLCal 1.0196, ellip 0.0150, ellipAng 46.0 deg):

```python
import json, numpy as np, temview_kit as tk
tem = tk.connect()
p = json.load(open("c1_trackB/trackB.profile.json")); tem.set_profile(p)
tem.set(mode="diff", specimen="si", kV=300, camera_length_mm=478, zone_axis=[0, 1, 1], dose=1e6)
twin = np.asarray(tem.acquire()["pattern"], float)
```
Full comparison: `python c1_trackB/load_emd.py; python c1_trackB/si_fit.py; python c1_trackB/twin_check.py; python c1_trackB/compare.py` (results in `c1_trackB/compare.json`, figure `c1_trackB/fig_compare.png`).

## What should happen (real data next to the twin)

| quantity | real Si [011] | twin |
|---|---|---|
| diamond-forbidden spots (002, 222, 442, 600, 622) | 16 of 62 indexed, 28 % of indexed intensity | 0 |
| intensity ratio real/twin by family | 111: 0.55, 220: 0.55, 311: 1.17, 440: 3.3, 533/444/711/551: 46-279 | (Spearman rank 0.98, 13 families) |
| background between spots / 111 peak | 2.4 % (g 0.33 1/A) to 0.2 % (1.5 1/A) | 1e-4 to 1e-10 |
| spot rms radius | 0.011 1/A | sub-pixel |
| Friedel median abs ln I(g)/I(-g) | 0.053 (31 pairs) | 0.0002 |

In [011], 002 = 111 + 1-11, so double diffraction fills it in any crystal thicker than a fraction of an extinction distance. This is textbook dynamical behaviour (e.g. Williams and Carter; Spence and Zuo). Multiple scattering also flattens the intensity distribution towards high orders. Inelastic (plasmon) and thermal diffuse scattering give a smooth background of order 1 % of strong spots.

## How much it matters

- Anyone indexing a real pattern against the twin sees "forbidden" spots in the data that the twin says cannot exist. Here they carry 28 % of the intensity. (F3 notes the twin is kinematically correct for Si.)
- Intensity-based work at high g (Debye-Waller factors, thickness, structure refinement) is off by one to two orders of magnitude.
- Background subtraction and detection thresholds tuned on the twin fail on real data.

## Suggested fix

In `js/sim.js` (diffraction around l.580-600: per-reflection two-beam excitation-error factor): an optional multislice or Bloch-wave pattern for crystals, or at least a second-order term coupling pairs of strong beams. Add a thickness-dependent TDS/plasmon background and a detector point-spread option. Combine with F1 (tabulated f_e).

Not separated with these data: the crystal thickness and Debye-Waller factor, so the explanation is qualitative. A multislice reference (abTEM) at a few thicknesses would make it quantitative.
