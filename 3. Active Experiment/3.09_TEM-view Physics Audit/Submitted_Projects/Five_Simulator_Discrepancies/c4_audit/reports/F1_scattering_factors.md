# Finding: the electron scattering factor `fElec` is off by -81 % to +60 % from Peng 1996, and the extinction distance hides it with a fudge constant

**Team:** Gokul Krishna, Kartick Biswas, Abhishek Kumar, Khushal Girish Hatkar (Indian Institute of Science)
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (TEMVIEW_COMMIT)

## Reproduce

`fElec` is not exposed through `temview_kit`, so it is read directly from `js/physics.js` with Node (Debye-Waller factor stripped so only f_e is compared), then compared with Peng 1996 as shipped in abTEM 1.1.0:

```
node c4_audit/probe2.mjs > c4_audit/twin_f.json     # P.fElec(Z, s) / exp(-0.4 s^2), s = sin(theta)/lambda
python c4_audit/ref_f.py                            # PengParametrization().scattering_factor(el)(s), ratio table
python c4_audit/ref_xi.py                           # two-beam extinction distances with Peng f_e
```

The consequence is visible through the kit in diffraction intensities (`tem.set(mode="diff", specimen="si", kV=200, zone_axis=[0,1,1])`) and in extinction-thickness behaviour.

## What should happen

f_e(s) should follow a tabulated parametrisation (Peng 1996, Lobato 2014, Kirkland). Convention checked: C f_e(0.2) = 1.3 A in both. Twin / Peng ratio:

| s (1/A) | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 | 1.2 |
|---|---|---|---|---|---|---|---|
| C | 0.56 | 0.78 | 0.94 | 1.00 | 0.87 | 0.44 | 0.19 |
| O | 0.89 | 1.08 | 1.18 | 1.18 | 0.93 | 0.45 | 0.19 |
| Si | 0.48 | 0.83 | 1.09 | 1.21 | 1.07 | 0.54 | 0.23 |
| Ti | 0.47 | 0.89 | 1.13 | 1.19 | 0.98 | 0.48 | 0.22 |
| Sr | 0.49 | 1.05 | 1.31 | 1.37 | 1.12 | 0.57 | 0.27 |
| Au | 1.12 | 1.44 | 1.60 | 1.59 | 1.26 | 0.63 | 0.31 |

Light-element f(0), which sets the mean inner potential (V0 = 47.88 F(0)/Vc), is about half the reference (Si: 2.8 A vs 5.8 A).

Extinction distances, 200 kV, no absorption (twin vs the same two-beam formula with Peng f_e): Au 111 17.9 vs 23.9 nm (-25 %), Au 200 18.8 vs 25.1 nm, Si 111 117 vs 98.5 nm (+19 %), Si 220 96 vs 93.8, Si 400 122 vs 118.8, SrTiO3 110 81 vs 82, SrTiO3 100 1188 vs 3217 nm (2.7x, a near-cancelling reflection). The code comment says xi = pi Vc / (lambda gamma F), but the code uses 3.7 instead of pi, "calibrated to Au(111) = 18 nm". That calibration hides the f_e error for Au but not for the other elements.

## How much it matters

- Who notices: a student comparing Au and Si spot intensities, anyone measuring thickness from extinction contours or thickness fringes, and anyone computing a mean inner potential (holography phase).
- Size: 20-25 % in extinction distance, about a factor of 2 in V0 for light elements, and up to 5x in f_e at high angle (s = 1.2 1/A). The code comment "adequate for trends" holds only at mid s.

## Suggested fix

In `js/physics.js`: replace `fElec` (around l.126) with a tabulated parametrisation (Peng or Lobato, a few Gaussians per element), keep the Debye-Waller factor separate per element, and use pi instead of 3.7 in `extinction` (around l.137).
