# Boundary diagnostic (labels and images only)

Fraction change (pp) if every label boundary moves by the given distance. Negative = erode (boundary moves into the carbide), positive = dilate.

| Region | Fraction (%) | ±0.1 µm | ±0.2 µm | ±0.4 µm |
|---|---|---|---|---|
| AsCast_Detail_Nital | 62.0 | -2.5 / +2.4 | -5.0 / +4.8 | -10.5 / +9.2 |
| AsCast_Detail_Vilella | 45.8 | -2.6 / +2.5 | -5.2 / +5.0 | -10.5 / +10.0 |
| AsCast_Overview_Nital | 41.1 | -0.0 / +0.0 | -1.5 / +1.5 | -4.2 / +4.1 |
| AsCast_Overview_Vilella | 32.5 | -0.0 / +0.0 | -2.0 / +2.0 | -5.5 / +5.4 |
| Q980_0h_WC_Detail_Nital | 41.7 | -1.9 / +1.9 | -3.9 / +3.9 | -7.8 / +7.9 |
| Q980_0h_WC_Detail_Vilella | 40.0 | -1.9 / +1.9 | -3.9 / +3.9 | -7.8 / +8.0 |
| Q980_0h_WC_Overview_Nital | 21.8 | -0.0 / +0.0 | -1.5 / +1.5 | -4.0 / +4.1 |
| Q980_0h_WC_Overview_Vilella | 26.6 | -0.0 / +0.0 | -1.6 / +1.6 | -4.3 / +4.4 |
| Q980_9h_AC_Detail_Nital | 27.8 | -0.9 / +0.9 | -1.8 / +1.8 | -3.5 / +3.7 |
| Q980_9h_AC_Detail_Vilella | 19.3 | -0.8 / +0.8 | -1.6 / +1.6 | -3.1 / +3.2 |
| Q980_9h_AC_Overview_Nital | 20.9 | -0.0 / +0.0 | -1.2 / +1.2 | -3.1 / +3.3 |
| Q980_9h_AC_Overview_Vilella | 21.6 | -0.0 / +0.0 | -1.2 / +1.2 | -3.2 / +3.3 |

Figure: `boundary_profiles.png` (mean grey level against signed distance to the label edge). Overview pixels are 0.104 µm, so a 0.1 µm shift is under one pixel there (shown as 0).
