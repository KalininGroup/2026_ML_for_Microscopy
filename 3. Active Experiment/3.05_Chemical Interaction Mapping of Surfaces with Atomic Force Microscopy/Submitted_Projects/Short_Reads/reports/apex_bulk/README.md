# P9 · Separating Tip Apex and Bulk Tip Contributions

**English** | [中文](README_CN.md)

The task asks to "distinguish interactions at the tip apex from contributions of the bulk tip". So far we used only the median of the four corners as background, which is merely an operational definition. This stage uses the tunnelling-current prescan (P7) as an "apex marker" to give a physically grounded separation method validated on synthetic data.

## Definitions

- **Bulk tip B(x,y,z)**: the part that is smooth in XY, including the long-range interaction of the macroscopic tip and its interaction with the substrate and the whole molecule. At each height it is represented by a low-order polynomial c₀(z) + c₁y + c₂x (with quadratic terms where necessary), allowing sample tilt and slow lateral variation.
- **Tip apex A = U − B**: the atomic-scale, localised part, i.e. the interaction between the last few atoms of the tip and the molecule. It should be short-range and consistent with the tunnelling-current position.

## Method ([apex_bulk.py](../../src/apex_bulk.py))

1. **Choose background positions from the current.** Current comes only from the apex and decays exponentially with distance. In the Z = 0 prescan map, the 15% of pixels with the lowest current are where the apex can "see" only the bare substrate. This is equivalent to the common literature practice of subtracting the off-molecule signal from the on-molecule signal, except that the off-molecule region is determined by the physical signal instead of being fixed at the four corners.
2. **Choose the background shape by cross-validation.** At these background positions, run 5-fold cross-validation to choose between a plane and a quadratic surface, then fit height by height with robust weighted least squares.
3. **Estimate uncertainty with multiple quantiles.** Background quantiles of 5%, 10%, 15%, 20% and 30% are each used for one separation; the mean is taken as the result, and the standard deviation as the uncertainty due to "background selection".

## Synthetic data validation ([synthetic.csv](synthetic.csv))

Both parts of the synthetic data are known: the apex is a sum of Morse potentials of a phthalocyanine-like molecule of 21 atoms, with a near-surface RMS of about 26 meV; the bulk part is −900 meV·exp(−z/6 Å), optionally with tilt or curvature; the current is generated as exp(−2.2 r). The table below gives the RMSE of the near-surface (Z ≤ 3 Å) apex component, in meV.

| Case | Four-corner median (old default) | Perimeter plane | Current positions + plane | **Current positions + cross-validated order (P9)** |
|---|---:|---:|---:|---:|
| Molecule centred | 0.02 | 0.27 | 0.12 | 0.27 |
| Centred + tilt | 37.5 | 0.31 | 0.12 | 0.27 |
| Molecule at corner + tilt | 41.8 | 13.1 | 0.00 | **0.00** |
| Molecule at edge + tilt | 37.5 | 5.6 | 0.00 | **0.00** |
| Corner + tilt + 1 meV noise | 41.9 | 13.2 | 1.02 | **1.02** |
| Centred + tilt + curvature | 74.1 | 44.8 | 44.4 | **0.27** |
| Corner + tilt + curvature | 87.3 | 52.2 | 38.4 | **0.00** |

In all cases the P9 error is within about 1 meV; with 1 meV noise it is 1.02 meV, i.e. the noise level. Methods with fixed positions fail once there is tilt, a molecule near an edge or corner, or background curvature. Note that the synthetic bulk part here happens to be polynomial, which favours P9.

## CoPc results ([copc_summary.csv](copc_summary.csv))

![copc](copc_apex_bulk.png)

The inputs are only products of the scan itself: a 64×64 current prescan (0.72 s), and the 16×32 P5 trajectory at a 25.6 s budget, reconstructed with a wide GP onto a 40×40 lateral grid. The comparison target is the result of the same separation applied to dense smoothed data.

| Quantity | Value |
|---|---:|
| Mean potential of the bulk tip at Z = 0 | −868 meV |
| Lateral RMS of the apex component at Z = 0 | 26.3 meV, about 3% of \|U\| |
| Decay length of the apex component (0–4 Å) | 1.03 Å reconstructed, 1.18 Å dense data |
| Apex component difference between reconstruction and dense data, Z ≤ 3 Å | **1.69 meV** |
| Bulk component difference between reconstruction and dense data, all Z | 0.18 meV |
| Uncertainty from background selection, Z ≤ 3 Å | 1.46 meV (all 0.46 meV) |
| Apex component difference between four-corner method and P9 on dense data, Z ≤ 3 Å | 11.1 meV |
| Correlation coefficient between apex component (Z = 0) and log I | −0.85 |

Interpretation:

- About 97% of the potential comes from the bulk tip, which is smooth in XY and extends from 0 at 30 Å to −868 meV. The apex component is only a few tens of meV, confined to the cross-shaped structure of the molecule, and decays rapidly with a length of about 1 Å. This matches the typical difference between short-range chemical or Pauli interactions and long-range van der Waals interactions.
- A 25.6 s scan is enough to recover the apex component to within 1.7 meV, comparable to the uncertainty of the background selection itself (1.5 meV).
- On CoPc, cross-validation chose the quadratic surface; the bulk component is slightly lower above the molecule, with a correlation of −0.74 with the current. This means the long-range interaction between the bulk tip and the whole molecule is itself centred on the molecule and laterally broad. By definition it belongs to the bulk part, not the apex. If a plane background were used instead, this part would be counted as apex, so the uncertainty given in the report covers only the choice of background quantile, not the definitional choice of "plane or quadratic".
- On the uncertainty map, the upper edge is largest, because there are the fewest background positions there and the quadratic surface must extrapolate.

## Limitations

- This is an operational definition based on lateral scale and interaction range. Periodic fluctuations of the substrate atoms, if also atomic-scale laterally, would be counted as apex.
- There is only one sample and no independent information on the real tip shape. Extrapolating the bulk part with a far-field power-law fit is unstable (the same data extrapolated to Z = 0 gives −1031 to −2126 meV), so it was not adopted.
- Current readout at 0.1 ms/point holds only in the simulator.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/prescan.py
.venv/Scripts/python.exe src/apex_bulk_study.py
.venv/Scripts/python.exe -m unittest test_apex_bulk
~~~
