# Probe bulk background and local residual separation

**English** | [中文](README_CN.md)

Run .venv/Scripts/python.exe src/full_reference.py to generate the reference field, then run .venv/Scripts/python.exe src/separation_study.py. The test command is .venv/Scripts/python.exe -m unittest test_separation_study.

separate(u, method) takes a (y,x,z) potential on an equally spaced XY grid with at least 4 points laterally in each direction, and returns the local residual and the background in the same units. Each layer is processed independently, assuming that the local interaction in the reference region is weak. corner keeps the common median of the four corner pixels of each layer. plane takes the median of each of the four corner patches and fits an affine plane by least squares with equal weights at the patch centres. perimeter additionally includes the patches at one quarter and three quarters of each of the four edges. The patch width and height are about 7.5% of the corresponding axis length, at least one pixel. It is recommended to reconstruct the dense XY grid first and then separate; at low resolution the patches may overlap.

## Known ground truth

The [12 results](synthetic.csv) use a 65×65×51 grid, normalised XY range ±1, height 0–5 Å. The simulation superimposes a central local component on a slowly varying background, and all cases reuse the same Gaussian noise with standard deviation 0.6 meV, seed 42. The table below gives the RMSE of the local residual relative to the known tip component, in meV.

| Scenario | corner | plane | perimeter |
|---|---:|---:|---:|
| Flat | 0.606 | 0.608 | 0.604 |
| Tilted | 4.833 | 0.610 | 0.604 |
| Quadratic surface | 6.393 | 6.396 | 4.350 |
| Local contamination at corners | 7.539 | 8.031 | 3.118 |

The plane model can explain a tilted background but misses curvature. If there is local structure at the corners, the twelve-patch model is still affected by bias.

## CoPc full-resolution diagnosis

The [three background models](copc.csv) use the native 200×200×3001 SJ potential reference field. The regions in the middle of the four edges that did not take part in the fit serve as check regions, with normalised coordinates satisfying: absolute value of one axis greater than 0.90 and absolute value of the other axis less than 0.18. The held-out edge local residual RMS is 5.339, 5.349 and 4.993 meV for corner, plane and perimeter respectively. The whole-domain RMS difference between the perimeter and old-baseline local residuals is 0.969 meV. If the edges also contain real local interactions, the lower residual may come from over-subtraction. This check can only measure the sensitivity of the separation to the background assumption; it cannot verify the real Apex/Bulk attribution. Real samples still require independent physical constraints.
