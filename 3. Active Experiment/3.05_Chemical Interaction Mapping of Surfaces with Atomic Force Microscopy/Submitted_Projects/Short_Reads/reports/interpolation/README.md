# Z-axis interpolation comparison

**English** | [中文](README_CN.md)

Reuses two CoPc dynamic sampling records, each 8×8×16 points with a 51.2 s dwell. Let t be equally spaced on [0,1], with Z equal to 30t or 30t² Å. With fixed XY bilinear interpolation and Sader–Jarvis inversion, we compute the near-field 0–5 Å frequency shift RMSE and the whole-range 0–30 Å potential reference RMSE over 200×200 lateral positions. In the CSV, power is the exponent of t, cubic is the not-a-knot cubic spline, and natural is the natural cubic spline.

| Spacing | Best near-field frequency shift | Best potential |
|---|---|---|
| Uniform | cubic, 0.51016 Hz | PCHIP, 5.31671 meV |
| Quadratic | Akima, 0.23181 Hz | Akima, 5.12684 meV |

With quadratic spacing, Akima lowers the near-field error by about 3.47% relative to PCHIP, but the potential error by only 0.33%. A single sample and a fixed measurement path are not enough to establish a generalisable advantage. The potential reference is the dense equilibrium signal processed with the same inversion method, so a common model bias exists. All results are in [rmse.csv](rmse.csv).

First build the matching cache with score1024.py in the root directory, then run the commands below. The comparison program reads only from the cache and stops if no match is found.

~~~powershell
.venv/Scripts/python.exe src/compare_interp.py
.venv/Scripts/python.exe -m unittest test_compare_interp
~~~
