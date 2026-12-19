# Task 1.24 · Identity across voltage changes

[Blind test results](validation/README.md) · [Frozen protocol](validation/protocol.md) · [Inputs and hashes](validation/sources.csv) · [Previous first-field measurements](../tracking/README.md)

Each predictor consumes pairs of 256 × 256 current maps in acquisition order. It returns positions in native image coordinates and a mask of observed positions. Unsupported positions remain NaN. A column is a suggested track. Physical continuity through an invisible interval remains uncertain.

From this directory, with NumPy, SciPy and OpenCV installed, use the three-component vote specified before testing or inspect the two-component comparison.

```python
from geometry import candidate as geometry
from drift import candidate as drift
from fingerprint import candidate as fingerprint
from validation.integrate import integrate

# trace is an even-length array with shape (scans, 256, 256).
g = geometry.predict(trace)
d = drift.predict(trace)
f = fingerprint.predict(trace)
positions, observed = integrate([g, d, f])
two_positions, two_observed = integrate([g, d])
```

The ranked blind test used synthetic current maps only. The geometry method can also process equal-length opposite sweeps separately via `geometry.predict_sweeps(down, up)`. It linked fewer common sites than the standard concatenated input. The special call was scored separately.

Run `python3 validation/verify_tables.py` to check frozen candidate hashes, pooled counts and grouped intervals without private movies. The three-way comparison remains the primary result. Test any selection based on these results on fresh inputs before treating it as a confirmed improvement.
