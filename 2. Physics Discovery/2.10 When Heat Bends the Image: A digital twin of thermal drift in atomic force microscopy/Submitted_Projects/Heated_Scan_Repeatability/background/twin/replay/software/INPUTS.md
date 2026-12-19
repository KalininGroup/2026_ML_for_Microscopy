# Simulate a compatible scan

This is a forward model for synthetic or predeclared hypothetical inputs. Never pass private device files to an untrusted environment. The program reads local numerical files only. Data quality, topography stability and units must be established independently. It does not connect to a microscope.

## Stage programme

Provide a regular, non-symlink UTF-8 CSV under 32,000 bytes with [these two columns](inputs/standard/A.csv).

~~~csv
time_s,stage_rise_K
0,0
48,10
112,10
184,0
256,0
~~~

Enter 4–128 knots in strictly increasing integer seconds starting at zero, through at most 2,048 s. The stage level is the temperature rise relative to 20 °C. Begin and finish at zero rise. Provide monotone heating, one flat maximum lasting a positive time with a rise no greater than 30 K, and monotone cooling. A tail at zero and intermediate ramp knots are allowed. The program interpolates linearly **between** knots. The thermal coefficients are fixed. Do not treat a measured surface temperature as a stage boundary without establishing that model.

## Topography

Supply one regular, non-symlink NumPy v1/v2 .npy file. Use a finite C-order 2D little-endian float32 or float64 array of heights in **nanometres**. Both dimensions must be 4–1,024, magnitudes below 100,000 nm, total file size at most 9,000,000 bytes. No pickling, NPZ archive, omitted pixels, masked elements, trailing bytes or NaNs. For example, save an existing compatible array with `np.save("surface.npy", np.ascontiguousarray(height_nm, dtype="<f8"), allow_pickle=False)`.

Array columns increase to the right and rows increase upward. Array element [r,c] is at x = (c−(width−1)/2) × pitch, y = (r−(height−1)/2) × pitch. The origin is at the fitted grid center for both source surface and raster. The supplied 288² surface has 80 supporting pixels on each side of the 128² scan. Supply an independently known margin. Insufficient support causes refusal. Do not pad the field artificially. The reference in the report is the original topography sampled at each **nominal** scan position.

## Timed raster

Use the exact header below and a regular UTF-8 CSV no larger than 8,000,000 bytes. The first two actual rows of the supplied trajectory are shown.

~~~csv
row,column,time_s,x_nm,y_nm
0,0,96.0041015625,-1016,-1016
0,1,96.0123046875,-1000,-1016
~~~

- Give every nominal pixel exactly once in increasing time order. Use zero-based integer indices on a full rectangular grid with each dimension from 2 through 256. Start at row zero and progress by row. Each row may be a contiguous left-to-right or right-to-left trace.
- Use the same coordinate formula and pitch as above, now with the raster’s own dimensions. Use `--pitch-nm` for x and y spacing in the range .1 to 1,000 nm. Coordinates must agree to within 10⁻⁷ nm with the nominal grid. Times must lie inside the stage programme. Do not add rows for flyback or waiting. Their duration belongs in the timestamps.
- The timestamp is the effective instant of the height sample. A delay in the middle of a line can be represented by a gap. It provides no extra observations. No intra-dwell dynamics or distortion during retrace is inferred.

## Sensor options

The optional `--sensors SW NE` selects opposite corners. Choose one to four distinct labels from SW, SE, NW and NE. All four are reported if the option is omitted. The columns are readings in kelvins relative to ambient, even with sensor bias. The known forward physics uses all simulated thermal states internally. Limiting sensor output therefore does not turn this calculation into an externally verified estimator of unknown drift.

## Output contract

Use a **new folder outside this software directory** with an existing parent. An invalid input returns exit code 2. Retain the first error. Partial folders, missing hashes or rejected outputs are incomplete. Each rerun must use a fresh destination. Do not modify a completed demonstration and reinterpret the result under different assumptions.

| Record | Contents |
|---|---|
| setup.json | Input content hashes, code hashes, package versions, pitch, ambient, channel names, lags and biases. |
| response.csv | Stage boundary, modeled mount components, individual sensor readings and signed X/Y/Z translations at 1 Hz, including both endpoints. |
| response.npz | The same curves, all 40 thermal-state rises by column in the documented order, programme knots and sensor labels. |
| trajectory.csv | One row per pixel in acquisition order. Includes nominal X/Y, time, reference height, displaced height, their difference, lateral and vertical height contributions, and X/Y displacement. The vertical contribution is the Z displacement. |
| trajectory.npz | Corresponding arrays, reshaped into scan coordinates for display. Read with `np.load(path, allow_pickle=False)`. |
| checks.json | Stability rates as modal time constants, comparison with matrix exponential, energy residual and interpolation sensitivity. |
| metrics.json | Hold endpoint change, end state, path and image errors, timing, number of samples and cross term. Mean square error is computed before detrending across all acquired pixels. |
| numeric.sha256 | Content hashes of all seven records. A completed pair additionally contains comparison.json and pair.sha256. |

The plotting step reads trusted output folders only. It checks the saved hashes and writes shareable figures locally. No folder is uploaded. A checksum can detect later modification against a known digest. It is not evidence that a data source is authentic or a physical model is adequate.
