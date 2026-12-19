# 2.10 · When heat bends the AFM image

**The peak displacement was 95.459 nm in both simulated scans. Extending the hold from 64 to 112 seconds increased image height RMS error from 2.832 to 3.515 nm.** An AFM operator choosing between heating schedules can inspect where the tip will land during each line, including the parts of the image that a single peak value misses.

[Open the offline scan viewer](review.html) · [Compare both maps](replay/plots/height-maps.png) · [Check the model](replay/software/METHOD.md) · [Inspect the numerical evidence](replay/RESULTS.md)

Start at row 64, column 64. Toggle between scans A and B. The nominal site is (8, 8) nm at 176.529 s in both runs. The indicated height changes from 2.038 to 5.535 nm even though the reference at that site stays at 2.426 nm. In B, lateral resampling contributes −0.150 nm and vertical offset adds 3.258 nm. The two effects partly cancel. The viewer uses the original per-pixel data and shows absolute heights without flattening. Indices start at zero.

![The same reference surface, both distorted rasters and their signed height errors](replay/plots/height-maps.png)

## What changed?

Both synthetic runs start at 20 °C. The stage rises by 10 K over 48 seconds, holds and then cools over 72 seconds. A starts cooling at 112 seconds. B starts cooling at 160 seconds. The two schedules, device and test surface were fixed before the original simulations. B was kept separate from model setup until A was complete. There was no fitting or training. This pair represents one hypothetical device with two thermal histories.

| Whole scan | A · 64 s hold | B · 112 s hold |
|---|---:|---:|
| Height error RMS, nm | **2.832** | **3.515** |
| Height error from lateral drift, RMS in nm | 1.323 | 1.537 |
| Vertical offset RMS, nm | 2.525 | 3.227 |
| Relative XYZ displacement RMS, nm | 50.656 | 59.956 |
| Peak relative XYZ displacement, nm | 95.459 | 95.459 |
| Net motion between start and end of hold, nm | 4.532 | 24.282 |

The first 1,658 samples agree because the programmes have yet to diverge. The two distorted images differ by 2.255 nm RMS. The increase in their respective RMS errors against the reference is 0.683 nm. These quantities answer different questions. A shorter hold helped on this particular device, specimen and raster. The example cannot establish a generally preferred hold duration.

[Compare the temperature and XYZ histories](replay/plots/compare.png) · [Run A with sensors](replay/plots/response-A.png) · [Run B with sensors](replay/plots/response-B.png) · [Separate the height contributions](replay/plots/height-components.png) · [View the supporting mechanics](replay/plateau/hold.png)

## Run it offline

Keep this directory intact. The viewer opens as a local file in a browser. Its sliders use JavaScript and its linked images and tables use relative paths. The static figures work without scripts. No server, microscope, user account or network service is needed.

Run commands from the folder containing this README. Use an existing CPython 3.12 environment with NumPy, SciPy and Matplotlib. The [pinned versions](replay/software/requirements.txt) and [optional offline setup](replay/software/README.md) document the original environment. Keep Python assertions enabled. Each simulation requires a fresh output directory with an existing parent. The examples below assume a writable working directory.

**Verify the saved records and exercise the complete single-scan workflow on six pixels.** This does not recalculate either example scan.

~~~sh
python -IB smoke.py
~~~

**Reproduce the two original scans in order and generate plots and an interactive report.** This command performs two new deterministic forward solves in the new folder. It leaves the supplied records intact.

~~~sh
python -IB run.py demo --out pair-results
~~~

Open `pair-results/review.html` and compare `pair-results/numeric/comparison.json` with the [archived comparison](replay/numeric/comparison.json). Floating-point rounding and rendered fonts can vary across environments.

**Try your own heating rate or hold.** Edit [examples/heater.csv](examples/heater.csv), an editable copy of A. For example, change the second row of numbers from `48,10` to `32,10` to reach the same peak earlier while leaving the cooling start unchanged. That edit changes both the ramp rate and the hold length. To isolate the ramp rate, shift the cooling start and end by the same −16 seconds, leaving the final zero-rise time at 256 seconds. The fixed raster still begins at 96 seconds.

~~~sh
python -IB run.py scan --programme examples/heater.csv --out my-scan
~~~

Open `my-scan/review.html`. The scan uses the supplied padded surface, 16 nm square pixels, timed raster and four probes unless you override them. The same command accepts compatible local inputs.

~~~sh
python -IB run.py scan --programme heater.csv --surface surface.npy \
    --raster raster.csv --pitch-nm 16 --sensors SW SE NW NE --out custom-results
~~~

| Input | Required information |
|---|---|
| [Heater CSV](examples/heater.csv) | Columns `time_s,stage_rise_K`. Increasing integer seconds from 0 to at most 2,048. Begin at zero, heat monotonically to a positive rise of at most 30 K, hold, then cool monotonically back to zero. The final time must cover the last sample. |
| [Surface NPY](replay/software/inputs/standard/surface.npy) | Finite 2D C-order little-endian float32 or float64 heights in nm. Include known topography beyond the scan area. The model refuses to invent an edge outside the supplied support. |
| [Raster CSV](replay/software/inputs/standard/raster.csv) | Columns `row,column,time_s,x_nm,y_nm`. One timestamp per site in acquisition order, including gaps for flyback. Each line can run in either direction. The centered XY grid shares the surface pitch. |
| Holder sensors | Choose one to four different corners from SW, SE, NW and NE. Changing the reported channels leaves the physical forward solution unchanged. |

See [full validation rules and file layouts](replay/software/INPUTS.md). Invalid inputs or insufficient border support stop the run. An output directory without `COMPLETE.sha256` is incomplete. Use a new path after fixing the problem. Keep output directories separate from `replay/`.

Each completed run contains the report, PNG and SVG figures in `plots/`, and numerical records in `numeric/`. A pair has separate A and B subfolders. Use `response.csv` for the four thermometer channels and model XYZ at 1 Hz, `trajectory.csv` for pixel-time values, and `response.npz` for all 40 temperature states. At each pixel `vertical_effect_nm` is the simulated Z displacement. The `dx_nm` and `dy_nm` fields are the lateral components. Use the JSON files for numerical checks, inputs, source hashes and summary measurements.

## What the model assumes

- A 4 × 9 holder exchanges heat with a prescribed stage, the room, two unequal supports, a scanner head and a mount. The system starts in equilibrium. All capacities, conductances and mechanical sensitivities are assumed. None were calibrated from a microscope.
- Four corner probes sample at 1 Hz with fixed lag and bias. The recorded temperatures are rises in K relative to 20 °C. Random electronics noise is set to zero. Sensor readings are outputs of the known model. They do not determine unknown mechanical coefficients.
- Six signed thermal contributions give quasistatic relative XYZ translation. For a static surface H, the indicated height is `H(x + dx, y + dy) + dz`. A positive dx samples farther right and a positive dz adds height. No deformation of the specimen, tip convolution, cantilever signal, finite feedback bandwidth or intra-pixel averaging is modeled.
- The supplied scan has a 96 s wait followed by 128 lines of 1.05 s forward trace and 0.20 s retrace. The total is **256 s and 16,384 height samples**. Each displacement is evaluated at its pixel time. The scan contains no reference marker, visit, survey, fitted shift or feedback correction.

The separate optional controller study adds paid position references and uses its own clocks, device distribution and success criteria. Its 272 s and 19,267 positions per attempt include interruptions. Its success rates cannot be compared directly with these two uninterrupted scans. This viewer makes no claim about controller performance. Before using any timing recommendation on an instrument, independently establish the mechanical transfer, timing, stable border and feedback response. Decline a physical interpretation when these are unknown.

[Verification and provenance](VERIFICATION.md) · [Original method and equations](replay/software/METHOD.md) · [Assumptions and credits](replay/software/NOTICE.md)
