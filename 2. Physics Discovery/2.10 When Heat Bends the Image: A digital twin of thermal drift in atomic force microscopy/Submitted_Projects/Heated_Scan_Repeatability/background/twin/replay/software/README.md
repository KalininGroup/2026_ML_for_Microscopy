# A forward model for thermally distorted AFM images

**Question.** Can a nominal stage temperature tell us when a scan is stable? This example follows heat in a synthetic holder and mount, calculates three components of relative motion, and samples one static surface at the exact pixel times. Four virtual thermometers occupy the corners of the holder. The scripts generate a trajectory and signed height errors for one scan at a time. They never send device commands.

## Run a private copy

Use the folder containing this README as your working directory. The tested environment is CPython 3.12.12 on Apple silicon with [the pinned dependencies](requirements.txt). Use an existing compatible environment. With a local directory of compatible wheels, an isolated setup would be

~~~sh
python3.12 -m venv ../thermal-env
. ../thermal-env/bin/activate
python -m pip install --no-index --find-links "${WHEELHOUSE:?}" -r requirements.txt
python -m pip check
~~~

No download is performed by this code. Numerical calculations need NumPy and SciPy. Plotting additionally needs Matplotlib and its dependencies. Keep assertions enabled. For the two predetermined programmes run

~~~sh
python -IB test_twin.py
python -IB twin.py demo --out ../pair-results
python -IB twin.py plot --results ../pair-results --out ../pair-plots
~~~

Use new output directories outside this software folder. Never overwrite an earlier result. The software refuses missing file parents, invalid schedules, insufficient surface support, repeated positions, unknown column headers or incomplete records. It cannot detect incorrectly declared units or prove the model applies. A plot-only rerun can use an existing trusted numeric result folder and a new plot destination. The first Matplotlib invocation can take several seconds while building a temporary font cache.

The two [prescribed inputs](inputs/standard/) throw away no target pixels. Both rise by 10 K in 48 s, cool in 72 s, and finish at 256 s. A holds at the peak for 64 s. B holds for 112 s and was kept out of model setup. The code checks the common time prefix before comparing the images. B uses the same surface, device and trajectory. Treat this as a paired illustration on one hypothetical instrument. It supplies neither an independent specimen validation nor a performance estimate for a correction algorithm.

The reference is a hand-defined 288² topography with a smooth terrace, ellipses, pits and background texture. There are no seeds, external image inputs or learned parameters in the supplied example. [Regenerate the input files](example_inputs.py) only if needed, into a fresh folder, with `python -IB example_inputs.py --out ../regenerated-inputs`. The paired demonstration reads the pinned originals. Use the single-input command to inspect a different compatible set.

## Supply your own compatible inputs

~~~sh
python -IB twin.py run --programme inputs/standard/A.csv \
  --surface inputs/standard/surface.npy --raster inputs/standard/raster.csv \
  --pitch-nm 16 --sensors SW SE NW NE --out ../one-scan
python -IB twin.py plot --results ../one-scan --out ../one-plot
~~~

Replace all three paths with your local files and specify their pitch. The single-input route uses the same forward solver, thermal coefficients and numerical checks. [File layouts, bounds and outputs](INPUTS.md) · [Equations, units and boundary conditions](METHOD.md). Do not treat a measured sample temperature as the heater programme or assume the fixed device model applies to a real holder.

## Read the outputs

- Start with **height-maps.png**. The reference and simulated raster share color limits. Red on the signed error map means the indicated height exceeds the height at the commanded site.
- **height-components.png** separates lateral resampling from vertical displacement. Their signed sum is the image error. Their RMS values cannot simply be added.
- **response-A.png** and **response-B.png** show the programmed stage rise, internal temperatures, four sensor readings and XYZ response. In the single-input command the analogous file is **response-custom.png**. The temperature channels include known lag and bias. They are outputs of a model with known parameters, not observations used to fit those parameters.
- **compare.png** plots both programmes on common axes when a pair is available. A constant stage target can coexist with continuing drift. Check the actual scan times and the direction of motion before interpreting a change in apparent height.
- **response.csv**, **trajectory.csv**, **checks.json** and **metrics.json** supply numeric records. A valid numerical run must include numeric.sha256. Check both runs before using comparison.json. Preserve numeric records for comparisons between machines, since rendered fonts and binary encodings can vary.

The challenge is [2.10, When Heat Bends the Image](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy), proposed by Denis Alikin, University of Aveiro. This project’s synthetic equations and raster conventions build on the team's previous simulation work. Codex assisted with design, implementation and analysis. No organizer software, private scan or laboratory result is distributed here. [Credits and limitations](NOTICE.md).
