# Reproducing the analysis

Run commands from the repository root. Python 3.12 was used for the CPU demo.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py --verify-results
python reproduce.py --demo
```

On Windows use `.venv\Scripts\activate` to activate the environment. If a numerical library starts too many threads, set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 2 before starting Python.

## Inspect a simulated curve

Open `runs/index.html` locally after `--demo`. No web server or notebook is required. The two opening figures use the same held-out simulated pixel (column 14, row 57, counting from 1). It was chosen to illustrate a missed dip. Select **Evenly spaced** and **Keep 30** to see the difference. The map shows absolute error in the late minimum. The table uses all four limits. The next-failure button is disabled if every test curve passes.

The simulation varies contact location, stiffness, withdrawal width and noise. It includes line offsets, damped oscillation and occasional secondary dips. These choices illustrate possible difficulties. No private curves or measured model parameters were used. The viewer is generated only for the simulation. An input CSV produces local arrays containing user data.

## What you can check here

* **Experimental arithmetic.** The nine CSV tables contain counts, byte totals, errors and scan medians. The verifier recomputes rates and cross-checks the paired outcomes. The tables cannot train a model or establish that the underlying measurements were correct.
* **Algorithm behaviour.** The demo generates a 64 × 64 surface, trains on 512 curves and compares equal reading budgets on held-out rows. It also tests a separate encoder trained on incomplete curves. Demo storage uses 32-bit force as input. It has a different denominator from the 16-bit instrument test.
* **Private verification.** The team checked all six map comparisons and all 15 adaptive storage packets against the recordings. The neural comparison used archived experiment results, including a scoring rerun with saved networks for the frequency test. The public release omits recordings, weights, instrument conversion and calibration. Real benchmark training cannot be repeated from the public files alone.

## Supply a force matrix

```sh
python reproduce.py --input /path/to/curves.csv --out runs/my-scan
```

Supply a headerless CSV with one complete, aligned cycle per row, in nN and in acquisition order. Use at least 513 finite rows and an even number of columns (at least 12). The second half must represent the relevant part of withdrawal for the dip metric to make sense. Each scan should use a common cycle length and settings. Do not give the program raw volts or rows sorted by position.

Each output NPZ contains held-out row indices, selected positions, restored curves and four errors in the [documented order](methods.md). Row and column numbers start at zero. At 1,024 or more rows and at most 256 columns the script also makes and checks a compression packet. Use trusted packets only. Decoding requires the same valid row count. Keep your inputs and generated files private.

To reconstruct a map with both directions available, put all forward rows first, then reverse rows in matching line order. For 256 × 256 pixels per direction and 150 readings per cycle, use the following Python calls.

```python
import numpy as np
from afm.benchmark import map_predictions, paired_counts, map_statistics, threshold_sweep

x = np.load("my_force_cycles.npy", allow_pickle=False)
pred = map_predictions(x, side=256, k=30, adaptive=True)
late_minimum = pred[:, 75:].min(axis=1).reshape(256, 256)
print(list(paired_counts(x, side=256, k=30)))
for row in map_statistics(x, side=256):
    print(row)
for row in threshold_sweep(x, side=256, k=50):
    print(row)
```

To compare another model, retain the split and selected positions from [benchmark.py](../afm/benchmark.py). Give it only the selected columns of the test matrix. Score with [metrics.py](../afm/metrics.py). Report how the training examples were chosen.

## Optional examples

```sh
python -m pip install torch
python reproduce.py --demo --neural
python reproduce.py --transfer
```

These train CPU models on simulations. The within-scan neural controls expect 150 columns. The frequency example generates four scans and excludes the 60 kHz simulation from training. See [example.py](../afm/example.py) for the settings schema. Force is in nN, travel in nm, stiffness in N/m, h and f0 in kHz, hz in Hz and Q dimensionless. For the notebook install Jupyter and Matplotlib and select the same environment. To regenerate the five transparent SVG figures from the simulator and summary tables, run `python -m figures.draw`.
