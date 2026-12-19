# Microscopy-Hackathon-Three-18-Dec-2026-


# ThermoTwin-AFM
## Predictive Modelling of Thermally Induced Tip–Sample Drift and Image Distortion in Atomic Force Microscopy

**Challenge:** 2.10  
**Status:** Reproducible simulation prototype / computational proof-of-concept  
**Evidence boundary:** Default plant parameters, sensor signals and specimen data are synthetic and illustrative. This project has not been calibrated or validated against a physical AFM.

## What it demonstrates
1. Configurable heating, hold, cooling and relaxation.
2. Three-node lumped thermal network (stage, holder, mount), bounded PI heater control and RK4 integration.
3. Four synthetic temperature channels with assumed observation matrix, offsets and Gaussian noise.
4. Offset-corrected Moore–Penrose pseudoinverse least-squares state reconstruction.
5. Effective relative X/Y/Z displacement plus one first-order memory state.
6. Time-aware serpentine raster rendering with lateral drift and Z contribution to synthetic height.
7. Reproducible figures, CSV outputs, feature-shift table and JSON metrics.

## Quick start
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python run_all.py
```

Outputs are written to `results/`.

## Jupyter notebook
```bash
python -m pip install jupyter
jupyter lab
```
Open `ThermoTwin_AFM_Analysis.ipynb` and run all cells from the project root. The notebook calls the same runner and reads the generated outputs; it does not maintain a second implementation of the model.

## Default run and results
- Time step: 0.1 s
- Programmed thermal cycle: 450 s
- Relaxation tail: 800 s
- Scan duration: 320 s; line time: 2.5 s
- Four simulated channels; sensor noise σ = 0.02 K
- Observation matrix rank: 3; condition number: 2.146

Final simulated temperature rise above ambient:
- Stage: 0.0399 K
- Holder: 0.0505 K
- Mount: 0.0435 K

| Feature | Visit time (s) | X shift (nm) | Y shift (nm) | Z contribution (nm) |
|---:|---:|---:|---:|---:|
| 1 | 75.55 | 6.16 | -2.62 | 5.57 |
| 2 | 191.27 | 17.69 | -7.58 | 23.38 |
| 3 | 111.94 | 11.18 | -4.79 | 11.43 |
| 4 | 257.02 | 20.15 | -8.54 | 29.98 |

These are synthetic model outputs at feature scan-visit times, not measured AFM performance.

## Model equations
Sensor observations: `y(t) = H x(t) + b + ε(t)`  
Least-squares estimate: `x_hat(t) = H⁺ [y(t) − b]`  
Effective displacement: `d(t) = B x(t) + g q(t)`, where `q` is a first-order memory state.

The sensor matrix, offsets, noise and effective displacement coefficients are assumed. The estimator is not a calibrated Kalman filter.

## Repository structure
- `thermoafm_mvp.py` — core simulation
- `run_all.py` — reproducible default run
- `tests/` — software/invariant tests
- `results/` — figures, configuration, metrics, time series and feature shifts
- `ThermoTwin_AFM_Analysis.ipynb` — executable analysis notebook
- `ThermoTwin_AFM_Competition_Presentation.pptx` — competition slides
- `MODEL_CARD.md` — model scope and limitations
- `requirements.txt` — dependencies

## Verification
The supplied test suite reports **7 passed** in the checked environment. These tests cover selected software and numerical invariants; they do not establish physical accuracy.

## Limitations
- Parameters, sensors, offsets, noise, displacement coefficients and specimen are illustrative, not calibrated.
- The thermal network is spatially lumped and omits detailed gradients and additional heat paths.
- One memory state does not represent general hysteresis.
- The noise band excludes parameter and structural-model uncertainty.
- Z drift is added to the synthetic height channel; real AFM feedback dynamics are not modelled.
- No physical AFM data, independent virtual-plant benchmark or held-out experimental prediction is included.

## Next validation milestones
1. Build a distinct virtual plant with different thermal topology and sensor imperfections.
2. Tune the reduced-order twin on selected programmes and test on a genuinely held-out programme.
3. Compare drift RMSE, maximum error and feature-location error against simple baselines.
4. Quantify parameter identifiability and uncertainty.
5. Calibrate using synchronized thermal and displacement measurements on a physical AFM.
6. Evaluate shadow-mode prediction before any operator-approved compensation.

## Product direction
The longer-term concept is an AFM thermal-drift monitoring and prediction layer. Instrument integration and compensation are future stages requiring physical calibration, prospective validation, safety controls and compatibility testing.

