# When heat bends the image: a digital twin of thermal drift in AFM

Microscopy Hackathon 3, Challenge 2.10 (Denis Alikin, University of Aveiro). Solo entry
by Sakibul Islam Sazzad, University of Central Florida.

**What it is.** A runnable twin that takes a stage temperature programme (heat, hold,
cool) and returns:
- the internal temperatures of seven instrument parts
- the readings of four virtual thermocouples on the holder, and a cantilever bending observable
- the x, y and z tip–sample displacement over time
- the AFM image that a raster scan would record with that drift

The programmes are JSON files kept separate from the model (`model.json`).

## Model (`model.json`, all parameters assumed, not calibrated)

- **Thermal network (7 nodes).** Heater block, sample holder, sample, scanner, head, frame
  and cantilever, coupled by 14 conductances to each other and to a 25 °C ambient. We use
  C dT/dt = −G T + P and discretise it exactly (matrix exponential, 1 s step). Time constants
  run from seconds (cantilever) through minutes (heater, holder) to tens of minutes (scanner,
  head, frame). That spread is why drift continues after the stage reaches its plateau.
- **Heater control.** A PI controller follows the setpoint using sensor S1, as a real stage
  does. Power is capped at 12 W, so fast ramps saturate and cooling is passive.
- **Mechanics.**
  - x, y, z drift is a linear sum of node temperature rises (nm/K per part, with signs for
    expanding toward or away from the tip).
  - Two non-linear terms: a clamp that slips laterally once the holder's thermal force
    exceeds a static-friction play (irreversible, so heating and cooling are not mirror
    images), and viscoelastic creep in z (τ = 25 min).
  - The scanner's lateral sensitivity rises 0.1 % per K. This is an image scale error, not a
    drift.
  - The cantilever bends 2.5 nm per K (z).
- **Sensors.**
  - S1 heater block, S2 holder centre, S3 holder clamp, S4 sample surface.
  - Each reads a weighted mix of node temperatures through a 3 s lag, with a fixed offset
    (±0.2 K), 0.03 K white noise and 0.01 K resolution.
  - None of them sees the scanner, head or frame directly.
- **Scan.** 2 × 2 µm, 256 × 256, 1 s trace + 1 s retrace per line (512 s per frame). Each
  pixel probes the surface at its scale-corrected, drift-shifted position at its own time.
  The z drift adds to the height. Lines are then median-levelled, as usual.

## Results

- **Thermal response (`figures/f1_twin_P1.png`).**
  - Nominal programme P1: 5 K/min to 80 °C, 40 min hold, cool.
  - At the plateau the holder stays at 66 °C and the scanner warms to 39 °C, still rising.
  - Peak drift is 0.85 µm in x, 0.26 µm in y and 2.2 µm in z.
- **Distorted scans (`f2_scans.png`).**
  - During the ramp one frame accumulates 524 nm of x drift and 156 nm of y drift: the
    lattice shears and particles move by ~0.5 µm.
  - At the start of the hold the frame still drifts 40 nm, and at the end of the hold 4 nm.
  - During cooling the drift reverses, at −259 nm per frame.
  - The scanner warm-up adds a +1.3 % scale error late in the hold (26 nm across the field).
  - The z drift shows up as a 1.3 µm line-offset staircase during the ramp. Line levelling
    removes it, together with any real slope.
- **Heating rate and hold (`f3_programmes.png`, `outputs/programmes.json`).**

  | Programme | Drift per frame at plateau | 10 min later | 30 min later | Settles below 1 nm/min after |
  |---|---|---|---|---|
  | 2 K/min | 59 nm | 7.7 nm | 4.5 nm | 12 min |
  | 5 K/min (P1) | 187 nm | 11.3 nm | 5.1 nm | 18 min |
  | 10 K/min | 383 nm | 18.2 nm | 5.5 nm | 22 min |
  | P2, held out | 274 nm | 67.5 nm | 5.7 nm | 24 min |

  - A faster ramp reaches the plateau sooner but drifts more once there.
  - Drift never falls below 0.2 nm/min within 40 min. With a 90 min hold it does so after
    88 min.
  - A 10 min hold never settles.
- **Repeated cycles.**
  - Three identical cycles.
  - The first leaves a +147 nm x offset, from clamp slip.
  - Cycles 2 and 3 then repeat each other to 0.13 nm RMS in x (0.10 nm in y, 0.32 nm in z),
    against 38 nm between cycles 1 and 2.
  - The direction and time course are reproducible once the clamp has settled. The first
    heating after mounting is the one to distrust.
- **Parameter sensitivity (`outputs/sensitivity.json`).**
  - Drift late in the hold is set by the slow parts. Halving the scanner heat capacity doubles
    it (5.9 → 11.6 nm per 10 min), and doubling the head's coefficient raises it to 29 nm.
  - Doubling the holder–scanner conductance makes drift 10 min into the hold six times larger
    (11 → 67 nm per frame).
  - The slip play changes only the permanent offset (146 → 86 or 30 nm).
- **Estimating hidden drift on the held-out programme P2 (`f4_estimation.png`).**

  | Estimator (RMSE x / y / z, nm) | whole run | hold |
  |---|---|---|
  | no correction | 675 / 187 / 1646 | 983 / 281 / 2457 |
  | uncalibrated twin + sensors (Kalman, parameters off by ~20 %) | 252 / 180 / 813 | 313 / 253 / 1025 |
  | sensor regression, fitted on P1 | 89 / 1.3 / 2.4 | 68 / 0.5 / 1.2 |
  | regression + one drift fix per frame | **20 / 4.5 / 4.0** | **19 / 3.0 / 5.6** |

  - A twin with roughly right parameters, run with the sensors alone, is still off by
    hundreds of nm. Its predictions need calibration.
  - One calibration run with measured drift (labels with 5 nm noise) lets four holder sensors
    and three low-pass filters predict y and z within a few nm on a programme they never saw.
    The drift is linear in temperatures that are low-pass functions of the same heater input.
  - The irreversible clamp slip (x) is not a function of temperature. Sensors miss it by
    ~70–90 nm. One drift fix per frame, for example from image registration, brings x to
    20 nm.
  - **Live scan correction.** Shifting each line by the live sensor estimate cuts the drift
    accumulated within a frame during ramps from 66 to 15 nm (x) and from 16 to 0.4 nm (y).
  - During the hold the native in-frame drift is only 5 nm, and the corrected frame is left
    with 15 nm of x error. So the correction should run only when the predicted rate is high.

**Limitations.** All parameters are assumed for illustration, not fitted to an instrument.
The mechanics are linear apart from the two named non-linear terms. The estimator tests are
twin-against-twin. Real instruments add air currents, piezo creep and hysteresis, and tip
wear. P2 was not used to set any parameter. The parameters were adjusted by looking at P1
only, so that drift continues into the hold.

## Reproduce

```bash
git clone https://github.com/SakibulIslamSazzad/mic3-afm-thermal-drift-twin
cd mic3-afm-thermal-drift-twin
pip install -r requirements.txt
python run_all.py          # under a minute on a CPU
```

| Script | Does |
|---|---|
| `s01_simulate.py [model] [outdir] [programmes] [seed]` | runs the twin for every programme in `programmes/` |
| `s02_scans.py` | reference and distorted 2 µm scans at five moments of P1 |
| `s03_programmes.py` | settling, frame drift, repeated cycles |
| `s04_estimate.py` | hidden-drift estimation and live correction on held-out P2 |
| `s05_figures.py` | `figures/f1`–`f4` |
| `s06_sensitivity.py` | four parameters × 0.5 and × 2 |

To try a new heating programme, add a JSON file to `programmes/` (segments: `to_C` with
`rate_K_per_min` or `minutes`, or `hold_minutes`) and rerun `s01_simulate.py`. The model
file is not touched. `thermal_drift_twin.ipynb` shows the results.

## Video

`video/mic3_afm_thermal_drift_video.mp4`, a narrated summary.

MIT License.
