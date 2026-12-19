# Assumptions, Scope and Limitations

**Project:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy  
**Challenge:** 2.10 (team MTC) · **Status:** synthetic digital twin, illustrative assumed parameters, **no experimental calibration**

---

## 1. Scientific integrity statement

- The model is a **synthetic, reduced-order digital twin**. All inputs (heating programmes and reference surface) are synthetic and generated in this repository.
- **No experimental AFM data, manufacturer calibration data, or measured thermal/expansion coefficients were used.**
- **No parameter was fitted, tuned, optimised or selected** against any measured dataset. The nominal, held-out and sweep programmes were all written as scripted synthetic scenarios after the illustrative parameter set was fixed in `configs/model.json`.
- The held-out programme (`configs/programmes/heldout.json`) was never used to fit, tune or select model parameters. Because no fitting exists anywhere in the code, held-out evaluation is a separate independent execution under the same fixed illustrative parameters, not a test of experimental generalisation.
- No deep learning, no paid API/model, no external network resource, and no full AFM instrument simulation were used.
- All reported numbers come from executed code in this repository (`results/`, figures generated from `results/figure_data/`).

---

## 2. Components and effects represented

| Component / effect | Representation | Status of parameters |
| --- | --- | --- |
| Stage heating programme | Prescribed piecewise-linear `T_prog(t)` in separate JSON, coupled to stage node via finite conductance `g_drive` | Synthetic prescribed input |
| Heater / stage thermal mass | Lumped node `stage`, C = 18 J/K, driven with a finite conductance (2.0 W/K), weakly coupled to neighbours | Assumed |
| Sample + holder thermal response | Lumped node `holder`, C = 30 J/K, coupled to stage, scanner and ambient | Assumed |
| Scanner / cantilever thermal environment | Lumped node `scanner`, C = 2 J/K, fast mode with weak couplings | Assumed |
| Ambient enclosure / support | Lumped node `ambient`, C = 80 J/K, weak leak to fixed 25 °C environment | Assumed |
| Multi-time-constant lag and plateau drift | Exact linear RC dynamics with τ = 7.73, 13.11, 108.23, 495.05 s | Emerges from assumed C, G |
| Relative tip–sample displacement | Instantaneous linear map `d = B θ` with effective lever-arm/expansion coefficients in µm/K | Assumed illustrative `B` |
| Virtual holder temperature sensors | 4 channels: convex node-weight mixtures + additive stationary AR(1) readout noise | Weights, σ, ρ, seeds assumed |
| Reference topography | Deterministic synthetic surface with step, lattice patch, particles, ridge, ripples and seeded roughness | Synthetic design choice |
| Raster scan distortion | Timed trace-only 256×256 raster; cubic-spline sampling at apparent coordinates `(x−dx, y−dy)` + `dz(t)` | Scan design choice |
| Sensor noise entry | Additive only at readout; no feedback into thermal states, drift or image | Modelled mechanism |

---

## 3. Effects and instrument physics NOT represented

- No 3-D geometry, spatial temperature gradients or finite-element heat conduction.
- No temperature-dependent heat capacities, conductances, expansion coefficients or radiative losses; the model is linear time-invariant.
- No latent heat, phase transitions, convection fields, air currents, acoustic noise or humidity effects.
- No scanner creep, hysteresis, resonance, cross-coupling, non-orthogonality, actuator nonlinearity or z-feedback dynamics; no PI control loop; no setpoint/force/tip–sample interaction physics.
- No retrace image, tip convolution, feedback tracking error, drift-dependent tip–sample interaction, or real-time drift correction.
- No sensor self-heating, thermal contact resistance at sensor mounting beyond the effective convex weights, quantization, drift/offset/bias calibration or correlated noise between channels. Sensor noise is independent across channels (distinct seeds) and stationary.
- No mechanical inertia/lag between thermal state and displacement (`d = B θ` is instantaneous). In a real instrument, mechanical modes and controller dynamics would add frequency-dependent response.
- No full AFM instrument twin. This is a reduced thermal-drift and raster-distortion model.

---

## 4. Parameter status and assumptions (all illustrative)

| Parameter group | Values | Status | Why chosen |
| --- | --- | --- | --- |
| Node heat capacities | 18, 30, 2, 80 J/K | **Assumed / illustrative** | Produce four distinct time scales (7.7–495 s) with modest lumped values |
| Conductances | 0.02–0.25 W/K internal; drive 2.0 W/K; leak 0.08 W/K | **Assumed / illustrative** | Smooth multi-exponential response and incomplete equilibration during a 300 s hold |
| Ambient temperature | 25.0 °C | **Assumed** | Convenient room-temperature baseline |
| Thermomechanical B coefficients | x: [0.006, 0.095, −0.125, 0.020] µm/K; y: [0.004, 0.070, −0.090, 0.014] µm/K; z: [0.004, 0.020, −0.012, 0.002] µm/K | **Assumed / illustrative** | Effective magnitudes giving tens–hundreds of nm drift and ~0.1–0.2 µm lateral shift over a 4 µm scan, visibly distorting features without leaving the interpolation margin |
| Sensor node weights | Convex weights in `configs/model.json` | **Assumed** | Represent near-heater edge, centre, far edge, clamp positions on holder |
| Sensor noise σ | 0.018–0.030 °C | **Assumed** | Small readout noise clearly visible on zoom; realistic order of magnitude for temperature readout, not a measured device spec |
| Sensor noise ρ (AR1) | 0.88–0.95 | **Assumed** | Coloured, temporally correlated readout fluctuations |
| Sensor seeds | 1101–1104 | Fixed for reproducibility | Deterministic synthetic noise |
| Raster geometry / timing | 256×256, 4×4 µm², 2 ms dwell, 4 ms flyback | **Assumed** | Line time 0.516 s; total 132.096 s; yields visible intra-scan distortion |
| Reference surface features | Step 34 nm, particles 28–76 nm, lattice 9 nm, ridge 15 nm, roughness 1.1 nm | **Synthetic design** | Distinctive landmarks, steps, lattice and roughness for visual and phase-correlation evaluation |
| Surface seed | 20260210 | Fixed for reproducibility | Deterministic roughness |

There are **no calibrated parameters** in this project. The config metadata records `"parameter_status": "illustrative assumed parameters; not fitted or calibrated against an instrument"` and `"calibration": "none"`.

---

## 5. Sign conventions and unit assumptions

- `θ = T − T_ambient` in K; absolute node temperatures in °C.
- `B` in µm/K. x and y displacements are reported in µm; z displacement is converted to nm by ×1000 (e.g. z coefficient 0.020 µm/K = 20 nm/K).
- `d = u_surface − u_tip`: positive `dx`/`dy` shifts apparent features toward +x/+y; positive `dz` raises apparent topography.
- Image equation: `z_dist(x,y) = z_ref(x − dx(t), y − dy(t)) + dz(t)`.
- Pixel time is the centre of pixel dwell. Positive y is toward larger row index (plotted upward with `origin='lower'`). Because the reference map is 256×256 with extent 4.0 µm, pixel pitch used for phase-correlation conversion is `4.0/255 = 0.015686 µm/px`, while the nominal FOV/(N) convention would give 0.015625 µm/px (0.4% difference). All pixel-to-µm conversions in the twin consistently use `FOV/(N−1)`.

---

## 6. How sensor noise enters and how it does not

For channel k at sampling time `t_m`:

```
y_k(t_m) = T_ambient + w_kᵀ θ(t_m) + n_k(t_m)
n_k(t_m) = ρ_k n_k(t_{m−1}) + σ_k sqrt(1 − ρ_k²) ε_{k,m},   ε ~ N(0,1)
```

- Noise is **zero-mean, stationary, temporally correlated (AR(1)), independent across channels**, with long-run standard deviation σ_k.
- Noise is **additive to the reading only**. The thermal state, displacement and raster scan do not depend on the realized sensor noise. Tests confirm identical drift arrays when sensor noise is removed.
- Virtual sensors therefore illustrate *partial and noisy observations* of the hidden thermal state; they are not used to estimate or correct drift in this scope.

---

## 7. Held-out evaluation honesty

- Held-out config: 25→40 °C at 5 °C/min, 360 s hold, cooling at 2.5 °C/min (versus nominal 25→37 °C, 3 °C/min, 300 s hold, 3 °C/min cooling).
- No fitting/tuning routine exists. Parameters are frozen in `configs/model.json`; tests check that held-out files contain no model parameters and are absent from `configs/sweeps.json`.
- Held-out results (peak |dx| 0.2695 µm, |dy| 0.2069 µm, |dz| 210.20 nm; scan RMSE 138.67 nm) show the twin responds consistently to stronger forcing under the same illustrative model. They do **not** demonstrate accuracy against a real AFM, because no measured reference exists here.

---

## 8. Limitations of validation

- Validation covers numerical properties (exact integrator vs independent ODE solver, time-step invariance, equilibrium), limiting cases (zero excitation), procedural separation (configs/held-out), unit/sign consistency, and synthetic injection recovery.
- The synthetic injection test verifies the phase-correlation estimator on one known uniform shift/offset under the spline surface; it does not validate the physical model against experiment.
- Phase-correlation recovery on time-varying distorted scans is an effective shift and differs from the pixel-time mean applied drift (e.g. nominal: recovered (4.90, 3.23) px vs mean applied (5.57, 4.19) px) because drift changes within the scan and features are bent/sheared, not uniformly translated. This is reported explicitly rather than treated as estimator error; uniform-injection validation isolates estimator accuracy (errors 0.209 and 0.039 px at 128×128 test resolution).
- The 4-node RC model and linear B mapping cannot identify real instrument-specific mechanisms without experimental thermal and positional measurements.

---

## 9. What would be needed for an experimentally calibrated twin

1. Measured stage/holder/scanner temperatures at multiple locations and known heating power/programme.
2. Independent measurement of tip–sample displacement (e.g. fiducial landmarks, orthogonal scans, repeated frames, interferometry).
3. System identification of RC parameters and effective expansion/lever-arm coefficients, with uncertainty quantification and held-out experimental programmes.
4. Characterisation of sensor bias, noise spectrum, cross-correlation and placement sensitivity.
5. Scanner/controller dynamics and drift-correction tests on a real instrument.

These are outside the scope freeze and are not claimed.

---

## 10. Scope-freeze features intentionally not implemented

- Repeat heating–cooling cycle (listed as “if possible” in the brief): not implemented; noted as future work.
- Optional extensions (sensor-placement optimisation, hidden-drift estimation, scan correction, surrogate modelling): not implemented.
- Full AFM instrument twin and deep learning: explicitly excluded.
