# Methodology — Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy

**Official challenge:** 2.10 “When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy” (Denis Alikin, University of Aveiro)  
**Team:** MTC  
**Status:** implemented, tested and evaluated **within synthetic scope only**. All parameters are illustrative assumptions; no experimental calibration or fitting was performed. No deep learning or paid API/model was used.

---

## 1. Modelling scope and decomposition

The twin is a deliberately reduced, open-loop, physically interpretable state-space model with four blocks:

```
programme T_prog(t)  ->  four-node thermal RC network  ->  internal excess temperatures theta_n(t)
                                   |                                  |
                                   +--> virtual holder sensors        +--> B theta(t) = d_x, d_y, d_z
                                        (4 channels + AR(1) noise)             |
                                                                               v
                              timed trace-only raster  ->  distorted scan z_dist(x,y)
```

Implemented components:

1. **Heating input:** continuous piecewise-linear prescribed stage temperature `T_prog(t)` (heat, hold, cool, settle) from a separate programme JSON.
2. **Thermal state:** four lumped nodes with positive heat capacities and symmetric non-negative conductances; exact propagation for piecewise-linear input.
3. **Mechanical read-out:** instantaneous linear map from nodal excess temperatures to relative tip–sample displacement (no mechanical inertia or scanner dynamics).
4. **Observations:** four virtual sample-holder temperature sensors with additive stationary AR(1) readout noise; reference surface and timed raster scan producing a distorted topography.

Not represented: 3-D geometry/FEM, temperature-dependent material parameters, radiation nonlinearities, contact/tip–sample physics, scanner creep/resonance/hysteresis, PI feedback/controller, fluid/air convection fields, sensor self-heating or quantization, retrace imaging, closed-loop correction. The twin is **not** a full AFM instrument twin.

---

## 2. Thermal RC network

### 2.1 State equation

Nodes are ordered `[stage, holder, scanner, ambient]`. Absolute node temperatures are `T_n(t) = T_ambient + θ_n(t)` with `θ_n` in K (numerically equal to °C differences) and `T_ambient = 25.0 °C`. The state equation is

```
C dθ/dt = −L θ + g_drive u(t) e_stage ,      u(t) = T_prog(t) − T_ambient
dθ/dt   = A θ + b u(t) ,                      A = −C⁻¹ L ,  b = C⁻¹ g_drive e_stage
```

where `C = diag(C_n)` (J/K), `g_drive` is the finite thermostat/heat-supply conductance from the programmed stage source to the stage node (W/K), `G_env` is the leak conductance from the ambient enclosure node to the fixed ambient bath (W/K), and `L` is the symmetric positive-definite conductance matrix combining internal couplings plus the drive shunt on the stage diagonal and the environment leak on the ambient diagonal. Because the drive and leak are conductances to ideal temperature sources, exact steady state under constant `u` is `θ_ss = L⁻¹ (g_drive u e_stage)`.

### 2.2 Assumed parameters (configs/model.json)

| Node | Label | Heat capacity C (J/K) | Represented effect |
| --- | --- | ---: | --- |
| `stage` | Heater / stage | 18.0 | Heater block and stage; driven through finite conductance |
| `holder` | Sample + holder | 30.0 | Sample, holder and nearby support |
| `scanner` | Scanner / cantilever environment | 2.0 | Fast lumped scanner/mount thermal environment |
| `ambient` | Ambient enclosure | 80.0 | Slow enclosure/support with leak to fixed ambient |

| Conductance | Value (W/K) | Coupling |
| --- | ---: | --- |
| `drive_programme_to_stage` | 2.0 | Programme source ↔ stage node |
| `stage_holder` | 0.25 | stage ↔ holder |
| `stage_scanner` | 0.02 | stage ↔ scanner |
| `stage_ambient` | 0.04 | stage ↔ ambient |
| `holder_scanner` | 0.06 | holder ↔ scanner |
| `holder_ambient` | 0.02 | holder ↔ ambient |
| `scanner_ambient` | 0.07 | scanner ↔ ambient |
| `ambient_to_environment` | 0.08 | ambient node ↔ fixed 25 °C bath |

Resulting eigenvalues of `A` and thermal time constants (computed in code, reported in `results/nominal_summary.json`):

```
eigenvalues: −0.12944, −0.07626, −0.009240, −0.002020 s⁻¹
time constants τ: 7.7254, 13.1139, 108.2250, 495.0539 s
```

These four well-separated time constants produce multi-exponential memory: a fast stage/scanner response, an intermediate holder response (~108 s), and a slow enclosure/drift tail (~495 s). They are **chosen illustrative values**; no identification from measurements was performed.

### 2.3 Exact piecewise-linear propagation

Between programme waypoints, `u(t)` is continuous and linear. On an interval `[t, t+h]` with `u(t+s) = u0 + m s`:

```
θ(t+h) = exp(A h) θ(t) + f0(h) u0 + f1(h) m
```

where `f0(h)` and `f1(h)` are obtained from one small augmented matrix exponential:

```
M = [[ A, b, 0 ],
     [ 0, 0, 1 ],
     [ 0, 0, 0 ]]            (6×6; n=4 thermal states + 2 input states)

exp(M h)  ->  top-left block = exp(A h);  columns 4 and 5 = f0(h), f1(h)
```

Propagation knots are the union of all requested output times and programme waypoint times, so insertion of output times does not alter the state at a common time (up to floating-point round-off). The state starts from rest (`θ = 0`) at the first programme waypoint. This exact solver is cross-checked against independent `scipy.integrate.solve_ivp` DOP853 (restarted at every waypoint) in `validation.py` and tests; see `docs/04_validation_report.md`.

---

## 3. Thermomechanical mapping (x, y, z drift)

### 3.1 Constitutive relation and sign convention

```
d(t) = B θ(t)                         [B in µm/K; θ in K]
dx(t), dy(t) = d_x, d_y               [µm]
dz(t) = 1000 · d_z(t)                 [nm]
```

Sign convention: `d = u_surface − u_tip` is the apparent surface displacement relative to the tip.

- `dx > 0`: features appear shifted toward **+x (right)** in the map.
- `dy > 0`: features appear shifted toward **+y (upward** in plots with y increasing upward; toward larger row index).
- `dz > 0`: surface appears **higher**, so recorded topography is raised by `dz`.

Effective lever-arm/expansion interpretation: positive coefficients for stage, holder and ambient represent expansion moving the surface laterally/upward relative to the tip; negative scanner coefficients represent expansion of the scanner/cantilever path moving the tip in the opposite apparent sense. The coefficients are assumed effective terms, not crystallographic expansion coefficients or measured lever arms.

### 3.2 Assumed B matrix (µm/K)

| Axis | stage | holder | scanner | ambient |
| --- | ---: | ---: | ---: | ---: |
| x | +0.006 | +0.095 | −0.125 | +0.020 |
| y | +0.004 | +0.070 | −0.090 | +0.014 |
| z | +0.004 | +0.020 | −0.012 | +0.002 |

Basis: at a 12 K step, a 0.1 µm/K effective coefficient yields ~1.2 µm per kelvin-equivalent of node heating; coefficients of 0.002–0.125 µm/K produce tens to hundreds of nm drift over the synthetic programme, visible at 4 µm field of view while remaining within the extended interpolation margin. Rates are obtained analytically: `dd/dt = B dθ/dt` (reported as µm/s for x, y and nm/s for z). Units and signs are tested in `tests/test_thermal.py`.

---

## 4. Virtual sample-holder sensors and noise

Four virtual channels represent holder-mounted temperature sensors at different positions. Placement enters through convex node weights `w_k` (sum to 1):

```
y_k(t_m) = T_ambient + Σ_n w_kn θ_n(t_m) + n_km
```

| Channel | Placement | stage | holder | scanner | ambient | σ (K) | ρ (AR1) | seed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | Holder edge nearest heater | 0.35 | 0.60 | 0.03 | 0.02 | 0.025 | 0.92 | 1101 |
| S2 | Holder centre | 0.10 | 0.82 | 0.05 | 0.03 | 0.018 | 0.88 | 1102 |
| S3 | Holder edge farthest from heater | 0.04 | 0.86 | 0.06 | 0.04 | 0.030 | 0.95 | 1103 |
| S4 | Holder mounting clamp | 0.15 | 0.65 | 0.12 | 0.08 | 0.022 | 0.90 | 1104 |

Noise model: stationary zero-mean AR(1), sampled at 1.0 s:

```
n_0 ~ N(0, σ²)
n_m = ρ n_{m-1} + σ sqrt(1 − ρ²) ε_m ,    ε_m ~ N(0, 1)
```

Thus `Var(n_m) = σ²` and lag-1 correlation is ρ. Noise is **added only at readout**; it does not enter the state equation, thermomechanical map or scan (open-loop twin). Realized nominal noise std values are 0.0262, 0.0191, 0.0306, 0.0219 °C for S1–S4 (`results/nominal_sensors.csv`, `nominal_summary.json`), consistent with the configured σ within finite-sample AR(1) variability.

---

## 5. Synthetic reference surface and timed raster scan

### 5.1 Reference surface (configs/scan.json)

A deterministic synthetic 4×4 µm² field is built on a 640×640 extended grid covering [−2.5, 6.5] µm in x and y (2.5 µm margin for shifted sampling). Features (nm):

- curved terrace step: 34 nm, boundary `x_b(y) = 1.05 + 0.22 sin(2πy/4.0 + 0.4) + 0.07(y − 2.0)` µm, edge width 0.035 µm;
- hexagonal lattice patch: center (1.40, 3.25) µm, radii (0.55, 0.50) µm, rotated 12°, period 0.24 µm, amplitude 9 nm on 4 nm pedestal;
- 14 rotated elliptical Gaussian particles (P01–P14): positions in `configs/scan.json`, amplitudes 28–76 nm, σ 0.08–0.165 µm;
- narrow ridge from (0.28, 1.18) to (1.28, 1.42) µm, +15 nm, width 0.028 µm;
- weak sinusoidal ripples: 2.2 nm, period 3.6 µm, 28°, phase 0.7 rad;
- seeded band-limited Gaussian-correlated roughness: RMS 1.1 nm, correlation 0.035 µm, seed 20260210.

Reference values are sampled by cubic `scipy.interpolate.RectBivariateSpline` on the extended grid. Queries outside the extended domain raise `ValueError` instead of extrapolating. Nominal sampled reference: min −5.85 nm, max 108.50 nm, std ≈ 18.6 nm. This is a synthetic test pattern, not measured AFM data.

### 5.2 Timed trajectory and timestamps

Trace-only, row-major raster (slow y, fast x); 256×256 px, FOV 4.0×4.0 µm² (pixel pitch 0.015686 µm/px), pixel dwell `dt_px = 0.002 s`, flyback `t_fb = 0.004 s` after each line:

```
line time          T_line = N_x dt_px + t_fb = 256·0.002 + 0.004 = 0.516 s
total scan window  T_scan = N_y T_line = 256·0.516 = 132.096 s
pixel timestamp    t_ij = t_start + i T_line + (j + 0.5) dt_px
```

The timestamp is the centre of the pixel dwell; no map is recorded during flyback. For the nominal run `t_start = 110.0 s`, first pixel at 110.001 s, last at 242.091 s, scan window 110.0–242.096 s. Held-out scan starts at 140.0 s (window 140.0–272.096 s). Sweeps use the same 256×256 grid and timing, with `t_start = hold_start + 5 s` for the heating-rate sweep and `t_start = 330 s` for the hold-duration sweep.

### 5.3 Distorted map and metric definitions

At pixel `(i, j)` with nominal coordinates `(x_j, y_i)` and time `t_ij`:

```
z_dist[i,j] = z_ref(x_j − dx(t_ij), y_i − dy(t_ij)) + dz(t_ij)
```

Because `d = u_surface − u_tip`, a feature at material coordinate `X_f` is encountered when the nominal scan coordinate equals `X_f + dx`; positive `dx`, `dy` therefore shift apparent features toward +x, +y. The map is sampled from the continuous spline; no separate image-level warp or artificial noise is added.

Metrics in `results/` and figure source data:

- **Image error:** `RMSE = sqrt(mean((z_dist − z_ref)²))` in nm; `MAE`; `mean bias = mean(z_dist − z_ref)`; `max |error|`; `NRMSE_std = RMSE/std(z_ref)`; `NRMSE_range = RMSE/(max−min)(z_ref)`.
- **Phase-correlation check:** 2-D Hann-windowed phase correlation between reference and distorted maps with parabolic sub-pixel peak refinement. `recovered_dx_px`, `recovered_dy_px` are reported in pixels (positive = feature shifts toward +x / +y). For time-varying drift, this is an effective registration shift and is compared with the pixel-time mean applied drift (`applied_mean_dx_px`, `applied_mean_dy_px`), not treated as an exact pointwise measurement. Known uniform-injection recovery is validated separately (`docs/04_validation_report.md`).
- **Drift metrics:** peak absolute and signed extrema per axis with times; values at hold start/end; change across hold; analytic drift rates at hold start, hold+10 s, hold+20 s and hold end; peak lateral speed `hypot(dx_dot, dy_dot)`; final residual.

---

## 6. Why drift continues while the stage temperature is flat

During a constant programmed hold, the programme slope is zero, yet the state equation still has a non-zero right-hand side unless every node is at its steady-state value:

```
dθ/dt = A θ + b u_hold  ≠ 0        until   θ = θ_ss(u_hold)
dd/dt = B dθ/dt        ≠ 0
```

Physically, heat supplied at the stage continues to flow into the slower holder, scanner environment and ambient enclosure. Because the node responses have different time constants (7.73–495.05 s), the fast stage node settles long before the slow holder/enclosure modes; the holder continues to warm and expand, and the scanner/holder balance changes. Even the stage node slowly adjusts as its neighbours warm. Consequently the apparent tip–sample position keeps moving during a flat setpoint hold, and lateral drift can even reverse sign as fast scanner/ambient terms decay while the holder term continues to grow.

Nominal evidence (actual numbers):

- At hold onset (240 s), programmed `T = 37.00 °C`; nodes: stage 35.66, holder 30.52, scanner 28.71, ambient 25.86 °C. At hold end (540 s): stage 36.56, holder 34.84, scanner 31.86, ambient 28.10 °C. Holder equilibrium at the 37 °C setpoint is 35.88 °C.
- 20 s after hold onset, the stage node is 36.06 °C — 92.2% of the 25→37 °C programme step, 0.94 °C below setpoint — while drift rates are still `dx/dt = +0.753 nm/s`, `dy/dt = +0.589 nm/s`, `dz/dt = +0.455 nm/s`.
- Across the 300 s hold: `dx` +0.1413→+0.2087 µm (+0.0674 µm), `dy` +0.1068→+0.1610 µm (+0.0543 µm), `dz` 110.15→166.96 nm (+56.81 nm). The holder completes 80.6% of its remaining rise to equilibrium during the hold. Lateral rates cross zero inside the hold (`dx/dt` +0.893 nm/s at hold start → −0.093 nm/s at hold end), while `dz/dt` falls from +0.643 to +0.036 nm/s. Thus the drift is neither zero nor constant-velocity during the plateau.

These relationships are demonstrated in figure 8 and tested in `tests/test_thermal.py::test_continued_drift_during_constant_temperature_plateau`.

---

## 7. Experimental design (synthetic)

| Run | Programme file | Scan config / start | Purpose |
| --- | --- | --- | --- |
| Nominal | `configs/programmes/nominal.json`: 25→37 °C at 3 °C/min, hold 300 s, cool 3 °C/min, settle to 1020 s | `configs/scan.json`, t = 110–242.096 s | Primary heat–hold–cool demonstration; scan spans late heating into early hold |
| Held-out | `configs/programmes/heldout.json`: 25→40 °C at 5 °C/min, hold 360 s, cool 2.5 °C/min, settle to 1080 s | `configs/scan_heldout.json`, t = 140–272.096 s | Separate programme never used for parameter selection; tests generalisation in synthetic scope |
| Heating-rate sweep | `sweep_rate_1p5/3p0/6p0.json`: 25→37 °C at 1.5/3/6 °C/min; hold 300 s; cool 3 °C/min | `configs/scan_sweep.json`, start = hold onset + 5 s | Isolate heating-rate effect on hold drift and early-plateau image |
| Hold-duration sweep | `sweep_hold_060/180/300/600.json`: 3 °C/min heat 25→37 °C, hold 60/180/300/600 s, cool 3 °C/min | `configs/scan_sweep.json`, start = 330 s (common) | Isolate how hold duration changes state/image at a common absolute scan window |

No parameter fitting or calibration is implemented anywhere. All model parameters were fixed a priori as illustrative assumptions; therefore the held-out file was not used to fit, tune or select any parameter. The held-out file is referenced only in `README.md`, `docs/`, and `configs/` documentation, never in model setup or sweeps; tests enforce this separation.

---

## 8. Validation strategy

Validation is limited to synthetic/numerical/procedural checks:

1. **Zero excitation:** programme fixed at ambient → zero state, drift and rates.
2. **Constant-temperature steady state:** long-time solution (15·τ_slow = 7425.8 s) matches `L⁻¹ f` and zero derivative.
3. **Exact propagation vs independent solver:** matrix-exponential piecewise-linear integration vs `solve_ivp` DOP853 restarted at waypoints (`rtol = 1e-10`, `atol = 1e-12`).
4. **Output time-step invariance:** common physical times sampled at output steps 2, 1, 0.5, 0.25 s agree.
5. **Plateau continuation:** nonzero analytic drift rates after the programmed plateau begins and the stage node is near setpoint; substantial hold displacement change.
6. **Units and signs:** explicit µm/K→nm conversion, linearity, expected signs, distortion formula, pixel-timestamp definition.
7. **Synthetic injection:** inject uniform `(+3.5, −2.0)` px at pixel pitch and `+18.0 nm`; recover lateral shift by phase correlation and vertical offset by mean difference against a matched zero-offset shifted baseline; verify signs and tolerances.
8. **Raster reconstruction:** zero drift → distorted map equals reference within spline/numerical tolerance.
9. **Config separation / held-out isolation:** programmes contain no model parameters; held-out is distinct and absent from sweeps.

Exact results are in `docs/04_validation_report.md` and `results/validation_summary.json`.
