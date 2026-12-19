# Model description and assumptions

The project separates two models on purpose:

* **Ground truth (synthetic instrument, `src/afmtwin/truth.py`).** A higher-fidelity
  simulator that stands in for the real microscope. It has hidden states and
  nonlinearities. The identified twin can see it only through limited observations.
* **Identified digital twin (`src/afmtwin/reduced.py`).** A reduced, interpretable model
  calibrated from those observations on one heating programme (A).

This separation makes the evaluation honest. The twin never sees the true structure, and
every validation number comes from programmes that were not used for calibration.

## 1. Thermal components (ground truth)

Lumped nodes. Temperatures are rises above ambient (K).

| node | represents | C (J/K) | connected to (G, W/K) | loss to ambient g (W/K) |
|---|---|---|---|---|
| 0 stage | heater plate under the sample | 4 | holder 0.40, scanner 0.10 | 0.03 |
| 1 holder | sample holder and sample | 12 | stage 0.40, head 0.03 (air gap) | 0.02 |
| 2 scanner | XYZ piezo tube | 80 | stage 0.10, frame 0.25 | 0.01 |
| 3 frame | base and column (large mass) | 1500 | scanner 0.25, head 0.15 | 0.35 |
| 4 head | cantilever holder and optical lever | 60 | holder 0.03, frame 0.15 | 0.05 |

`C_i dT_i/dt = Σ_j G_ij (T_j − T_i) − g_i (1 + β T_i) T_i + P(t) δ_i0`, with β = 0.01 K⁻¹.
β stands for convection and radiation growing with temperature. It makes the response
nonlinear in amplitude and makes heating and cooling asymmetric.

The heater power P(t) comes from a PI controller (Kp = 1 W/K, Ki = 0.02 W/(K·s),
saturation at 10 W, anti-windup) that tracks the setpoint on the stage thermocouple.
Heating is powered and cooling is passive. Fast ramps (≥ 10 K/min) saturate the heater.

The resulting time scales run from about 10 s (stage–holder) through minutes (scanner,
head) to tens of minutes or hours (frame). The literature reports the same pattern on
heated stages: the heater settles in under a minute, the cantilever in about 30 min and
the structure in hours (see `docs/literature.md`). The parameter values are assumed, not
fitted to a real instrument; they were chosen to give realistic magnitudes and time scales.

## 2. Mechanical effects (ground truth)

Relative sample-minus-tip displacement d = (dx, dy, dz) in nm. Positive z means the sample
moves towards the tip, so the apparent height increases.

| effect | form | values |
|---|---|---|
| thermal expansion | Σ_j α_kj T_j | X: holder +6, frame −12, head −8 nm/K; Y: holder +2, frame +8, head +5; Z: holder +30, scanner +20, frame −35, head −10 |
| gradient bending of the scanner | γ_k (T_holder − T_scanner) | γ = (+4, −3, 0) nm/K |
| clamp backlash (hysteresis) | play operator on 3 nm/K × T_holder, X only | width 12 nm |
| creep / room drift | v_k t | (0.4, −0.3, 0.5) nm/min |
| unmodelled stochastic drift | Ornstein–Uhlenbeck per axis | σ = (1.5, 1.5, 2) nm, τ = 600 s |

The opposite signs between components are deliberate. The literature gives negative axial
CTE for PZT and positive CTE for steel and aluminium. Opposite signs produce
non-monotonic drift, such as X relaxing back during the hold.

## 3. Observables and noise

| observable | model | noise |
|---|---|---|
| S1 heater thermocouple | stage node, 1 s lag | σ = 0.02 K, bias N(0, 0.05 K), 0.01 K quantisation, 1 Hz |
| S2 holder centre | 0.85 holder + 0.15 stage, 3 s lag | σ = 0.03 K, bias N(0, 0.1 K) |
| S3 holder edge | 0.6 holder + 0.3 scanner + 0.1 frame, 5 s lag | σ = 0.03 K, bias N(0, 0.1 K) |
| S4 holder base | 0.3 holder + 0.5 scanner + 0.2 frame, 8 s lag | σ = 0.05 K, bias N(0, 0.1 K) |
| cantilever resonance shift | −25 Hz/K × head temperature | σ = 2 Hz |
| AFM height image | 1 µm field, 256² px, 0.5 s/line (128 s/frame), trace only | 0.15 nm height noise |

Sensor noise enters additively after the sensor lag. A per-run bias models calibration
offset, and quantisation is applied last. The frame and head temperatures are never
measured directly.

The tip at nominal position (x, y) and time t probes the sample point
(x − dx(t), y − dy(t)). The measured height is h(x − dx, y − dy) + dz(t) + noise.

## 4. The identified twin

`d_k(t) = Σ_m A_km · x_m(t) + v_k t + c_k`, where `x_m = LowPass_{τ_m}[u](t)`.

* u is one measured signal. Model selection on programme A picks the holder-centre sensor S2.
* The τ_m are thermal-mode time constants shared by the three axes. The A_km (nm/K) say how
  each mode projects on each axis. v_k is linear creep. These are the "exponential +
  linear" parameters, and all are interpretable.
* **Calibration data (programme A only):**
  - time-stamped marker tracking for X and Y: each particle centroid is a point
    observation at the exact time the tip crossed it;
  - frame registration for Z.
* **Fitting:**
  - variable-projection least squares, which is linear in (A, v, c) for fixed τ;
  - emcee over (log τ, log σ), with the linear coefficients integrated out analytically
    and then drawn exactly from their Gaussian conditional.
* **Model order and input:** chosen by BIC on programme A, restricted to identifiable
  models (no τ at a prior bound and no duplicated τ).
* **Online assimilation:** a per-axis random-walk bias, updated by a Kalman filter with
  the registered offsets of previous frames.
* **Forecasting:** the future sensor reading is predicted from the known programme with
  an identified input model and fed through the twin. The input model is a lag with gain,
  plus a passive-cooling limit (gain, τ and τ_cool fitted on A). The model runs over the
  whole programme. The current offset between measured and modelled sensor (mean over the
  last 60 s) is carried forward, so a per-run sensor bias stays constant in the forecast.
  Our first version instead restarted the lag model from the last reading and let it relax
  to its own steady state. With a ~0.2 K sensor bias, this created a spurious transient
  right after the forecast origin, so "scan now" always looked worse than "wait a minute".
  Its results are archived in `results/archive/`, and `twin-hybrid-relax` in fig14 shows
  the difference.

### What the twin does *not* represent (known limitations)

* Hysteresis (clamp backlash): the reduced model is linear.
* The temperature dependence of losses: the model's amplitudes are constant.
* Heater saturation, unless it is seen through the measured sensor. The programme-driven
  forecast cannot see it.
* Stochastic drift (the Ornstein–Uhlenbeck term). The forecast draws carry parameter
  uncertainty only, so the forecast p90 of the in-frame drift is barely above the median.
  The scan-or-wait rules absorb this through thresholds tuned on programme A.
* Nodes that are invisible to the chosen sensor. Hidden frame and head states are
  approximated by slow modes of the holder signal.
