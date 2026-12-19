---
title: "When Heat Bends the Image: a calibrated digital twin of thermal drift in AFM"
subtitle: "Microscopy Hackathon 3, challenge 2.10. Code: github.com/Jesus-OP/afm-thermal-drift-twin"
geometry: margin=1.6cm
fontsize: 10pt
---

**Problem.** Heating an AFM sample stage warms the holder, the scanner, the frame and the
cantilever head at different rates. The tip–sample position keeps drifting after the stage
reaches its plateau. Because each pixel is acquired at a different time, the drift bends
features inside one scan.

**Approach: two models on purpose.**

*(i) A synthetic instrument ("truth").* It stands in for the microscope and contains:

- a 5-node thermal RC network (stage, holder, piezo scanner, frame, head) with a saturating
  PI heater and temperature-dependent losses, so heating and cooling are asymmetric;
- four virtual holder sensors with lag, per-run bias, white noise and 0.01 K quantisation,
  plus a cantilever-resonance observable;
- X/Y/Z drift from thermal expansion, gradient bending of the scanner, clamp backlash
  (hysteresis), creep and Ornstein–Uhlenbeck noise;
- a timed raster scanner (1 µm, 256², 128 s per frame) that produces distorted height maps.

*(ii) An identified twin.* It sees only sensors and images:
$d_k(t)=\sum_{m=1}^{3}A_{km}\,\mathrm{LP}_{\tau_m}[u](t)+v_k t+c_k$. The input u is the
holder-centre sensor, selected by BIC. The time constants $\tau_m$ are shared thermal modes,
the amplitudes $A_{km}$ are in nm/K and $v_k$ is linear creep. Every parameter is
interpretable. Assumptions and parameter values are in `docs/model.md`.

**Calibration on one programme only (A: 4 K/min to +40 K, 30-min hold).**

- Classical frame registration (phase correlation) accumulates 5–60 nm of error whenever the
  drift velocity changes within a frame.
- We instead track particles with **time stamps**. Each centroid is an observation of the
  drift at the exact instant the tip crossed it: 1173 observations, 0.64 nm RMS.
- Fitting is variable-projection least squares, then **emcee** with the linear coefficients
  marginalised analytically.
- Posterior: $\tau$ = 10.7 [10.2–11.1] s, 316 [304–327] s and 7.2 [6.2–8.3]·10³ s, which
  recovers the fast holder, intermediate head/scanner and slow frame physics.
- Model order is chosen by BIC **restricted to identifiable models**: unrestricted BIC picks
  degenerate fits.

**Validation on held-out programmes.** None of these was used for any fitting or selection:

- B: 1.5 K/min, 60-min hold;
- C: two repeated cycles;
- D: 10 K/min to +50 K, which saturates the heater.

| RMSE vs true drift (nm, X/Y/Z) | B | C | D |
|---|---|---|---|
| twin, sensor-driven (markers calibration) | 5.6/1.9/5.0 | 2.6/2.6/3.6 | 4.0/2.6/6.2 |
| same twin, classical-registration calibration | 5.4/3.8/3.5 | 6.2/3.2/4.2 | 8.8/3.6/8.2 |
| twin driven by the programme only | 9.3/3.7/24.2 | 10.5/3.8/27.2 | 12.2/2.6/30.3 |

The drifts themselves span hundreds of nm (X) to 1.5 µm (Z). With oracle observations the
same structure reaches 2–4 nm, so the remaining error comes from the observations, not the
model. In the sensor-placement study, holder sensors near the heater drive the twin best.
The cantilever-resonance observable alone does not work.

![Held-out performance: (a) drift prediction, (b) in-frame distortion after correction, (c) absolute position error, (d) forecast error vs horizon.](../figures/fig00_overview.png){width=100%}

**Uses of the twin (all on held-out programmes).**

*(1) Per-pixel correction from live sensor readings.* During D's ramp, within-frame lateral
distortion is 48 nm uncorrected, 16 nm with classical linear correction and **2.0 nm** with
the twin. Image RMSE drops from 135 to 26 to 6 nm. Assimilating particle increments between
consecutive frames brings the absolute position error to **3 nm**, against 51 nm for
registration.

*(2) Prospective scanning.* The scanner follows the twin's live estimate, so the image is
already corrected and stays locked on the region. On D, the offset of the probed region falls from up to 500 nm to at most 13 nm, and the within-frame distortion from 7.4 to 0.7 nm, with no resampling.

*(3) Forecasting the drift change.* At 20 min ahead the twin errs by about 12/3/36 nm (X/Y/Z),
against hundreds of nm for persistence and linear extrapolation.

*(4) A Claude agent* (claude-opus-5-5, tool use) decides when to scan or wait in order to
collect 4 sharp frames at temperature, under a tip budget and an instrument-time cost. It is
compared with rules tuned on A and with a twin-based MPC planner. On 6 paired held-out episodes (B and E), Claude scores **2.70** (forecast tool only) and
2.71 (with a plan-evaluation tool). The best rule, an MPC with a margin tuned on A, scores
2.48, a fixed wait 1.33 and the oracle 3.15. On D no strategy, not even the oracle, gets a
sharp frame. With n = 3 per programme this is suggestive only. The 18 episodes cost about
US$0.70. Reading Claude's transcripts exposed a bug in our input forecast, described in the
negative results below.

*(5) Inverse design.* We searched overshoot heating programmes with the twin and checked them
on the ground truth. The twin predicts the true time-to-quiet within about 1 min and ranks the programmes correctly. Its best design (32 K/min with a +12 K overshoot for 4 min) is quiet after **7.2 min** on the ground truth, against 9.3 min for the best plain ramp and 15.1 min for a usual 4 K/min ramp. The caveat is that the sample is briefly 12 K above target.

**Negative results.**

- The parametric Bayesian 90% bands cover only about 10%, because the noise model is i.i.d.
  and the hysteresis is not modelled. A moving-block bootstrap over frames plus residual σ
  restores near-nominal coverage: 73–99%, mostly 87–98%, with a half-width of about 6 nm.
- A Kalman filter fed with registered offsets *degrades* the absolute position (3.9 → 49 nm
  on D), because it inherits the registration bias.
- Self-consistent re-registration degraded X/Y.
- A linear setpoint→sensor model misses passive cooling; adding a cooling-rate limit
  improved it by 25–35%.
- Our first input forecast relaxed to the model's steady state, so a per-run sensor bias
  looked like a transient right after "now". The MPC never scanned (0.22 over 9 episodes);
  carrying the offset forward gave 1.35.
- Clamp backlash (12 nm) and temperature-dependent gains remain as structured residuals.

**Limitations and next steps.** Everything is synthetic, and the instrument parameters are
plausible values taken from the literature, not a specific AFM. Next steps: a GP discrepancy
term, multi-sensor input, and calibration on a real heated-stage dataset.
