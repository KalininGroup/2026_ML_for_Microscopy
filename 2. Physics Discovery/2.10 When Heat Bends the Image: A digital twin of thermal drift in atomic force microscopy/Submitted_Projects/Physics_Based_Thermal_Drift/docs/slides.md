# When Heat Bends the Image
## A calibrated digital twin of thermal drift in AFM

Microscopy Hackathon 3 · Challenge 2.10 · Team MicroSapiens
Jorge Reig Calatayud · Miguel Baeza Sánchez · Luis Álvarez Mira · José Francisco Cánovas Cerezo · Carmen Vidal Amorós · Jesús Ortiz Perona
https://github.com/Jesus-OP/afm-thermal-drift-twin

![](../figures/fig03_reference_vs_distorted_D.png)

---

## Heat makes the tip drift, and every pixel has its own time

* Stage, holder, scanner, frame and head warm at different rates: drift goes on after the plateau
* No data provided: synthetic instrument with PI heater, 5-node RC network, 4 noisy holder sensors
* X/Y/Z drift from expansion, bending, clamp hysteresis, creep and noise

![](../figures/fig02_drift_components_A.png)

---

## Method: a small physical twin, calibrated on one programme

* d(t) = Σ A·LowPass_τ[holder sensor] + v·t + c: 3 thermal modes plus creep, in s and nm/K
* Time-stamped particle tracking on programme A: 1173 observations, 0.64 nm RMS
* Variable-projection least squares, emcee posterior, block bootstrap over frames

![](../figures/fig10_posterior_taus.png)

---

## Main result: per-pixel correction beats the classical baseline

* Baseline = phase cross-correlation + linear within-frame correction
* Held-out 10 K/min ramp, in-frame distortion: none 48 nm, classical 16 nm, twin 2.0 nm
* Absolute position over all frames: classical 51 nm, twin + markers 3.0 nm

![](../figures/fig12_correction_example_D_heating.png)

---

## Held-out prediction and forecasting

* Programmes B, C, D never used for fitting: RMSE 2–6 nm on drifts of 300–1500 nm
* Block-bootstrap 90% bands cover 73–99%
* 20 min ahead: twin 12 nm, persistence 195 nm, linear extrapolation 370 nm

![](../figures/fig00_overview.png)

---

## Using the twin: when to scan, and how to heat

* Claude agent (6 paired held-out episodes): 2.70 vs best rule 2.48, oracle 3.15
* Twin-designed overshoot: quiet after 7.2 min, vs 9.3 (best ramp) and 15.1 (4 K/min)
* Live scanner steering on D: region offset from up to 500 nm to at most 13 nm

![](../figures/fig15_agent_vs_rules.png)

---

## Limitations: where it fails

* Everything is synthetic; instrument parameters are assumed, not measured
* Parametric Bayesian 90% bands cover only about 10% (fixed by block bootstrap)
* Kalman filter on registered offsets makes it worse on D: 3.9 → 49 nm
* Linear twin: clamp backlash (about 12 nm) stays in the residuals
* Fastest programme D: no strategy, not even the oracle, gets a sharp frame
* First input forecast had a bias bug, found in Claude's transcripts; fixed and reported

---

## Take-home

* A 3-mode physical twin calibrated once corrects, forecasts and plans on unseen programmes
* Observations, not model structure, limit accuracy: oracle observations give 2–4 nm
* Reproducible bit-for-bit: python scripts/run_all.py
* Developed with an AI coding assistant (Claude Code), directed and reviewed by the team
* https://github.com/Jesus-OP/afm-thermal-drift-twin

![](../figures/qr_repo.png)
