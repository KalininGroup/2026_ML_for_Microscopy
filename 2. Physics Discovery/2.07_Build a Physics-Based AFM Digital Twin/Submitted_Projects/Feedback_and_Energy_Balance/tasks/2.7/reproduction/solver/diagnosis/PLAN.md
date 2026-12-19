# PLAN (written 17 Dec 2026, BEFORE any unseen case was simulated). Everything below is SIMULATED, contact-mode, 1 twin.

## Question
Can an inverse "twin" read a bad AFM scan (trace, retrace, error channel + the settings an operator sees) and name the hidden cause, and does its one recommended setting change beat (a) "always scan slower" and (b) "raise gain until it rings, step back"?

## Hidden causes (one per case, six classes, equal numbers)
none, gain too low, gain too high, scan too fast, thermal drift, blunt tip. Cause severities are drawn from the ranges in src/cases.py. Nuisance values (cantilever k, sample E, setpoint, noise, surface, tilt, loop piezo/delay, background drift) are drawn independently of the cause, with the SAME seed index across causes (paired design).
Development ("dev") and unseen ("unseen") differ on purpose: surface families (particles/film vs terraces/ripples), noise (x2.5), k, E, setpoint, adhesion, tip radius, piezo/delay/damping ranges: see draw_case().

## Menu of ONE change (same menu for every arm)
no change | gain x factor / gain to an absolute value | scan speed x factor | wait for thermal settling (30 min) | replace tip (sharp tip).

## Arms
- OURS: diagnosis from observe() only (src/diag.py, never sees the hidden cause, tip radius, loop limit, E, drift) -> fixed action per diagnosed class (constants tuned on dev only).
- (a) always scan slower: speed x0.5 for every case (scan time x2).
- (b) hand rule, IDEALISED (strong baseline): the operator is assumed to sense the oscillation onset perfectly, so the rule ends at the gain  rho*Ki_crit (Ki_crit = loop stability limit, known only to the simulator) whatever the start gain; rho (one constant: 0.15, 0.25, 0.35, 0.5, 0.65 or 0.8) is the best value on dev (lowest mean log height error). This gives the baseline information a real operator does not have, so it is conservative for our claim.
- reference only (not part of the pass rule): do nothing; oracle (best menu entry per case under the ceiling).
All arms are scored on the same simulated instrument and the same noise seed. Height error = RMS of (recorded height - TRUE surface at the nominal pixel), trace and retrace pooled, one global offset removed (nm). Peak force = max over time of k*deflection (nN).

## Force ceiling
F_ceil = 2.0 x the peak force that a known-good scan of the same sample produces (same surface, loop at 0.08-0.3 of its stability limit, speed v_ok, sharp tip, background drift only). Peak force above F_ceil after the advised change = violation. Reported also as multiples of the setpoint.

## Data split and scoring
dev: seeds 3000-3039, 40 per cause (240 cases): all tuning, 5-fold cross-validation for the classifier.
unseen: seeds 900000-900039, 40 per cause (240 cases): generated only AFTER the code is frozen (sha256 of src/*.py, src/afm27.c in FROZEN.md); scored once.

## Pass rule (fixed now; all must hold on unseen)
P1 diagnosis (6 classes) accuracy >= 80 %.
P2 height error: for EACH of (a) and (b), mean over the 240 cases of ln(err_ours/err_baseline) < 0 with the 95 % bootstrap interval (10,000 resamples of cases) entirely below 0.
P3 peak force: advised scan exceeds F_ceil in <= 5 % of the 240 cases.
P4 "nothing wrong" cases: advice is "no change" in >= 90 % of them.
P5 artefact control: the best (of logistic regression / random forest / gradient boosting) classifier that sees ONLY the settings (gain, speed, setpoint deflection), trained on dev, scores <= 70 % on unseen. If it scores more, the test is declared leaky and cannot count as a pass. [Amended 17 Dec, after looking at dev only and BEFORE any unseen case existed: first written as 60 %, but three of the six classes (none, drift, blunt) have identical settings by design, so a settings-only classifier that gets low/high/fast right already reaches 50 % plus chance among the other three, up to 67 %. 70 % keeps the test meaningful: settings alone cannot reach the 80 % bar.]
P6 time: mean scan time of OURS (relative to current) <= that of (a) (=2.0). Waiting for thermal settling and test scans are reported separately.
Verdict: PASS only if P1-P6 all hold. Otherwise KILLED (or "inconclusive" if P5 fails). Losses are reported with the same prominence as gains. No change to this rule after unseen is generated.

## Known-answer checks of the twin (before any case): results/checks.json
ramp tracking e = s v/Ki (exact), step decay rate = Ki*g, stability boundary and ring frequency vs Nyquist analysis, tip dilation vs the analytic sphere, z/x drift vs vz t / vx t, time-step convergence.

## Sizes used and why (details in REPORT.md)
k 0.04-2 N/m (contact levers 0.05-1+), E* 0.008-8 GPa (polymer to hard), setpoint 0.5-5 nN, tip radius 8-40 nm sharp / blunt x4-14, z-piezo resonance 1.6-6 kHz, delay 20-120 us, scan speed 3-8 um/s nominal, drift 0.05-0.25 nm/s with 5-25 min thermal time constant.

## Amendments before the unseen run (17 Dec, dev only)
- Action tie rule (tuning on dev): among menu entries with <= 5 % force violations, take the SMALLEST change whose dev mean log height ratio is within 0.05 of the best. Absolute gain targets are not used (they depend on the loop limit, which an operator does not know).
- Classifier and feature set (full vs robust: robust drops absolute-noise and absolute-height features) are chosen on dev by the mean of three shift tests: train particles/test film, train film/test particles, train low-noise/test high-noise.
- The generator was changed twice before any final number existed (speed tied to loop capability so absolute speeds overlap across classes; drift strengthened). Old tables are kept in results/dev, results/dev_v2 and ignored.
