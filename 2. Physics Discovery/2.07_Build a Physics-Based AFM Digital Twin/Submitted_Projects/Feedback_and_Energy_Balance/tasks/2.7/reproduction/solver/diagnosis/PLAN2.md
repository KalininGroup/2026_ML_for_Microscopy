# PLAN2 (round 2 of 2.7: the twin itself is the entry). Written BEFORE the tapping checks and the trend runs. Everything is SIMULATED.
Disclosure: while debugging the tapping kernel I looked at one free-amplitude number, one approach curve of the default cantilever (k 3 N/m, f0 70 kHz, Q 120, A0 20 nm) and a time-step test. No pass rule below was set after seeing a trend run.

## Tapping twin (round2/tap.c, round2/tapping.py)
Point-mass first mode, drive on resonance, DMT tip-sample force (vdW attraction HR/6d^2 above a0, Hertz repulsion + constant adhesion HR/6a0^2 below), optional contact viscosity eta, lock-in amplitude/phase (low-pass 10 drive periods), PI amplitude feedback with z-piezo 2nd order + delay, trace/retrace, height, amplitude, phase and peak-force channels, drift in x/y/z, tip-radius envelope (sphere + cone, same as round 1), engage per line.
Default numbers: k 3 N/m, f0 70 kHz, Q 120, A0 20 nm, R 10 nm, E* 1 GPa, H 7e-20 J, a0 0.3 nm. Free amplitude time constant 2Q/omega0.

## Known-answer checks of the tapping twin (pass = all)
- T1 free resonance curve, 13 drive frequencies 0.97-1.03 f0: amplitude error <= 2 % of the peak, phase error <= 2 deg against A = Fd/k / sqrt((1-r^2)^2+(r/Q)^2), tan(phi) = (r/Q)/(1-r^2).
- T2 far from the surface at resonance: A within 0.5 % of A0, phase 90 +- 1 deg.
- T3 energy balance with a viscous contact (eta > 0), 6 approach points: |sin(phi)_sim - sin(phi)_theory| <= 0.02 with sin(phi)_theory = (om/om0) A/A0 + Q E_dis /(pi k A0 A) (E_dis measured as -loop F_ts v dt). With eta = 0: |E_dis| <= 1e-3 nN nm and sin(phi) = A/A0 within 0.02.
- T4 two branches: classification rule on every point of approach and retract sweeps: gap_min > a0 <=> attractive <=> phase > 90 deg and mean force < 0; gap_min < a0 <=> repulsive <=> phase < 90 deg (eta = 0). Pass if >= 95 % of all interacting points agree (points where the tip is practically free, |phase-90deg| <= 0.3 deg and gap_min > a0, are left out because both sides are zero there; this exclusion is fixed here, before the run). Theory-based prediction about WHERE: for a small free amplitude (A0 = 5 nm, k 40 N/m, f0 300 kHz, Q 400, R 10 nm, E* 1 GPa) the sweeps show an attractive branch (phase > 90 deg with the tip never touching) and a hysteresis between approach and retract (|dA| > 0.2 A0 at some height); for A0 = 40 nm with the same cantilever every point with A/A0 < 0.9 is repulsive and there is no attractive branch below that amplitude.
- T5 exact identity: cycle-averaged tip-sample force = k * mean(x) (all sweep points, relative error <= 2 % or 1e-3 nN).
- T6 time step 128/256/512 steps per period: at one repulsive point A and F_peak change <= 1 %, phase <= 0.5 deg between 256 and 512; scanned image height error changes <= 3 %.
Contact twin checks are those of round 1 (results/checks.json, frozen).

## Trends: one setting at a time, each beside a prediction (all predictions below are fixed now)
Formulas written first; "measured" must meet the tolerance, else the trend is reported as FAILED.
Contact mode (round 1 kernel, frozen):
- C1 gain and speed: steady lag error on a ramp of slope s: e = s v / Ki, independent of Ki g. 3 speeds x 3 gains, soft (0.1 GPa) and hard (5 GPa) sample. Tolerance 3 %.
- C2 stiffness: the same lag error does NOT depend on sample modulus (4 moduli 0.05-5 GPa): spread <= 3 %. The loop stability limit does: Ki_crit predicted by the Nyquist formula with g = kc/(k+kc), kc = 1.5 (4/3 E* sqrt R)^{2/3} F^{1/3}; simulated limit found by bisection on growth of a small kick. Tolerance 10 % at 4 moduli.
- C3 setpoint and adhesion: same formula with F = setpoint + adhesion (Hertz load); bisection limit vs prediction, setpoints 0.5/2/8 nN and adhesion 0/1/3 nN, tolerance 10 %.
- C4 tip radius: apparent 10-90 % edge width of a step of height H = 8 nm: w = sqrt(2R*0.9H - (0.9H)^2) - sqrt(2R*0.1H - (0.1H)^2) from the sphere profile, scanned with a well-tuned loop; R = 10, 20, 50, 100 nm; tolerance 20 % (pixel 5 nm, linear interpolation).
- C5 drift: height of a flat surface rises by vz * (time between lines); tolerance 2 %. Lateral drift moves an edge by vx * t, tolerance one pixel.
- C6 gain on a real-looking surface: image height error falls as 1/gain at low gain (log-log slope between -1.3 and -0.7 for gain 1-10 % of the limit) and rises again above the limit (error at 1.2 x limit > error at 0.3 x limit).
Tapping mode:
- A1 gain and speed: amplitude lag error on a ramp is e_A = A_sp - A = s v / Ki exactly (integral loop), 3 x 3, tolerance 5 %.
- A2 cantilever quality: ring-up time constant of the free amplitude tau = 2Q/omega0 (Q = 60, 120, 240); tolerance 5 % in the fitted tau.
- A3 setpoint: peak force rises monotonically as A_sp/A0 falls from 0.95 to 0.5 (5 values); cycle-mean force = k mean(x) (T5).
- A4 tip radius: edge width as C4 (tapping, tolerance 30 %).
- A5 stiffness: peak force rises monotonically with E* (0.1, 0.3, 1, 3 GPa) at fixed setpoint ratio 0.8; phase falls (more repulsive).
- A6 adhesion (Hamaker H 0.02 to 0.3 nN nm): peak force rises monotonically with H; the attractive branch widens (the height range with phase > 90 deg grows).
- A7 drift: as C5 (tolerance 3 %).
Qualitative directions only (no formula): speed up -> larger lag blur in both modes; Q up -> more blur at the same speed.

## API, tests, one command (pass = all)
- round2/afm_twin: make a sample, choose a tip, cantilever, material, settings, scan, get channels as arrays (mode "contact" or "tapping").
- unittest suite passes (python -m unittest discover round2/tests).
- `python round2/run_all.py` rebuilds every number (round2/out/results.json) and figure; run twice -> identical JSON (hash) apart from the wall-clock entry.

## HTML page (pass = all)
One offline file round2/afm_twin.html, no network, contact-mode physics in-page (JS port), sliders: gain, speed, setpoint, tip radius, sample stiffness, adhesion, drift, force limit; image, trace/retrace line, live force needle with the limit. Agreement test (node vs Python on the same embedded surface, noise 0, 6 settings): height image RMS difference <= 1 % of the image RMS and peak force within 1 %; state the remaining difference. Tapping is shown as precomputed images from the Python twin if time permits (labelled), otherwise not in the page.

## Active diagnosis (only if everything above is done)
New written rule in PLAN3.md before any run; fresh seeds and new surface types; scored once.
