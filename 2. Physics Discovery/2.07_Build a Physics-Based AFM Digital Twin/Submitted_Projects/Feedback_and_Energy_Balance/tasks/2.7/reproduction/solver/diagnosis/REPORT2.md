VERDICT BY ITEM (all SIMULATED): 1 plan fixed first: done. 2 tapping twin: built, 4 of 6 known-answer checks pass, 2 FAIL their written criteria (reasons below). 3 API + 16 unit tests + one command: done (command output reproduced bit-for-bit on a second run). 4 cause and effect: 17 trends, 13 pass, 4 FAIL their predictions. 5 offline HTML page: done, physics agrees with Python to 1e-13 (not tested in a real browser). 6 active diagnosis (one extra scan, new rule, new surface types): FAILED 5 of 6 pass rules. The round 1 kill test (diagnosis from one scan) stays FAILED and untouched.

**What is in the round-2 working folder.** `afm_twin/` (API: Sample, Tip, Material, Cantilever, Contact, Tapping, Instrument, Drift, scan), `tap.c` (tapping kernel, RK4), `run_all.py` (rebuilds everything, 160 s), `tests/`, `afm_twin.html` (0.6 MB, no network), `out/` (JSON numbers, 3 figures), `PLAN2.md`/`PLAN3.md` (rules and predictions written before the runs). Contact mode is the round 1 kernel, unchanged. Tapping: driven point-mass cantilever, van der Waals plus Hertz/DMT contact (optional viscous loss), lock-in amplitude and phase, PI amplitude loop with z-piezo and delay, trace/retrace, height/amplitude/phase/peak-force images, drift. Defaults: k 3 N/m, f0 70 kHz, Q 120, A0 20 nm, tip 10 nm, E* 1 GPa.

**Tapping checks (out/checks_tapping.json).**
| Check | Result |
|---|---|
| T1 free resonance curve, 13 frequencies | amplitude error 6e-5 of the peak, phase error 0.002 deg: pass |
| T2 far from surface | amplitude 19.9989 of 20 nm, phase 90.000 deg: pass |
| T3 energy balance, sin(phase) from dissipated energy | agrees to 0.0010: that part passes. **Whole check FAILS**: with no dissipation the measured energy loss per cycle was 0.0126 nN nm (limit 0.001). Post hoc: it is integration noise, 0.0037 at 512 and 0.0009 at 1024 steps per period |
| T4 two branches (attractive above 90 deg, repulsive below) | 94.3 % of 106 points agree (needed 95 %): **FAIL**. All 6 misses are touching points with no net repulsive force; post hoc, a force-based rule agrees on 106 of 106. Prediction "large amplitude: no attractive branch below 0.9 A0": held. Prediction "small amplitude: hysteresis above 0.2 A0": **FAILED** (0.145, also at 0.05 nm steps) |
| T5 mean force equals k x mean(x) | 190 of 190 points |
| T6 time step 128/256/512 | force 0.04 %, phase 0.03 deg, image error 0.02 %: pass |
Fixed after the first run, before any trend: a 1.1 deg phase error of the 2nd-order integrator at Q 400 (now RK4); pixel channels are averaged over the pixel dwell (single instants carried lock-in ripple).

**Trends: prediction written first, then measured (out/trends_*.json, `out/fig1_trends.png`).**
| Setting | Prediction | Measured |
|---|---|---|
| gain, speed (both modes) | lag error = slope x speed / gain | contact within 2e-7, tapping 3e-5: pass |
| sample stiffness | lag error independent of E; loop limit from the Nyquist formula | spread 1e-13; limit within 1.5 % at 7 stiffnesses (g 0.25 to 1; 3 soft ones added later): pass |
| setpoint, adhesion | loop limit from contact stiffness at load F + adhesion | within 1.5 % (5 cases): pass |
| tip radius 10-100 nm | edge width from the sphere profile | contact 2.6 %, tapping 27 % (limit 30 %, worst at 10 nm = 3 pixels): pass |
| drift, Q, speed | z ramp = rate x time; tau = 2Q/omega0; blur rises with speed and Q | 1e-14; 3e-5; both rise: pass |
| gain on a synthetic particle surface | slope -1.3 to -0.7 at 1-10 % of the limit | -0.42 (tip-shape floor; -0.63 against the tip envelope): **FAIL** |
| tapping setpoint | peak force rises monotonically as A/A0 falls | 2.5 to 3.71 nN, then 3.69 at 0.5: **FAIL** (plateau) |
| tapping stiffness | peak force rises, phase falls | force 2.1 to 4.4 nN; phase stays 53.1 deg: **FAIL** (my prediction was wrong: with no loss, energy balance fixes sin(phase) = A/A0, as T3 says) |
| tapping adhesion | peak force rises with Hamaker constant | 2.9, 3.4, then about 0: **FAIL** (above 0.15 the 0.8 setpoint sits on the attractive branch and the tip never touches) |

**HTML page `round2/afm_twin.html`.** Sliders: setpoint, gain (with live loop limit and percentage of it), speed, tip radius, stiffness, adhesion, cantilever k, z and x drift, noise, force limit. Height image (switchable to retrace, error, force), trace/retrace line against the true surface, and a needle that follows the peak force of the pixel being scanned and turns red over the limit. A second tab replays eight tapping maps stored from the Python twin (no in-page tapping physics). Agreement (page physics in node vs Python, same surface, noise 0, 6 settings): worst image difference 7e-14 of image rms, peak force 6e-16 relative. It is a line-by-line port, so this tests the port, not the physics; with noise on the page uses its own random generator. Only smoke-tested with a stubbed DOM; nobody has opened it in a browser.

**Limits.** One twin, no real scans, point-mass first mode only, no adhesion hysteresis, instrument constants are my choice. Figures in `out/`.

**Item 6, active diagnosis (PLAN3.md, FROZEN3.md, out/active_eval.json).** After the round 1 finding I added one extra scan (speed x0.5, gain x0.7) and five allowed answers, including "gain too low OR too fast, cannot tell" and "blunt tip OR round surface, cannot tell". Trained on 180 development cases; scored once on 180 unseen cases with two surface types never used before (pillars, hills; hills are deliberately round). Result: **FAILED** (rule fixed beforehand).
| Rule | Result |
|---|---|
| A1 acceptable answers >= 85 % | 76.1 %: fail |
| A2 "nothing wrong" never blamed on gain, speed or drift >= 90 % | 43 %: fail (13 of 30 called lag-limited, 4 called high gain) |
| A3 high gain >= 70 %, drift >= 70 %, "none" exactly >= 40 %, tip-or-round <= 35 % | 80 %, 77 %, 30 %, 15 %: fail on "none" only |
| A4 extra scan over 2x the safe peak force <= 5 % | 6.1 %: fail (these are the too-high-gain cases) |
| A5 height error beats always-slower and the idealised hand rule | 0.40x (0.32-0.49): yes; vs hand rule 0.96x (0.77-1.20): **not shown** |
| A6 beats the same classifier without the extra scan by >= 5 points | 76.1 % vs 63.3 %: pass |
The extra scan helps (+12.8 points over one scan) but the weakness is the same as in round 1: quiet scans of new surfaces are read as faults. Development accuracy was 97 % with or without the probe, so development could not show the gap. No retry, other probe or tuning on the unseen cases was done.
