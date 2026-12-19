# 2.7 Can a twin diagnose a bad AFM scan and advise the fix? Kill test: FAILED

Everything here is **SIMULATED** (one contact-mode twin, no real scans). Folder: the working folder. Step 2 (HTML page with a live force needle) was **not built**, because the idea did not survive its own pass rule.

## What was built
- A contact-mode feedback twin: Hertz tip-sample force with adhesion, cantilever deflection lag, deflection noise, z-piezo (2nd order) with electronic delay, PI loop, tip-shape dilation (sphere plus cone), thermal drift in x/y/z, 3-D surfaces. Code: `src/afm27.c`, `src/afm.py`, `src/cases.py`.
- Six hidden causes, 40 unseen cases each: nothing wrong, gain too low, gain too high, scan too fast, thermal drift, blunt tip.
- A diagnosis that sees only trace, retrace, error channel and the settings an operator sees (`src/diag.py`; it never gets the cause, tip radius, loop limit, sample stiffness or drift). One fixed change per diagnosis.
- Rival advice: (a) always scan at half speed; (b) "raise gain until it rings, step back", **idealised**: it is handed the exact loop stability limit and ends at 0.65 of it, so it is stronger than a real operator (conservative for our claim).

## Did the twin get the physics right? (checked first, `results/checks.json`, `results/checks2_*.json`)
| Known answer | Result |
|---|---|
| Ramp tracking: steady error = slope x speed / gain (exact for an integral loop), 6 settings | ratio to prediction 0.9995 to 1.0000 |
| Small-step decay rate = gain x (contact stiffness fraction), 3 gains | fitted within 0.1 to 0.8 % |
| Stability limit from a Nyquist calculation: loop decays at 0.5 and 0.9 of it, grows at 1.1 of it (3 piezo/delay sets) | yes in all; late/early amplitude 0.0 to 0.55 below, 1.4 to 2.7 above |
| Ring frequency vs Nyquist prediction (4 sets) | within 0.4 to 1.9 % |
| Tip dilation over a step vs analytic sphere | exact (0.000 nm, pixel-centre convention; my first check was off by one pixel) |
| z drift ramp vs vz t; x drift edge shift vs vx t | 0.07 % ; -87.5 vs -90 nm (one pixel is 12.5 nm) |
| Flat surface at zero error | force and height stay constant to 0.0 |
| Time step 4, 2, 1 µs | error rms changes 0.02 %, peak force changes < 0.001 nN |

## Sizes assumed and why
| Quantity | Range | Reason |
|---|---|---|
| Spring constant | 0.12-0.6 N/m dev; 0.04-0.09 and 0.9-2 N/m unseen | soft contact levers to stiff ones |
| Sample modulus E* | 0.05-2 GPa dev; 8-40 MPa and 3-8 GPa unseen | polymer ... hard film. Sets how much the loop "sees" (0.05 to 1) |
| Setpoint | 1-3 nN dev; 0.5-1 and 3-5 nN unseen | typical contact-mode loads |
| Sharp tip radius / blunt | 10-25 nm (8-40 unseen) / x5-12 (x4-14) | Si3N4 and Si tips; worn tips of 100+ nm |
| z-piezo resonance, damping, delay | 2.5-4.5 kHz, 0.3-0.6, 30-80 µs (unseen: 1.6-6 kHz, 0.2-0.8, 20-120 µs) | large-range scanner heads; ADC/DAC/processing delay |
| Loop limit (integral gain at which the loop rings) | 8,900-20,000 per s dev; 5,400-118,000 per s unseen, computed per case | from the numbers above; unseen is far wider because soft samples on stiff levers barely load the loop |
| Scan speed | 0.3-6 µm/s ok (unseen up to 19); 3-10x the followable speed for "too fast" | tied to what the loop can follow (lag under 6 % of setpoint deflection) so speeds overlap across causes |
| Drift | 0.1-0.4 nm/s per axis, 5-25 min time constant (background 0.004) | typical after a stage temperature change |
| Deflection noise | 0.03-0.08 nm dev; 0.08-0.2 unseen | sensor noise |

## Pass rule (written in `PLAN.md` before any unseen case existed; frozen with hashes in `FROZEN.md`) and result
Unseen = new surface types (terraces, ripples instead of particles, film), noise x2.5, new cantilevers, samples, setpoints, piezo and delay ranges. 240 cases, scored once (`results/unseen_eval.json`).

| # | Rule | Result | |
|---|---|---|---|
| P1 | diagnosis >= 80 % | **68.8 %** (95 % interval 62.6-74.3) | FAIL |
| P2 | height error better than (a) and (b), interval clear of zero | vs (a): ratio 0.41 (0.35-0.48); vs (b): 0.81 (0.73-0.89) | pass |
| P3 | peak force over ceiling in <= 5 % | 0.4 % (1 of 240) | pass |
| P4 | "nothing wrong" left alone >= 90 % | **30 %** (12 of 40) | FAIL |
| P5 | settings alone reach <= 70 % | best 61.7 % | pass |
| P6 | scan time <= that of (a) | 1.20 x vs 2.0 x | pass |

**Verdict: KILLED (P1 and P4).** No rule was changed after seeing the unseen numbers.

### Height error and force (unseen, simulated)
| Arm | Median error (nm) | Mean (nm) | Over force ceiling | Scan time |
|---|---:|---:|---:|---:|
| Do nothing | 1.83 | 7.04 | 18.8 % | 1.0 x |
| (a) always slower | 1.83 | 8.47 | 15.4 % | 2.0 x |
| (b) idealised hand rule | 1.13 | 3.54 | 0.4 % | 1.0 x |
| **Ours (diagnose, one change)** | **0.90** | **1.92** | 0.4 % | 1.2 x |
| Best single change per case (oracle, reference) | 0.73 | 1.07 | 0 % | 1.4 x |

Ceiling = 2 x the peak force of a known-good scan of the same sample (`PLAN.md`). "Ours over (b)" is a modest win, 19 % lower error on average (ratio 0.81). By cause, ours beats (b) clearly only on drift (error x0.35) and blunt tip (x0.56), and is slightly worse on low gain (+0.27 in log error) and high gain (+0.10), where (b) gets the loop limit for free (`unseen_eval.json`, `per_cause_ln_ratio_vs_hand_ideal(b)`). Always-slower did not help on average (median 1.83 nm, same as doing nothing) and left 82 % of the "gain too high" cases over the force ceiling.

### Diagnosis (rows: true cause, columns: said)
| true \ said | none | low | high | fast | drift | blunt |
|---|---:|---:|---:|---:|---:|---:|
| none | **12** | 0 | 7 | 6 | 0 | 15 |
| low | 0 | **38** | 0 | 1 | 0 | 1 |
| high | 0 | 0 | **38** | 1 | 1 | 0 |
| fast | 0 | 0 | 7 | **29** | 2 | 2 |
| drift | 3 | 0 | 7 | 6 | **24** | 0 |
| blunt | 3 | 0 | 5 | 6 | 2 | **24** |

On development cases (new random draws, same families) the same classifier scored 95 % (5-fold), but only 78 % when trained on one surface family and tested on the other (`results/tuned.json`). The unseen set is a bigger shift, and it broke.

## Why it failed (post-hoc, `results/posthoc.json`; does not change the verdict)
- Smooth surfaces were read as a blunt tip. "Nothing wrong" was recognised in 62 % of cases on terraces but **8 % on ripples** (rounded features look exactly like a blunt tip's image). From one unknown surface, tip bluntness and surface roundness cannot be told apart. This is a real physical ambiguity, not just a bug.
- The extra noise (x2.5) raised the share of the error channel not explained by edges (two features moved by 1.3 to 2.0 development standard deviations), which is consistent with quiet scans looking like ringing (7 of 40 "nothing wrong" cases called "gain too high"). I did not isolate noise from surface type.
- "Scan too fast" and "gain too low" are the same physics (error = slope x speed / gain). They are separated only by the typical settings the classifier learned, so a different instrument scale breaks it.
- The advice itself is not the problem: with the **true** cause, the same fixed changes lower height error by a mean log factor of -1.03 vs doing nothing on the unseen set (-0.42 vs the idealised hand rule) with 0 ceiling failures. Of the 75 wrong diagnoses, 9 made height error more than 20 % worse, 7 helped anyway, 1 broke the force ceiling.

## Honest limits
- Twin against twin. The cases come from the same kind of simulator that is used to diagnose them; unseen means new surfaces, noise and parameter ranges, not a new physics.
- Cause severities are my choice; mild "gain too high" scans are not drawn (they look like nothing wrong). "Scan too fast" improves only a little when fixed (mean log -0.08 dev).
- "Wait 30 min" (drift) and "replace tip" are operator actions, not instrument settings; they cost wall time not scan time, which the time column does not show.
- The idealised hand rule is deliberately generous to the baseline.
- Dev tables from two earlier generator versions (`results/dev`, `results/dev_v2`) were discarded after finding leaks (speed ranges not overlapping across causes, drift too weak); the final generator was fixed on dev only. This is in `PLAN.md`.
- No real scans: no public dataset with trace, retrace, error channel and settings together was checked in this run.

## What Frane must decide
1. Whether to stop here (my recommendation for this exact idea: the diagnosis is not good enough to submit as a headline).
2. If the idea is kept, change the question, not the score: a diagnosis from one scan cannot separate blunt tips from round surfaces. An *active* version (one extra scan at another speed or gain, then diagnose) is a different experiment and needs fresh unseen cases and a new written rule.
3. The twin itself, its checks and the diagnosis-free result (a gain-picking table beating "always slower" by 0.41x error) are reusable for the 2.7 submission without any diagnosis claim.

## Files
`PLAN.md` (rule), `FROZEN.md` (hashes), `STATE.md`, `src/`, `results/checks.json`, `results/checks2_*.json`, `results/tuned.json`, `results/unseen_eval.json`, `results/posthoc.json`, `results/dev_v3/`, `results/unseen/`, `figs/fig1_examples.png` (one unseen line per cause), `figs/fig2_height_error.png`.
