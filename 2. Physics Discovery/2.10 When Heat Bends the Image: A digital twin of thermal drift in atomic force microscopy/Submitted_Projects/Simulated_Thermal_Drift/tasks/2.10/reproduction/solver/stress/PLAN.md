# PLAN: extra stress test of the frozen 2.10 correction (second attempt)

Written 17 Dec 2026 ~02:45, after the replay (step 1) and the simulator checks, BEFORE any stress case was scored.
**Everything here is simulation.** This is an extra test run after the swarm210 final result. It does not replace the
headline number (108 -> 6.3 nm) and it does not change the correction.

## What is tested (frozen, not changed, not retuned)
The sensors-only correction "bank V3" of swarm210: `estimators.py` with `estimators.CFG`, byte-identical copy
(sha256 `74d0b77d...e711b23`, same as swarm210). It is fitted on the same 3 calibration runs as in swarm210
(one power run + two temperature runs, recipe V3, same random programme draws) and then used on four temperature
programmes (two single-step, two two-step) per instrument, scan of 512 s starting at the start of the hold ("hold early").
Metric: 3D drift error over the scan, sqrt(mean(ex^2+ey^2+ez^2)) in nm, relative to the scan start, 64 x 64 pixels.

## Step 1 (done, before anything was broken): replay
`repro.py` replays swarm210's final setting (same seed from `swarm210/FREEZE.txt`, 40 instruments, 3 calibration runs, same
scan start and programmes) with the original simulator. Result in `results/repro.json`: uncorrected 107.998 nm [95.5, 122.3],
corrected 6.308 nm [5.27, 7.54]; largest gap to swarm210's saved cases 7e-10 nm. So the setting matches (108 -> 6.3).
The stress simulator `sim.py` with every switch off equals the original simulator to 0 (`results/verify.txt`, check 1).

## How an instrument is broken (what the first attempt got wrong, and what is done instead)
1. The instrument is drawn exactly as in swarm210 (`worlds.make_world`, same random-number order), then CHANGED. The calibration
   runs are simulated ON THE CHANGED INSTRUMENT: a user calibrates the instrument they have. Same 3 runs, same programmes.
   Then the sample is re-mounted (`worlds.remount`) as in swarm210, then the tests.
2. Sensor faults are tested twice: `cal` = present already during calibration (the correction can learn it) and
   `after` = appears after calibration (it cannot).
3. Room drift is a smooth function of time (one phase, period and slope per run), not noise.
4. Radiation/convection goes from each part to the ROOM, never between parts.
5. The 1D model is a finite-difference chain with 12 (holder) and 20 (frame) cells, joined by internal conduction: a real
   heat equation (checked against lumps, against 2x more cells, and with energy balance: `results/verify.txt`).
6. 40 instruments per case. 22 cases. Four distinct temperature programmes per instrument. The same 40 instruments and programmes
   are used in every case, so every case is paired with the unbroken control `C0`.

## Cases (all sizes fixed here; the correction never sees them)
Units: K = kelvin above the 23 C start, W = watt, nm = nanometre. "realistic" = size I expect in a real lab (my assumption);
"strong" = clearly more than that.
| id | what changes | realistic (level 1) | strong (level 2) | why this size |
|---|---|---|---|---|
| C0 | nothing (control) | | | must give about 108 -> 6 nm |
| T1/T2 | heat links and expansion depend on temperature | each heat link slope drawn from -0.1 to +0.3 %/K; expansion slope 0.03-0.35 %/K depending on material (Cu, Macor, Si, Al, steel) | all slopes x3 | Macor conductivity falls ~0.1 %/K near room temperature, steel and air rise 0.15-0.3 %/K, Cu ~0; expansion coefficients rise slowly with T (textbook trend, approximate, not looked up in this run). Over a 15 K step the links change by up to 4.5 % (level 2: 13.5 %) |
| R1/R2 | radiation + natural convection to the room, on top of the linear leak | areas stage 15, holder 40, sample 2, head 120, frame 400 cm2 (each x lognormal 0.3), emissivity 0.3/0.85/0.7/0.6/0.8; flux = eps*sigma*(T^4-Troom^4) + 1.3*dT^1.25 W/m2 | areas x3 | physical laws for small painted/oxidised parts in still air. At 20 K the holder alone loses an extra 0.66 W (its linear leak: 0.8 W), so the loss is clearly curved, not linear |
| M1/M2 | room temperature drifts | air-conditioning cycle +-0.5 K, period 20-40 min, plus trend up to +-0.5 K/h | +-1.5 K, period 10-60 min, trend up to +-2 K/h | a lab with a +-0.5 K controller dead band is typical; sun on a window, a door or a running pump gives the strong case. swarm210 used up to +-0.3 K |
| W1/W2 | warm start: the instrument is still warm from a previous run (random 5-30 K run with 15-40 min hold) | 30 min of rest before every run | 10 min of rest | operators run back-to-back; the frame (73 min time constant) is not yet at room temperature. Applies to calibration and test runs alike |
| D1 | holder and frame are chains of small cells | frame: 20 cells, steel, end-to-end 0.225 W/K (30 cm2 x 20 cm, k = 15 W/m/K), holder as lump | | the frame is the big slow part and the only one where leak (0.5 W/K) exceeds its own conduction, so gradients are real |
| D2 | same + holder chain | frame 20 cells + holder 12 cells, holder end-to-end 0.30 W/K (assumed = nominal holder-sample link) | | sensors sit at fixed cells along the holder |
| L1c/L1a | sensor delay (first-order lag) | sensor S1 (the most useful one in swarm210) lags with tau = 20 s | all four sensors, tau = 60 s | a sensor potted in epoxy on a metal block responds in 5-20 s; a poorly bonded one in a minute |
| L2c/L2a | | | | `c` = present in calibration, `a` = appears after calibration |
| X1c/X1a | sensor offset that follows the heater power (cable/electronic pick-up) | S1 and S2 read +0.02 K per W of heater power (up to +0.5 K at 25 W) | all four, +0.06 K/W (up to 1.5 K) | heater leads next to sensor leads |
| X2c/X2a | | | | |
| O1a | constant offset after calibration | S1 +2 K, S3 -1 K | | a constant offset cancels exactly in "drift since scan start"; included to show that |
| A1 | all physics together, realistic size | T1 + R1 + M1 + W1 (30 min) + D1 | | the realistic everything-at-once case |
| A2 | A1 plus sensor faults appearing after calibration | A1 + L1a + X1a | | worst realistic combination |

## Decision words (fixed now; used exactly in REPORT.md)
Unit: 160 cases = 40 instruments x 4 temperature programmes, scan at the start of the hold. U = uncorrected error, C = error after
the frozen correction. r = C/U per case. `share_worse` = share of cases with C > U. Means are over the 40 instruments (programmes
averaged first), intervals are 95 % bootstraps over instruments (20000 resamples, seed 0).
- **HOLDS**: median r <= 0.10 AND share_worse <= 5 % AND mean C <= 2 x mean C of the control C0 (same instruments).
  (the first two are the swarm210 "solved" rule; the third says the error did not more than double.)
- **BREAKS**: median r > 0.50 OR share_worse > 25 % OR mean C > mean U.
- **DEGRADES**: anything else (works, but fails the HOLDS rule).
No case gets another word. Cases near a limit are named in the report but keep their word.

Comparison with the alternatives that need NO calibration (same cases, same scans, same errors in nm): for each alternative X the paired
difference (C - X) per instrument; **BETTER** if the 95 % interval of the mean difference is below 0, **WORSE** if above 0,
**SAME** if it contains 0. Alternatives: (a) wait 10 min then scan, no correction; (b) wait 10 min then scan with the correction;
(c) 2 re-visits (start and end of the scan, straight line between them, applied after the scan); (d) re-visits every 64 s
(9 re-visits), cubic interpolation, after the scan; (e) the same, live; (f) correction + re-visits (swarm210 "fused", after).
Time cost per scan (assumption, stated, sensitivity given): a re-visit costs 20 s (a small re-scan of a reference feature);
waiting costs 600 s; the correction costs 0 s per scan but one-off time of the 3 calibration runs (mean of their real programme
lengths, computed from the runs) and a trackable feature during them. Re-visit time of 10 s and 60 s is shown as arithmetic only.

## Gate before anything is claimed
The control C0 on the final instruments must give uncorrected 85-135 nm and corrected 4.0-9.5 nm. If not, the whole stress test is
declared invalid and reported as such (no retuning). Calibration runs per instrument: 3 (V3), never 5.

## Development and final
- Development: seed 424242, instruments 0-11, only for debugging code, timing and looking at sizes of effects. Sizes and rule
  above are not changed to improve results. Any change before the freeze is logged under "Amendments" with the reason.
- Freeze: SHA-256 of `PLAN.md`, `sim.py`, `core.py`, `stress.py`, `analyze.py` and the three swarm210 files goes into `FREEZE.txt`;
  the final seed is the first 12 hex digits of it, so the final instruments did not exist before the freeze.
- Final: `stress.py final`, 40 instruments x 22 cases, run once (it refuses to run again). Then `analyze.py` applies the words above.
  Nothing is changed afterwards. Figures and REPORT.md read only the saved files.
- Not covered (stated limits): power-controlled holds (only temperature holds are scored here), scans late in a hold (reported as
  information, no decision word), piezo creep, a real instrument.

## Amendments
**Amendment 1 (17 Dec ~03:00, after the first development run, before the freeze).** Reason: the development run showed that 2 re-visits
alone are poor early in a hold (about 37 nm), so a fair no-calibration option was missing, and that the sensor-lag fault breaks the
correction, so the boundary should be located. Changes: (i) new alternative (g) "wait 10 min, then 2 re-visits (start and end of the
scan), straight line", cost 600 s + 2 x 20 s; (ii) nine extra "dose" cases Z1a-Z9a that only vary the size of an already planned fault
(lag S1 5/10/40 s after calibration; room +-1 K and 1 K/h, +-3 K and 4 K/h; warm start with 2 min rest; temperature dependence x6;
radiation areas x10; heater pick-up 0.2 K/W on all sensors after calibration). They get the same decision words, are reported separately
as "dose series", and are not among the 22 planned cases. No size, rule, threshold or gate of the planned cases changed. The development
results seen so far (12 instruments): all planned cases HOLDS except M2, L1a, L2c, L2a, A1, A2 (not HOLDS).
