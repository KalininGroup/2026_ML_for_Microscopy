# Challenge 3: methods and saved-data analysis (part of docs/C3_report.md)

## Conventions verified on the twin

* **Frame time.** The twin reports scan time = lines / scan_rate (32 s at 1 Hz for 32 lines):
  `scan_rate` is the **line** rate, one line = trace + retrace. Per direction a pixel lasts
  1 / (2 · points · rate); the tip moves at 2 · scan_size · rate (turnarounds ignored).
* **Phase.** After `core.prepare_ac` (auto-tune + `center_phase`) the free phase is 90°;
  a reading is attractive when its phase is **strictly** above 90°. Every reading of every
  line (trace and retrace, 2 × 128 × 32 = 8192 per image) is counted; none is dropped.
* **Limits.** scan_rate 0.1-10 Hz, setpoint_ac 10 mV-5 V: `afmac/c3x/drive.py` clamps both
  (the shared `core.setpoint_for` clips at 10 V, which broke B/C on AC160 in C2).
* **Time accounting.** Two clocks are reported separately: **instrument time** (Σ 1/rate over
  every line the tip scanned: tuning lines + final frame) and **wall time** (dominated by
  server compute: one 7 s final frame took about 25 s of wall time). The twin defaults scan
  one 32 s frame with no tuning, so their instrument time is 32 s.

## Physics features (`afmac/c3x/features.py: physics`)

| quantity | formula | AC240 value |
|---|---|---|
| setpoint amplitude | A_sp = r·A0 | |
| tracking reserve | A0 (1 − r) | 27.9 nm, r 0.4: 16.7 nm |
| oscillation energy | ½ k A0² | |
| amplitude response time | τ = Q / (π f0) | 0.63 ms |
| pixel dwell | 1 / (2 · points · rate) | 3.9 ms at 1 Hz, 0.39 ms at 10 Hz |
| τ / dwell | | 0.16 at 1 Hz, 1.0 at 6.2 Hz, 1.6 at 10 Hz |

At about 6 Hz on AC240 a pixel lasts as long as the amplitude needs to report a change:
above that, faster scanning can only trade fidelity. AC160 (Q 450, f0 300 kHz) has
τ = 0.48 ms, similar.

## Saved-data analysis of A (`scripts/c3x_offline.py`; A's runs from before this work)

Recomputed from `results/bench/c0X_*_c3.json` and the defaults' `_default.json`:

| cond | final rate | tuning lines | tuning instr. s | total instr. s (default 32) | wall s (default) | tuning peak | final peak | non-attr. |
|---|---|---|---|---|---|---|---|---|
| c00 stiff/soft | 4.57 | 42 | 36.5 | 43.5 | 135 (95) | 28 nN (gain 42.8) | 1.4 | 0 |
| c01 lamellar | 1.67 | 24 | 21.3 | 40.5 | 124 (96) | 14 nN (window) | 2.2 | 12 |
| c02 sinusoidal | 6.40 | 48 | 41.5 | 46.5 | 176 (98) | **242 nN** (window) | 0.8 | 0 |
| c03 blazed | 2.33 | 42 | 38.4 | 52.1 | 168 (98) | 54 nN (window) | **48.0** | 0 |
| c04 flat | 4.57 | 42 | 36.6 | 43.6 | 134 (93) | 63 nN (window) | 1.6 | 0 |
| c05 lamellar | 1.19 | 22 | 21.2 | 48.1 | 141 (94) | 9 nN | 2.0 | 0 |
| c06 stiff/soft | 3.27 | 37 | 32.4 | 42.2 | 132 (95) | 14 nN (gain 42.8) | 1.4 | 0 |
| c07 lamellar | 3.27 | 46 | 41.4 | 51.2 | 159 (96) | **214 nN** (window) | 1.1 | 0 |

Findings, each checked in the files:

1. **The frame speed-up (median 3.27×, max 6.40×) is real, but end to end A was slower than
   the defaults** in instrument time (0.61-0.79× of one 32 s frame) and in wall time
   (124-176 s vs 93-98 s). The README's "median 3.27×" is the frame-only number.
2. **Tuning forces.** The window ladder climbs from 3 nm in ×1.45 rungs at four r values each
   up to 40-58 nm, past the onset of repulsive tapping (57 nN at 40 nm r 0.7 on c02), then
   jumps back to 27.9 nm at r 0.95 / 0.4 (242 nN and 111 nN on the first lines after that
   jump). The gain ramp then crosses the loop's stability limit (95-136 nN at gain 33 on c02
   and c07; f99 24 nN at 42.8 on c00). Window lines are 13-35 of A's 22-48 tuning lines
   (29-35 of 42-48 on the five samples where the ladder reached 27.9 nm or more).
3. **c01's 12 non-attractive readings** are 11 tracking losses (amplitude more than halfway
   back to free, phase falling to ~90°) at retrace pixels 94 and 17, the same downhill edges
   on 11 lines, and 1 near-reference reading. A's guard answers any miss by raising r
   (gentler), which reduces the tracking reserve: the wrong remedy for this cause.
4. **c03's 48 nN** final-image peak (line 21, retrace pixel 117) was at a reading whose phase
   was 124° (attractive) on a rising edge (2.7 nm/pixel): an impact on an uphill, not a
   switch to the repulsive branch. The phase criterion alone does not see it.
5. **Flat sample (c04).** The amplitude error is noise with negative lag-1 correlation; A's
   lag-1 < −0.15 test read it as oscillation and cut the gain to 7.5 (the C2/B2 lesson). Its
   85 % relief test then judged a 1 nm surface.
6. **Tall lamellar samples (c01, c05)** ended at 1.2-1.7 Hz with A0 9.15 nm, r 0.6-0.8:
   reserve 1.8-3.7 nm against 13-35 nm steps. Larger A0 or lower r gave 6-14 nN peaks on the
   uphill edges, so the reserve cannot grow without force: these samples are slow for a
   physical reason.
7. **"84 of 303 tuning lines below 9 nm"**: the files give 83 (12 on six samples, 9 and 3 on
   the two tall lamellar ones). Removing those rungs would not have changed any chosen A0
   (offline replay of A's selection rule on its recorded candidates).
8. **The twin defaults** (auto-tune, 0.8 V, gain 30) are 100 % "attractive" by phase on c00 but
   with a 5 nN median force and contact on every reading: phase alone does not mean gentle.
   Force is scored separately below.

## Algorithms

* **A** — unchanged (`afmac.challenges.fastest_attractive`).
* **B** — `afmac/c3x/algo_b.py`. Window: engage at r 0.9, measure A0 = 9.15 nm (scaled
  √(k/3.43)) at r 0.7; on failure choose the remedy by cause (force → r 0.8 then smaller A0;
  tracking loss → r 0.5 then a larger A0); climb one ×1.45 rung at a time while clean, never
  above 27.9 nm (A's largest choice), step back one rung through a gentle r 0.9 line; then try
  r 0.5 and 0.35 for more reserve. Gain 15 → 19.5 → 24, stopping at the first line that is not
  clean or whose amplitude error does not fall. Rate: 2× then ×1.6 steps, then geometric
  bisection √(lo·hi) until hi/lo ≤ 1.25; a fidelity-only failure first buys reserve once
  (r − 0.1, down to 0.3); an oscillation-only failure gets one gain cut × 0.7 (v2). Final rate
  0.9 × the fastest measured good rate whose line peak was ≤ 3.6 nN (v2; before v2: 0.9 × the
  fastest good rate). Budget 24 lines.
* **C** — `afmac/c3x/algo_c.py`. B's window and gain stages, then a constrained, cost-aware
  GP search of ln(rate): Matern-5/2 GPs of ln(tr_rt / limit) and ln(0.85·relief_ref / relief);
  hard failures (coverage/force/oscillation) enter as ≥ 2× the limit; next rate = argmax of
  (rate − best) · P(feasible) / (1/rate + 0.5 s) with P ≥ 0.7; bisection fallback; final rate
  from measured good rates only. numpy only.
* **D** — B's tuning; in the final frame the supervisor also adapts the line rate (×1.15 after
  two clean lines with trace-retrace ≤ 0.6 × limit, up to 0.95 × the first bad tuning rate;
  ×0.85 when a line's trace-retrace exceeds the limit). No ML dependency.
  Measured flaw: the speed-up needs tr ≤ 0.6 × limit while one line over the limit slows it,
  so near the tuned rate it only ratchets down (see the report).
* **Supervisor** (`afmac/c3x/guard.py`, all of B/C/D): at most one gradual change per line, by
  cause: oscillation (growth rule) → gain × 0.7; repulsive touch or f99 > 2 nN → r + 0.05;
  6 nN spike at an attractive reading → rate × 0.85 (once per frame, v2); tracking loss → rate × 0.8; never below
  the 1 Hz reference rate; every decision logged.

Acceptance of a tuning line (frozen before the benchmark): no non-attractive reading except
first/turnaround pixels; ≤ 5 % of readings with the amplitude halfway back to free; f99 ≤ 2 nN
and peak ≤ 6 nN (a peak-only failure right after a change is re-measured once); no
oscillation by the growth rule; in the speed stage, trace-retrace ≤ max(3 × ref, ref + 0.5 nm)
and, if the 1 Hz reference relief ≥ 3 nm, relief ≥ 85 % of it (A's fidelity rule).

What only the analysis reads: Truth (topography error), the twin-default image of the same
sample (relief retention). No algorithm reads Truth, NormMean, tip radius or sample
parameters, or changes the sample (`tests/test_c3x.py` checks the package source).

## Development history (disclosed)

* Smoke test (B on c01, c02): on c01 B rejected a fully attractive line because 7/256 readings
  had the amplitude halfway back to free (the rule allowed 1); it then fell back to the
  wrong point (13.7 nN). Fixed before the benchmark: ≤ 5 % such readings; the infeasible
  fallback picks the gentlest attractive line. The failed run is kept
  (`results/c3x/smoke/c01_lamellar_B.json`). c01 and c02 were seen during development.
* The blind set's sample parameters (seed 4242) were printed by a dry run before the
  benchmark; no run was made on them before B/C/D were frozen.

## Follow-up B3 (`afmac/c3x/algo_b3.py`)

B3 reuses B's line checks, speed search, final-rate rule and supervisor, and changes the
following. The motivating evidence and the results are in [C3_report.md](C3_report.md#follow-up-b3-b-with-its-benchmark-fixes).

* **Amplitude scale √(3.43/k)** instead of √(k/3.43): equal oscillation energy ½kA0². It is
  1 on AC240 and 0.36 on AC160 (start 3.3 nm, cap 10 nm). After a force failure it tries up
  to 4 rungs down (B: 2), never below 2 nm.
* **Boundary step-back:** if the amplitude rung above the chosen one failed on force and a
  lower r at the chosen amplitude also failed on force, take the previous rung. An amplitude
  that failed on force (at r ≥ 0.7) is never climbed to again.
* **Gain stage without re-measure:** a line over the peak limit after a gain step counts as a
  failure; B re-measured once and could keep a gain that had just produced a spike.
* **Relative force limits:** when no line meets f99 ≤ 2 nN and peak ≤ 6 nN, take the
  attractive line with the most tracking reserve A0(1 − r) among those within 1.25× the
  lowest f99, set the limits to f99 × 1.25 and peak × 1.5 of that line (never below 2 / 6 nN),
  and run the normal gain and rate search against them. The result records
  `feasible: False`, `force_limits: "relative"`, `f99_max`, `fmax_max`; the supervisor uses
  the same limits. If no tried line is attractive, image at 1 Hz at the gentlest line.
* Budget 26 lines (B: 24).

Frozen at 08:10 EST on 17 Dec, before the blind3 conditions (seed 2718) were drawn. Tests:
`tests/test_c3x.py` class `B3Fixes` (energy scaling, relative limits, step-back, gain spike,
supervisor limits, B unchanged).
