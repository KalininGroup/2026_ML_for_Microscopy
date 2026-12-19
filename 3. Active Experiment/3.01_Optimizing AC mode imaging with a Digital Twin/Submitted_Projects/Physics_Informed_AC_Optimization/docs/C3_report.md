# Challenge 3: the fastest attractive-mode scan. A vs B vs C vs D

[Submission overview](../README.md) · [Data access and reproduction](DATA.md) · [Walkthrough](../notebooks/C3_fastest_attractive_scan.ipynb)

All numbers come from saved files. Each section says whether it is **saved-data analysis**
(A's runs from before this work, re-read offline), an **offline check** (no twin), a **live
measurement** or a **blind** result. Regenerate the tables and figures with
`py -3.14 scripts/c3x_analyze.py` (writes `results/c3x/summary.md`, `summary.csv` and
`results/c3x/figures/`). The methods and the saved-data analysis of A are written out in
[C3_report_methods.md](C3_report_methods.md).

## Summary

**Recommendation: B** (`py -3.14 -m afmac.c3x --algo B`), the physics-informed boundary
search. A stays available unchanged (`--algo A`). C and D performed the same as B within the
run-to-run scatter; B is the simplest of the three (deterministic, no model), so it is the
one recommended. By the provisional ranking rule D comes first, by one qualifying run
(14/22 vs 13/22); that run is a 5.7 vs 6.3 nN single-pixel peak on dev c05, inside the
scatter shown by the repeat set, and D's adaptive part has a design flaw (below).

**Follow-up B3** (`--algo B3`, [section below](#follow-up-b3-b-with-its-benchmark-fixes)): a
revision of B aimed at its two weaknesses, tested on a fresh blind set (seed 2718, drawn
after B3 was frozen). Against B on those 6 conditions it had the **same median frame rate
(× 1.00) with a lower peak force (× 0.46, lower on 5/6)**, the same number qualifying (4/6,
A 3/6 with one more crash), and a slightly larger topography error (× 1.09, larger on 6/6).
It fixed one stiff/soft sample, not the other, and lowered AC160 forces by 35-60 % without
reaching 2 nN. **B stays the recommendation for the fastest scan**; B3 is the gentler
option on AC240.

Live: 130 runs on the twin (smoke 3, dev 24 + 24 after the one revision, val 40, blind 30,
repeat 9; 4 of them crashes of A), about 3.8 h of twin time (22:30-02:20 EST).

| dev + val + blind (22 conditions) | default (1 Hz) | A | B | C | D |
|---|---|---|---|---|---|
| crashed | 0 | **4** | 0 | 0 | 0 |
| qualifies (≥ 99.9 % attractive, f99 ≤ 2 nN, peak ≤ 6 nN, fidelity) | 0/22 | 13/22 | 13/22 | 13/22 | 14/22 |
| 100 % attractive | 14/22 | 16/22 | 20/22 | 21/22 | 21/22 |
| median effective line rate (Hz) | 1.00 | 2.33 (of 18) | 2.56 | 2.77 | 2.68 |
| median instrument time, tuning + frame (s) | 32.0 | 46.7 | 23.6 | 22.4 | 23.0 |
| median wall time (s) | 97 | 143 | 80 | 79 | 76 |
| median final-image peak / f99 (nN) | 70 / 48 | 1.5 / 0.9 | 1.8 / 1.0 | 1.8 / 1.0 | 1.8 / 1.1 |
| largest tuning-line peak (nN) | – | **487** | 118 | 115 | 118 |

Paired per condition, A → B (18 conditions where A completed; sign test):

* **end-to-end time:** instrument time × 0.48 (B shorter on **18/18**), wall time × 0.53 (17/18).
  A's tuning alone (median 34 s of scanning) is longer than a default 32 s frame, so
  **end to end A is slower than the twin defaults** while B is faster;
* **frame rate:** × 1.10 median (B faster on 12/18, p = 0.24, not significant over all sets);
  on the **blind** set × 1.83 (3 of the 4 conditions A completed; A crashed on the other 2);
* **topography error** (vs Truth, offline): × 0.99 (B lower on 14/18, p = 0.03);
* **tuning force:** largest tuning-line peak × 0.57 (B lower on 15/18); A's ladder and gain
  ramp went to 110-487 nN on 5 conditions (and 36-63 nN on 4 more), B's above 20 nN on 4
  (single lines at its top amplitude rung, after which it steps back);
* **final-image peak force:** × 1.21 (B higher on 13/18). This is B's weak point: on the two
  stiff/soft validation samples B, C and D left 3-8 single readings of 17-26 nN at an
  attractive phase (1-11 readings of 8192 per image), where A (lower amplitude, 13.3 nm)
  stayed at 1.6-1.8 nN.

Blind (6 conditions drawn from seed 4242 after B/C/D were frozen; one on AC160):

| blind | A | B | C | D |
|---|---|---|---|---|
| x00 stiff/soft | 1.19 Hz, **99.72 %** (23 misses) | 2.28 Hz, 100 % | 2.85 Hz, 100 % | 2.28 Hz, 100 % |
| x01 lamellar | 2.33 Hz | 4.10 Hz | 4.37 Hz | 4.10 Hz |
| x02 sinusoidal | 2.33 Hz | 2.02 Hz | 2.30 Hz | 2.02 Hz |
| x03 blazed | 3.27 Hz (487 nN in tuning) | 6.56 Hz | 5.94 Hz | 6.56 Hz |
| x04 flat | **crashed** (rate > 10 Hz) | 9.00 Hz, 0 nN | 9.00 Hz | 9.90 Hz |
| x05 lamellar AC160 | **crashed** (rate < 0.1 Hz) | 1.00 Hz, f99 7.5 nN (no clean window) | same | same |

All final images of B/C/D on the blind set are 100 % attractive.

What the measurements say about the problem:

1. **What limits speed is the amplitude response time.** τ = Q/(π f0) = 0.63 ms on AC240;
   a pixel lasts 1/(2·128·rate). The trace-retrace error grows roughly in proportion to
   τ/dwell and passes A's fidelity limit (3 × its 1 Hz value) at τ/dwell ≈ 0.4-0.6, i.e.
   2.5-4 Hz on AC240 ([figure](../results/c3x/figures/physics_tr_vs_tau_dwell.png)). Faster
   only works where the relief is small (flat 9 Hz, shallow sinusoid 9 Hz, the 4.7 nm
   lamellae 4.1 Hz).
2. **Tall steep relief is slow for a physical reason.** The tracking reserve A0(1 − r) must
   cover the downhill drop per response time; larger A0 or lower r gives more reserve but
   impacts on the uphill edge (6-14 nN). The 34 nm lamellae (c01) stay at 1.5-2 Hz with
   every algorithm, and the attractive image keeps only about half of the step height that
   the repulsive default image shows (relief retention 0.52, all of A/B/C/D).
3. **Tuning cost dominates end-to-end time.** A frame at 4 Hz takes 8 s; A spent 21-41 s
   tuning. B spends 10-15 s (12-18 lines on AC240, budget 24).
4. **Phase alone is not "gentle".** The twin defaults are 100 % attractive by phase on 14/22
   conditions with a median peak of 70 nN; blazed walls give 30-50 nN impacts at an
   attractive phase for every algorithm (c03). Force is scored separately.
5. **AC160 cannot meet 2 nN at f99 in attractive mode here** (A: 2.36 nN on v03 then crashed on
   v05 and x05; B/C/D: 6-13 nN at every amplitude they tried, 12-25 nm). B/C/D then image at
   1 Hz at the gentlest point measured, 98.8-100 % attractive; the result says
   `feasible: False`. This matches the C1 finding that 1-3 nN caps are infeasible on AC160.

## Running on an unknown sample

```
py -3.14 -m afmac.c3x --algo B
```

It refuses to start if a run is already queued or running on the account, changes only the
scan, tune and feedback settings (never the sample), keeps the presented scan size, points,
lines and angle, and saves the full record (every tuning line, every supervisor decision,
both clocks) under `results/c3x/runs/`. The key is read from `SMARTAFM_KEY` or
`~/.smartafm/key`. No algorithm reads Truth, NormMean, the tip radius or sample parameters
(`tests/test_c3x.py` checks the package source). The future unknown sample was not used in
any of this work.

## Results by set (live)

Full tables: [results/c3x/summary.md](../results/c3x/summary.md). Figures:
[rate and time per condition, dev](../results/c3x/figures/rate_time_dev.png),
[val](../results/c3x/figures/rate_time_val.png),
[blind](../results/c3x/figures/rate_time_blind.png);
[rate vs fidelity and force](../results/c3x/figures/pareto.png);
[tuning force and rate per line, A vs B](../results/c3x/figures/tuning_traces_dev.png);
[images and non-attractive maps](../results/c3x/figures/images_blind.png) (also `_dev`, `_val`);
[D's line rates](../results/c3x/figures/d_line_rates.png).

| set | A qualifies | B | C | D | B/A eff. rate (median, completed A) | B/A instrument time |
|---|---|---|---|---|---|---|
| dev (8; seen in development) | 5/8 | 5/8 | 5/8 | 6/8 | 1.08 | 0.43 |
| val (8; 2 on AC160) | 5/8 (2 crashed) | 4/8 | 4/8 | 4/8 | 1.08 | 0.54 |
| blind (6; 1 on AC160) | 3/6 (2 crashed) | 4/6 | 4/6 | 4/6 | 1.83 | 0.46 |

Why runs did not qualify (B; the same conditions for C and D):

* AC160 (v03, v05, x05): no attractive point with f99 ≤ 2 nN (above).
* stiff/soft val v02, v06: single readings of 17-26 nN at an attractive phase in the final
  frame (B: 3 and 8 readings of 8192); f99 0.6-1.3 nN.
* dev c03 blazed: 47-51 nN at the blaze wall (A: 48 nN, default: 105 nN).
* dev c01: relief retention 0.52 (the physical limit above; A the same).
* blind x04 flat: relief retention 0.67 against the default image, although B's topography
  error is 18 % *lower* than the default's. On a flat sample the "relief" of the default
  image is contact noise; the frozen criterion is not noise-aware there. It is reported as
  failed because the criterion was frozen before the run.

A additionally: 4 crashes (rate outside 0.1-10 Hz: its speed ladder has `rate_max = 40` and
its guard halves the rate without a floor), blind x00 at 99.72 % (23 misses), and in the
repeat set c01 at 99.13 % (71 misses) at an effective 0.46 Hz.

**C** (GP rate search) chose rates within ±25 % of B's (paired 1.00, C faster on 10/22),
used the same tuning time (× 0.99) and the same force. Like the C1 and C2 comparisons, a
model-based search brought no measurable gain here: the rate is one dimension and the
deterministic bracket closes in 3-6 lines.

**D** (adaptive line rate in the final frame) equals B in median (paired 1.00; faster on
7/22, slower on 5/22, equal on 10). Its rule is a one-way ratchet: one line slightly over the
trace-retrace limit slows it (dev c00: 0.61 vs 0.60 nm), while speeding up needs a line at
≤ 0.6 × the limit, which does not occur near the tuned rate. It helped where the tuned rate
had margin (flat x04 9.9 Hz, c02 7.3 Hz). A symmetric dead band would be the fix; it was
not made, because it could no longer be tested blind.

## Revisions (disclosed)

* Smoke test (B on c01, c02): B rejected a fully attractive c01 line because 7/256 readings
  had the amplitude halfway back to free, then fell back to a 13.7 nN point. Fixed before
  the benchmark (≤ 5 % such readings; the fallback picks the gentlest line). The failed run
  is kept (`results/c3x/smoke/`).
* After the dev set (v2, frozen 23:20 EST before val and blind): the final rate must come from
  a measured good line whose peak was ≤ 3.6 nN (dev c05: 4.4 nN in tuning became 7.1 nN in the
  frame); an oscillation-only failure in the rate search gets one gain cut × 0.7 (dev c04);
  the supervisor slows down for an attractive-phase force spike once per frame (dev c03:
  slowing did not remove the blaze-wall spikes and cost 40 % of the rate). The first dev pass
  is kept as B1/C1/D1; v2 changed the dev medians little (B1 → B rate × 1.00, 2/8 faster).
* The acceptance criteria in `scripts/c3x_analyze.py` were frozen at about 22:45 EST before any
  val or blind run. The blind parameters were printed by a dry run before the benchmark; no
  run was made on them before the freeze.

## Repeatability (live)

Dev c01, c03, c07 run once more with the same code (A, B, D):

| cond | algo | eff. rate dev / repeat | non-attr. dev / repeat | peak nN dev / repeat | total sim-s dev / repeat |
|---|---|---|---|---|---|
| c01_lamellar | A | 1.67 / 0.46 | 12 / 71 | 2.2 / 2.7 | 40.5 / 84.6 |
| c01_lamellar | B | 1.64 / 1.64 | 1 / 1 | 1.8 / 1.7 | 29.2 / 29.2 |
| c01_lamellar | D | 1.66 / 1.51 | 0 / 0 | 1.8 / 1.7 | 29.1 / 30.9 |
| c03_blazed | A | 2.33 / 2.33 | 0 / 0 | 48.0 / 45.5 | 52.1 / 52.1 |
| c03_blazed | B | 2.01 / 2.01 | 0 / 0 | 47.4 / 48.0 | 26.5 / 26.5 |
| c03_blazed | D | 1.89 / 1.94 | 0 / 0 | 48.5 / 45.1 | 27.5 / 27.1 |
| c07_lamellar | A | 3.27 / 3.27 | 0 / 0 | 1.1 / 1.1 | 51.2 / 51.2 |
| c07_lamellar | B | 5.83 / 5.83 | 0 / 0 | 1.1 / 1.1 | 15.9 / 15.9 |
| c07_lamellar | D | 5.83 / 5.83 | 0 / 0 | 1.1 / 1.1 | 15.9 / 15.9 |

B chose exactly the same settings and rate on all three (identical instrument time); D
within 9 %. A reproduced on c03 and c07 but not on c01: its second run ended at 1 Hz, its
guard then slowed to an effective 0.46 Hz, and 71 readings were not attractive (first run
1.67 Hz, 12). The c03 blaze-wall peak (45-48 nN) is reproducible for every algorithm.

## Follow-up: B3, B with its benchmark fixes

Requested after the results above ("Fix and test B"), 17 Dec 08:00-09:20 EST. B is unchanged
(`algo_b.py`); B3 is `afmac/c3x/algo_b3.py`, frozen before the fresh blind set was drawn.

**What was changed, and why** (diagnosis from the saved tuning lines):

| B's weakness | cause in the saved lines | B3 change |
|---|---|---|
| v06 stiff/soft: 3-11 readings of 17-26 nN | B settled at 19.2 nm, r 0.7, whose neighbours both failed on force (27.9 nm: 47 nN; r 0.5: 30 nN), so the rest of the frame crossed the boundary | step back one amplitude rung when the rung above and a lower r both failed on force; never climb back to an amplitude that failed |
| v02 stiff/soft: 20 nN readings | gain 24 gave a 21 nN line; B re-measured, saw 1.4 nN, kept gain 24 | a force spike after a gain step counts as a failure (no re-measure) |
| AC160: f99 6-14 nN at every point, imaged at 1 Hz | B scaled the amplitude *up* with √(k/3.43) (start 25 nm); A's ladder on v03 showed force falling with amplitude down to 3 nm | scale with √(3.43/k) (same oscillation energy; no change on AC240): start 3.3 nm, cap 10 nm, up to 4 rungs down, floor 2 nm |
| AC160: nothing meets 2 nN | — | continue the gain and rate search with limits relative to the gentlest attractive line (f99 × 1.25, peak × 1.5, never below 2 / 6 nN); report `feasible: False, force_limits: "relative"`; the supervisor uses the same limits |

Offline: 6 new tests (63 tests pass over C1-C3). Live: 33 runs, about 1.2 h of twin time.

**On the conditions that motivated it** (not blind for B3; dev conditions are a regression
check):

| condition | eff. rate B → B3 (Hz) | peak nN B → B3 | f99 nN B → B3 | attractive % B → B3 | qualifies B → B3 |
|---|---|---|---|---|---|
| v06 stiff/soft (very soft) | 1.54 → 2.88 | **25.8 → 1.9** | 0.64 → 1.51 | 100 → 100 | no → **yes** |
| v02 stiff/soft (rough) | 2.46 → 2.46 | 20.2 → 20.0 | 1.09 → 1.09 | 100 → 100 | no → no |
| v03 flat, AC160 | 1.00 → 2.88 | 7.9 → 4.4 | 6.05 → 2.38 | 100 → 99.976 | no → no (relief retention 0.74) |
| v05 tall lamellar, AC160 | 1.00 → 1.00 | 11.2 → 4.3 | 9.00 → 4.18 | 99.26 → **77.4** | no → no |
| x05 lamellar, AC160 | 1.00 → 1.07 | 9.7 → 6.4 | 7.48 → 4.91 | 100 → 99.963 | no → no |
| dev c00, c02, c05, c07 | ratios 1.00-1.12 | 0.99-1.06 × | — | 100 → 100 | 3 yes, c05 no (6.2 nN), as B |

* v06 is fixed by the step-back (19.2 → 13.3 nm), and the frame is also faster because the
  supervisor no longer has to slow down.
* v02 is **not** fixed: B3 stopped at gain 19.5 instead of 24, but the 20 nN readings stayed.
  They come from the sample's stiff domains at 13.3 nm, r 0.35; A avoided them at r 0.3 to
  0.4 with a gentler gain. B3 has no rule that finds that.
* **Regression on v05:** none of the small AC160 amplitudes (2.2-3.3 nm) was attractive on
  the 60 nm lamellae, so B3 imaged at 1 Hz at its gentlest line, which was 77 % attractive.
  B (25 nm) was 99.3 % attractive there at 9 nN. B3 should fall back to the larger amplitudes
  when the small ones are not attractive; that was not added (it could not be tested blind
  in the time left).

**Fresh blind set** (seed 2718, drawn after B3 was frozen; y00-y03 AC240, y04-y05 AC160):

| blind3 | A | B | B3 |
|---|---|---|---|
| y00 stiff/soft | 4.57 Hz, 0.6 nN | 6.56 Hz, 0.5 nN | 6.56 Hz, 0.5 nN |
| y01 lamellar | 3.27 Hz, 2.3 nN | 3.64 Hz, 4.6 nN | 2.88 Hz, 1.6 nN (step-back) |
| y02 sinusoidal | 3.27 Hz, 1.8 nN | 4.61 Hz, 1.9 nN | 4.61 Hz, 1.8 nN |
| y03 blazed | 1.67 Hz, **99.88 %** (10 misses) | 2.88 Hz, 5.6 nN, 1 miss | 2.28 Hz, 2.2 nN, 100 % (step-back) |
| y04 flat, AC160 | 1.67 Hz, f99 2.13 nN | 1.00 Hz, f99 5.80 nN | 1.80 Hz, f99 2.21 nN (relative limits) |
| y05 lamellar, AC160 | **crashed** (rate < 0.1 Hz) | 1.00 Hz, f99 8.14 nN, 100 % | 1.00 Hz eff., f99 5.34 nN, **99.76 %** (20 misses) |
| qualifies | 3/6 | 4/6 | 4/6 |
| median total instrument time (s) | 42.8 | 21.1 | 24.4 |

Paired B → B3 on blind3 (6 conditions, sign test): effective rate × 1.00 (0.79-1.80; B3
faster on 2/6), peak force **× 0.46** (lower on 5/6, p = 0.22), f99 × 0.78 (lower on 5/6),
topography error **× 1.09** (larger on 6/6, p = 0.03), total instrument time × 1.05. None
of the y04/y05 results qualifies: AC160 still does not reach f99 2 nN in attractive mode, but
B3's relative limits cut its force by 35-60 % and on the flat sample doubled its rate, at the
cost of 20 non-attractive readings on the lamellae. A crashed for the fifth time on the same
out-of-range scan rate.

**Verdict.** B3 does what the step-back and the energy scaling were meant to do (lower peak
force at about the same rate on AC240; lower force on AC160), does not fix v02, and has one
new failure mode (small AC160 amplitudes not attractive on tall relief). It does not qualify
more conditions than B. For the stated goal, the fastest scan, B remains the recommendation;
choose B3 when a lower peak force matters more than about 9 % more topography error.

## Limitations

* The force thresholds (f99 2 nN, peak 6 nN) are A's engineering choices, not organizer
  rules; with a 3 nN peak cap B would be stricter but slower, with 10 nN the stiff/soft runs
  would qualify.
* The tuning strip (64 lines at aspect 8:1) samples one band of the sample; features
  elsewhere in the frame (the stiff/soft spikes) are met only by the supervisor, which can
  slow down or soften but cannot prevent a first impact.
* The fidelity criteria use the twin-default image at 1 Hz as the reference (it is repulsive,
  70 nN) and Truth offline; the relief-retention test is not noise-aware on flat samples.
* Wall time depends on server load; instrument time (Σ 1/rate) is the reproducible clock.
* 22 conditions and 3 repeats. B repeated exactly on 3/3, but small differences between the
  versions (B vs C vs D, ratios 0.9-1.1 on single conditions) come from different tuning
  lines landing on different parts of the sample and are within what one repeat can show.
* AC160: no algorithm here reaches f99 ≤ 2 nN in attractive mode. B3's smaller amplitudes
  (2-3 nm) and relative limits got to 2.2-2.4 nN on flat samples and 4-5 nN on lamellae,
  and lost the attractive regime on 60 nm lamellae.
* B3 was tested blind on 6 conditions only, with no repeats.

## Files

* `afmac/c3x/`: `features.py` (coverage classes, forces, physics), `algo_b.py`, `algo_c.py`
  (GP, numpy only), `guard.py` (supervisor; D = adaptive), `drive.py` (twin limits, time
  accounting), `runner.py`, `toy.py` (offline toy model), `__main__.py`.
* `scripts/c3x_offline.py` (saved-data analysis of A), `scripts/c3x_benchmark.py` (resumable;
  waits for an idle twin; never overwrites; errors kept), `scripts/c3x_analyze.py`,
  `scripts/make_c3x_notebook.py` → `notebooks/C3_fastest_attractive_scan.ipynb`.
* `afmac/c3x/algo_b3.py` (follow-up B3); `scripts/c3x_benchmark.py --set fix | blind3`.
* `tests/test_c3x.py` (27 offline tests, including the isolation check and 6 for B3).
* `results/c3x/{offline,smoke,dev,val,blind,repeat,fix,blind3,logs,figures}`, `summary.md`,
  `summary.csv`.
