# Challenge 2: stable repulsive mode at the lowest force. A vs B vs C (and B2)

[Submission overview](../README.md) · [Data access and reproduction](DATA.md) · [Walkthrough](../notebooks/C2_stable_repulsive_lowest_force.ipynb)

All numbers below come from saved files; each section says whether it is **saved-data
analysis** (A's runs from before this work, re-read offline), an **offline check** (no twin),
a **live measurement** or a **blind** result. Regenerate the tables with
`py -3.14 scripts/c2x_analyze.py` (writes `results/c2x/summary.md` and `figures/c2x/`).

## Summary

**Recommendation: B2** (`py -3.14 -m afmac.c2x --algo B2`), the physics-informed boundary
search with the corrected oscillation test. A stays available unchanged (`--algo A`).

What was measured live (81 algorithm runs, 4 of them A's AC160 crashes, plus 2 hysteresis maps;
≈ 5 h of twin time, excluding 2 crashed first launches and the runs lost to two session interruptions):

* **Coverage.** A's failures were real and repeatable: 154 *marginal* readings (phase
  90-91.5° at the highest-force pixels) on the stiff/soft samples, reproduced in the repeat
  set, plus 3 crashes on every AC160 condition. B and C had **no marginal reading in any
  of the 23 benchmark runs** (one physics run, B on the 1.5 nm-rough variant, had 1 marginal
  and 2 switching readings at a slope); their only non-repulsive readings were 6 and 5 single first-pixel transients in 23
  runs. Strict 100 %: A 10/20 completed runs, B 18/23, C 19/23; ≥ 99.9 %: A 16/20, B and C
  23/23.
* **Force.** B matched A's frame peak (paired median ratio 0.98, n = 20) but tapped about 5 %
  harder at the f99 and median. On the fresh blind set, B2 was 9 % softer than A at the f99 and
  median (5 of 5 lower) and 3 % at the peak, at 100 % or ≥ 99.9 % coverage.
* **C** (B + Gaussian-process constrained BO) was calibrated (predicted P(stable) 0.98,
  observed 0.96) but did not lower the force beyond B (paired ratio 1.00). It is kept as an
  option; it is not recommended.
* **Efficiency.** B/B2 use 28-31 tuning lines per run, A 40-44.

What the data taught (each finding is in the code now):

1. Repulsion needs a free amplitude above a critical value A_c: 52-72 nm on AC240, and
   155-320 nm on the stiffer AC160 lever (not the 1/√k scaling that equal energy predicts).
   Lowest force = the lowest amplitude that is reliably repulsive.
2. Phase margin and force are not monotonic in r; the first line after a change overstates
   the force by ~15 %; gain near the cliff (42.8) creates first-pixel spikes. B measures r in
   both directions, uses settled lines, and keeps gain ≤ 15.
3. No hysteresis was seen at three amplitudes on AC240 (down and up sweeps agree within 1-2°).
4. On flat samples the amplitude error is noise with negative lag-1 correlation; a lag-1-only
   oscillation test misfires (B, C and A's guard all did). B2 requires the error or force to
   grow as well.
5. Low-force repulsion is not always reachable: tall hard samples on AC160 needed 2.4 µN,
   stiff/soft samples 300-600 nN for every algorithm.

Not claimed: a global minimum force (B searches a 40-line budget), and anything beyond the
twin's phase criterion (on stiff/soft samples the twin's mean force says the tip is
net-attractive on many phase-repulsive pixels).

## 1. Question and rules

The twin is driven in AC (amplitude-modulation) mode. The task: image with the tip on the
**repulsive branch** (it taps the sample at the bottom of each cycle) everywhere, at the
**lowest force**. The twin's phase convention after `core.prepare_ac` (which centres the free
phase at 90°) is: **phase < 90° = repulsive**. A reading of exactly 90° counts as not repulsive.

Scored on the final 32-line image (128 points, trace and retrace: 8192 readings):

* **repulsive coverage**: the fraction of readings with phase < 90°, reported at three
  levels, 100 % (strict), ≥ 99.9 % and ≥ 99 %. No reading is ever dropped; every
  non-repulsive reading is given a cause (section 3);
* **force**: MaxForce (the peak force of each tap) as frame peak, 99th percentile (f99) and
  median; MinForce for adhesion;
* fidelity (feedback error from Truth, scoring only), tuning lines, time.

Algorithms may use the instrument signals (Height, Amplitude, Phase, MaxForce, MinForce and
the settings). Truth, NormMean, the sample parameters and the tip radius are read only by
the evaluation (`tests/test_c2x.py` checks the package source for them).

| version | code | what it is |
|---|---|---|
| **A** | `afmac.challenges.lowest_force_repulsive` | the original solution, unchanged |
| **B** | `afmac/c2x/algo_b.py` (`osc_rule="lag1"`) | physics-informed boundary search, as benchmarked |
| **C** | `afmac/c2x/algo_c.py` | B's coarse search + Gaussian-process constrained BO refinement |
| **B2** | `afmac/c2x/algo_b.py` (`osc_rule="growth"`), `--algo B2` | B with the oscillation test fixed after the flat-sample finding (section 7.4) |

Run on an unknown sample: `py -3.14 -m afmac.c2x --algo B2` (or A, B, C).

## 2. Physics (saved-data analysis and live maps)

**Two branches.** An oscillating tip near a surface can sit in a mostly attractive state
(van der Waals and adhesion pull; phase > 90°) or a repulsive one (it indents the sample at
the bottom of each cycle; phase < 90°). Which state the loop locks onto depends on the free
amplitude A0 and the setpoint ratio r = A_sp/A0.

**Critical amplitude.** The tip reaches the repulsive branch only if the oscillation carries
enough energy to push through the attractive well. Below a critical free amplitude A_c no
setpoint gives repulsion. Measured live by B's ladder and bisection (bracket = highest A0
without a stable repulsive line, lowest with one):

| | A_c bracket (nm) | final peak / f99 / median force (nN) |
|---|---|---|
| anchor (lamellar 12 nm, 10 GPa, 0.5 nm rough, R 15 nm, AC240) | 55.7-59.5 | 65.8 / 39.7 / 20.8 |
| soft (1 GPa) | 67.8-72.4 | 35.1 / 27.7 / 11.7 |
| hard (100 GPa) | 52.2-55.7 | 182.9 / 69.0 / 39.1 |
| rough (1.5 nm) | 52.2-55.7 | 69.3 / 35.8 / 19.9 |
| sharp tip (R 5 nm) | 55.7-59.5 | 48.2 / 25.0 / 14.7 |
| blunt tip (R 40 nm) | 59.5-63.5 | 90.1 / 52.1 / 39.4 |
| AC160 lever | 154.5-165.0 | 224.2 / 180.8 / 110.5 |

Matched experiments (one property changed at a time; one run each, so differences of one
ladder step are within resolution):

* **Stiffness** moves A_c the "wrong" way for intuition: the soft sample needs the *largest*
  amplitude (a soft sample adds little repulsive stiffness, so the tip must dig deeper to
  shift the phase), yet gives the *lowest* force (35 nN peak). The hard sample switches at
  the lowest amplitude but taps 5× harder (183 nN peak).
* **A blunt tip** raises A_c slightly and doubles the median force (39 vs 21 nN); a sharp tip
  lowers the force (48 vs 66 nN peak).
* **Roughness** does not move A_c at this level; it costs coverage (3 readings at a slope).
* **The stiffer AC160 lever** (k = 26 vs 3.4 N/m) needs ~2.8× the amplitude, not the
  1/√k ≈ 0.36× that equal stored energy would predict. The first AC160 hysteresis map was
  placed at 15-27 nm on that (wrong) assumption and found the tip attractive everywhere.
  On the tall, hard v05 sample A_c was 279-318 nm and the force 2.4 µN: there, repulsive
  imaging was **reached but not at a low force**.

**No bistability seen.** Live maps on the anchor (AC240) swept r 0.9 → 0.1 → 0.9 at A0 40, 55
and 75 nm (`figures/c2x/hysteresis_maps.png`). The way down and the way up agree within
1-2° of phase margin at every point: no hysteresis loop at these amplitudes. At 40 nm the tip
is attractive at every r; at 55 nm only r = 0.1 is fully repulsive; at 75 nm every r ≤ 0.6 is.
B still runs a one-line "kick" test (section 5) because the absence of hysteresis here does
not prove it on every sample.

**Margin and force are not monotonic in r** (saved-data analysis, `results/c2x/offline/analysis.json`).
On the anchor the phase margin keeps growing as r falls. On A's stiff/soft runs, it
peaks near r ≈ 0.3 and shrinks below; A's guard drove c00 to r = 0.1, where it kept failing.
Force does not fall monotonically with r either. So B measures both r = 0.25 and r = 0.15
instead of assuming a direction.

**Settling.** The first line after a setting change reads a median 1.15× the peak force of
the next line (39 pairs in A's runs; 62 % > 10 % higher). B judges every candidate on the
*second* (settled) line.

**Phase alone is not the full contact picture** (saved-data analysis; NormMean read only for
analysis). On A's c00 and c06 images, 61 % and 80 % of pixels have a positive mean force,
although > 99 % are repulsive by phase: soft adhesive domains pull on the tip for most of a
cycle and push only at the bottom. MaxForce > 0.05 nN on 100 % of pixels in every image, so a
"contact fraction" from MaxForce carries no information. The challenge's phase criterion is
used for all scoring; the mean-force column in `summary.md` is reported as a caveat (C's
r = 0.05 choice on the c06 repeat is 100 % repulsive by phase and 13 % by mean force).

## 3. What went wrong in A (saved-data analysis, then repeated live)

Recomputed from the raw phase of A's 8 development images, every pixel counted:

| sample | repulsive | non-rep readings | cause |
|---|---|---|---|
| c01, c04, c05 | 100 % | 0 | |
| c02, c03, c07 | 99.988 % | 1 each | first pixel of a trace line, all three at gain 21.4 |
| c00 stiff/soft | 99.756 % | 20 | marginal (phase 90.0-91.1°), at r = 0.10 |
| c06 stiff/soft | 99.390 % | 50 | marginal (phase 90.0-91.5°), at r = 0.25 |

Causes, from the tuning logs:

1. **Gain past the cliff, then backed off to half.** A's gain ramp went until the loop broke
   (gain 42.8: lag-1 of the amplitude error −0.32 to −0.42, median force 320-575 nN, peak up
   to 1001 nN) and settled at 21.4. Line-start transients appeared in all 3 such runs and in
   none of the 5 runs at gain ≤ 12.7. On c02 that single pixel is also the frame's 196.5 nN peak.
2. **Marginal readings on stiff/soft samples** are at the highest-force pixels of the line,
   mid-domain (not edges, not noise: the line's 99th-percentile margin is below the noise
   band). They come from the r-direction guess in point 3 of section 2.
3. **Inflated candidate forces**: A ranks candidates on the first line after a change.

The repeat set re-ran A on c00, c02 and c06 live: 23, 1 and 60 non-repulsive readings, the
same causes (marginal 23 and 60; one first-pixel reading). A also **crashed on all three AC160
conditions** (v03, v05, b03) with `TwinError 400: Setpoint: must be between 10 mV and 5 V`:
its search, built for AC240, asked for a setpoint outside the twin's range.

**Classes used for every non-repulsive reading** (`afmac/c2x/features.py`, first match):
engagement (first 2 pixels of a run), change transient (first 8 pixels after a setting
change), oscillation (line-wide loop signature), tracking loss (amplitude more than halfway
back to free), turnaround (2 pixels at a line end), boundary noise (isolated, within
max(0.5°, 3σ) of 90° on a line whose 99th-percentile margin clears the band), marginal
(within 2° of 90°), switching (the rest: the tip is on the attractive branch).

## 4. Stability features

Per line and per image (`features.py`): phase max, median, 99th and 99.9th percentile;
margin 90 − max phase (and an inner margin excluding 2 edge pixels); repulsive fraction;
longest run of non-repulsive readings; lines affected; peak, f99, f95, median and minimum
force; trace-retrace height disagreement; amplitude error and its lag-1 correlation; the
phase noise (an upper bound from neighbouring-pixel differences, 1.4-2.9° on A's images).
Coverage at 100 % / 99.9 % / 99 % and the class counts are written for every run.

## 5. Algorithms

### B: physics-informed boundary search (`algo_b.py`)

1. **Start gently**: one line at r = 0.9, gain 10 (the C1 attractive gain envelope does not
   transfer; the repulsive cliff was 42.8, so B never goes above 15).
2. **Critical amplitude**: ladder up ×1.3 at r = 0.35 from 15 nm·√(3.43/k) until a line is
   ≥ 90 % repulsive and the next line fully repulsive; then two bisections, each requiring a
   *stable* settled line. Stable = no non-repulsive reading, margin ≥ 3°, no oscillation.
3. **Setpoint map** at that A0: walk r up in 0.1 steps to the edge of the repulsive region
   and refine it by 0.05 and 0.025 (a higher r = gentler tapping); measure r = 0.25 and 0.15
   too, since neither force nor margin is monotonic in r. Every point is judged on its
   settled line.
4. **No robust candidate?** Climb A0 by ×1.12 (at most 3 times) and repeat.
5. **Hysteresis kick**: for the best 3 candidates, scan one line at r_edge + 0.15 (attractive
   side) and return; the candidate must come back fully repulsive.
6. **Gain check**: try gain 7; keep it only if the force drops and trace-retrace stays
   within 1.25×.
7. **Select** the lowest settled peak force among stable candidates; remember r_safe (the
   largest-margin stable r at that A0).
8. **Verify**: 8 lines spread over the full frame at the chosen setting. Fail = any marginal,
   switching or tracking-loss reading, or inner margin < 1°; then try the next candidate
   with ≥ 2° more margin (at most 2 verifications).
9. **Image with the operator guard** (`guard.py`): ignore one-pixel transients; on a
   persistent marginal or switching problem (2+ readings, or 2 lines in a row) step r by
   0.025 toward r_safe (else A0 × 1.05, at most twice); on oscillation or a force spike
   above 3× the first lines' f99, gain × 0.8; on persistent tracking loss, rate × 0.8; after
   8 clean lines with spare margin, relax back toward the chosen r. Every action is logged.
10. **Setpoint ceiling** (added during the benchmark, section 7.3): r is capped so the
    setpoint never exceeds 4.9 V.

Budget: 40 tuning lines (≈ 2 min on the twin at 1 Hz).

### C: B + Gaussian-process constrained Bayesian optimisation (`algo_c.py`, `gp.py`)

Pure BO cannot find the repulsive corner from scratch (nothing is repulsive below A_c, so a
model of "repulsive or not" sees one class until a ladder has done the work). C therefore
runs B's ladder and upward r walk, then fits two GPs over u = (ln A0, r) to the settled lines:

* margin m(u) ~ GP(μ, Matern-5/2 × constant + white noise), margin clipped to [−20°, 30°];
  P(stable | u) = Φ((μ_m(u) − 3°) / σ_m(u));
* ln F_peak(u) ~ GP with the same kernel family, fitted to stable lines only.

It proposes up to 4 points that maximise constrained expected improvement
EI(u) · 1[P(stable) ≥ 0.8], with EI(u) = (f* − μ_F) Φ(z) + σ_F φ(z) on ln F, z = (f* − μ_F)/σ_F,
over random candidates inside a trust region (±0.12 in ln A0, ±0.15 in r) around measured
stable points, never below 1.02 × the largest amplitude known to fail, never repeating a point.
If the GP fit fails or nothing clears P ≥ 0.8, it falls back to B's low-r points. It then runs
B's steps 5-9 and **chooses only among measured points**: a model probability is not a
guarantee.

**Why a GP on the margin rather than a classifier** (offline check, leave-one-out on A's
lines): Brier score 0.040 for the margin GP vs 0.140 for logistic regression with an
interaction term vs 0.218 for a constant; log-loss 0.162 vs 0.431 vs 0.631. GP calibration:
predicted 0.8-1.0 → 94 % stable (n = 81); 0-0.2 → 0.5 % (n = 203). The force GP's median
|ln error| was 0.24, with 86 % of points within 2σ.

## 6. Experiment design and cost

| set | conditions | algorithms | purpose |
|---|---|---|---|
| physics | anchor + 6 matched variants; 2 hysteresis maps | B, map | physics (section 2) |
| dev | the 8 benchmark conditions (seed 2026) | B, C (A's saved runs) | development |
| val | 8 stratified: soft lamellar, hard tall blazed blunt, rough stiff/soft, flat sharp AC160, shallow sinusoidal blunt, tall lamellar AC160, very soft stiff/soft, soft rough blazed sharp | A, B, C | validation |
| blind | 4 from seed 31337 (one AC160), fixed before any run | A, B, C | blind |
| repeat | c00, c02, c06 | A, B, C | repeatability |
| followup | c04, v03, b02 (the flat conditions) | B2 | B2's fix where it matters (not blind) |
| blind2 | 6 from seed 777, one per profile entry, last AC160; drawn after B2 was frozen | A, B2 | blind test of B2 |

Estimated before launch: 70 runs, ≈ 5.3 h of twin time; plus 15 follow-up runs, ≈ 65 min.
Measured: A ≈ 229 s, B ≈ 214 s, C ≈ 230 s per run (median, tuning + verification + image).

## 7. Live results

### 7.1 Coverage and force, all non-physics sets (dev + val + blind + repeat; 23 runs each)

| | A | B | C |
|---|---|---|---|
| crashed | 3 (all AC160) | 0 | 0 |
| final image 100 % repulsive | 10/20 | 18/23 | 19/23 |
| ≥ 99.9 % | 16/20 | 23/23 | 23/23 |
| ≥ 99 % | 20/20 | 23/23 | 23/23 |
| non-repulsive readings, total | 161 | 6 | 5 |
| of which marginal (persistent, at the boundary) | 154 | 0 | 0 |
| of which first pixel of a pass (engagement / turnaround) | 7 | 6 | 5 |
| median tuning lines | 44 | 31 | 33 |

Paired by condition (same sample, first repeat; `summary.md`):

* **B/A peak force**: median 0.98 (n = 20; B lower on 9, within 3 % on 3, higher on 8);
  restricted to runs where both are ≥ 99.9 %: median 0.98 (n = 16).
* **B/A median force**: 1.06 (B higher on 12 of 20). B's settings tap slightly harder on
  average than A's, partly because A's lower-force settings are the ones that fail coverage.
* **B/A feedback error**: 0.99.
* **C/B** peak force 1.00 (C lower on 7, higher on 11 of 23), median force 1.00, feedback 1.00.

So B fixes A's coverage failures (no marginal reading in these 23 runs; A had 154) at the same peak
force, in fewer tuning lines; C's GP refinement does not lower the force further.

**C's model, live**: 50 proposed points; predicted P(stable) averaged 0.98 and 96 % were
measured stable; the measured margin fell within ±2σ of the prediction for 72 %; median
|ln F error| 0.05 (`figures/c2x/c_model.png`). The model is calibrated; there was just
little force left to gain inside the trust region.

### 7.2 Where low force was not achieved

* **v05** (tall 60 nm hard lamellar, AC160): stable repulsion only at A0 ≈ 318 nm; peak
  2.4 µN, median 369 nN (B and C).
* **Stiff/soft val conditions** (v02, v06): 100 % repulsive but peak 377-600 nN for every
  algorithm (A 600 and 546; B 397 and 455; C 458 and 376).
* **Frame peaks are dominated by single pixels.** In 31 of the 73 final images (all sets,
  A's saved dev runs included) the peak is one of the first 2 pixels of a trace pass (the
  slow-axis step and turnaround), median 2.3× and up to 12× the f99
  (e.g. c02: 192 nN peak, 58 nN f99, for A, B and C alike). Report f99 alongside the peak.

### 7.3 The 5 V setpoint ceiling (found live)

`core.setpoint_for` clips the setpoint at 10 V; the twin accepts at most 5 V. On AC160, where
A_c ≈ 150-320 nm, a line at r = 0.95 above A0 ≈ 206 nm asks for more. B and C crashed on v05
on first launch (as A did on all AC160 conditions). The fix lives in `afmac/c2x/drive.py`
(`Ctx`, `r_max`), the guard and the verification; A and the shared core are untouched. The
largest setpoint any B or C run had requested before the fix was 2.31 V, so it cannot have
changed any other run. v05 B and C were rerun once; the crash records are kept
(`results/c2x/val/*.error.txt`) and listed in `summary.md`.

### 7.4 The flat-sample finding and B2

On all three flat conditions (c04, v03, b02) B and C reported "no stable repulsive point"
although their final images were 100 % repulsive with 20-30° of margin. Cause: the
oscillation test (lag-1 correlation of the amplitude error < −0.15). With no topography to
track, the error on a flat sample is noise, whose lag-1 correlation is about −0.31 at gain
10. Topography makes it positive (+0.39 median on other samples). So:

* in tuning, every stable line was rejected as "oscillating", and B fell back to the most
  repulsive measured point (the highest amplitude: more force than needed);
* in the final image, the guard cut the gain ×0.8 on 10-12 lines (to ≈ 0.7), and the
  start-of-line spikes grew (b02: 363 nN for B, 640 nN for C, with f99 52 nN). A's own guard
  did the same on b02 (9 cuts, 193 nN).

Real oscillation looks different. A's three lines past the cliff had lag-1 −0.32 to −0.42
*and* amplitude error 0.023-0.031 (8-20× the line before) *and* median force 320-575 nN.
**B2** requires lag-1 < −0.15 *and* amplitude error > 0.015 (or median force > 3× the
first lines'). Offline check on every logged line: all 3 cliff lines still flagged; false
flags at gain ≤ 15 fall from 194 to 6 of 1802 lines; the rule changes decisions in exactly
the 6 flat-sample runs, so on the other 17 conditions B2 = B.

**B2 on the three flat conditions** (live, `results/c2x/followup/`; not blind for B2):

| condition | A peak / f99 / median (nN) | B | C | **B2** |
|---|---|---|---|---|
| c04 (dev) | 36.2 / 18.8 / 15.7 | 35.8 / 22.6 / 20.3 | 34.9 / 22.5 / 20.3 | **31.0 / 16.8 / 14.2** |
| v03 (val, AC160) | crashed | 98.1 / 91.6 / 88.3 | 96.7 / 91.6 / 88.3 | **78.7 / 74.5 / 72.5** |
| b02 (blind) | 192.6 / 52.8 / 34.9 | 363.0 / 52.0 / 43.0 | 640.3 / 51.8 / 43.0 | **173.5 / 45.4 / 31.8** |

B2 found a stable point on all three, each final image is 100 % repulsive, and its guard made
no oscillation cuts (2 force-spike cuts on b02).

**blind2: B2's blind test** (6 conditions drawn from seed 777 *after* B2 was frozen; one per
profile entry, the last on AC160; A and B2 only; `results/c2x/blind2/`):

| condition | A peak / f99 / median (nN), coverage | B2 peak / f99 / median (nN), coverage | tuning lines A / B2 |
|---|---|---|---|
| n00 stiff/soft | 291.4 / 215.3 / 61.6, 100 % | 410.2 / 195.7 / 56.2, 100 % | 43 / 30 |
| n01 lamellar | 147.9 / 61.8 / 36.9, 100 % | 119.4 / 54.6 / 34.1, **99.927 %** (6 readings) | 41 / 26 |
| n02 sinusoidal | 41.5 / 25.9 / 22.5, 100 % | 44.2 / 23.5 / 20.5, 100 % | 37 / 29 |
| n03 blazed | 30.7 / 14.8 / 8.0, 100 % | 29.8 / 13.7 / 7.2, 100 % | 40 / 23 |
| n04 flat | 23.5 / 13.3 / 10.0, 100 % | 19.8 / 9.7 / 7.0, 100 % | 40 / 23 |
| n05 lamellar, AC160 | crashed (setpoint > 5 V) | 319.7 / 216.6 / 147.2, 100 % | — / 38 |

Paired on the 5 AC240 conditions: B2/A median f99 0.91 and median force 0.91 (B2 lower on
5 of 5 for both), feedback error 0.80 (lower on 5 of 5), peak force 0.97 (lower on 2,
within 3 % on 1, higher on 2: n00's 410 nN is one first-pixel spike; the next-highest
reading is 286 nN). Coverage: A 5/5 at 100 %; B2 4/5 at 100 % and 5/5 at ≥ 99.9 %. B2's n01
readings are 6 isolated pixels on 5 lines within the noise band of 90° (class boundary
noise), not a persistent problem the guard would act on. B2 used 28 tuning lines (median)
against A's 40.

Five paired conditions are few. They are consistent with the rest: on the 20 conditions of
the main sets B (= B2 except on flat samples) matched A's peak force (0.98) with clearly
better coverage, while tapping about 5 % harder at the f99 and median (1.04, 1.06).

### 7.5 Figures (`figures/c2x/`)

* `pareto.png`: peak force vs non-repulsive readings and vs feedback error, one point per run;
* `hysteresis_maps.png`: margin vs r, down and up, at three A0 per lever;
* `matched.png`: critical amplitude and force for the matched experiments;
* `probability_maps.png`: GP P(stable) and GP peak force over (A0, r) from B's settled lines,
  with B's choice (model maps, not measurements);
* `c_model.png`: C's predictions vs measurements;
* `images_dev.png`, `images_val.png`, `images_blind.png`, `images_blind2.png`: height, phase
  (× = non-repulsive reading), MaxForce and trace-minus-retrace for every run;
* `phase_diagram_saved.png`, `map_AC240_saved.png`: A's saved tuning lines in (A0, r).

## 8. Offline checks (no twin)

`py -3.14 -m unittest tests.test_c2x` (21 tests) plus `tests.test_c1x`:
features (a reading of exactly 90° counts as non-repulsive, coverage levels, classes), B
feasible within budget with gain ≤ 15 on toy models, B infeasible when A_c is out of reach,
candidates judged on settled lines, C's fallback when the GP fails, C choosing only measured
points, the guard (transients ignored, persistent marginal → r toward r_safe, oscillation →
gain cut), the setpoint ceiling, both oscillation rules, isolation (no Truth / NormMean /
tip radius in the algorithms; A is the original function). The toy model
(`surrogate.RepToy`) is for testing logic only; no number in this report comes from it.

## 9. Limitations

* One run per condition (three repeated); differences of a few percent in force are within
  run-to-run spread (A's repeats: c00 peak 64.9 → 62.1 nN; B's c00 83.1 → 84.2 nN).
* The peak-force objective is dominated by single start-of-line pixels; none of the
  algorithms controls them directly (B keeps gain ≤ 15, which removes the gain-driven ones).
* "Lowest force" means the lowest *measured* stable setting within a 40-line budget, not a
  global minimum: B samples A0 in brackets of ~7 % and r in steps of 0.025-0.1.
* Phase is the challenge's regime criterion; on stiff/soft samples the twin's mean force
  says the tip is net-attractive on many phase-repulsive pixels (section 2).
* AC160: three conditions per algorithm (plus one in blind2); A_c there is 155-320 nm and
  forces are 100 nN-2.4 µN. B's starting ladder (scaled 1/√k) wastes lines there.
* B2's fix was made after seeing val and blind; its only blind evidence is blind2.

## 10. Files

* `afmac/c2x/`: `features.py`, `drive.py`, `algo_b.py`, `algo_c.py`, `gp.py`, `guard.py`,
  `runner.py`, `surrogate.py` (toy, tests only), `__main__.py` (CLI);
* `scripts/c2x_offline.py`, `c2x_replay.py`, `c2x_models.py` (saved-data analysis);
  `c2x_benchmark.py` (live, resumable, never overwrites); `c2x_analyze.py`;
  `make_c2x_notebook.py` → `notebooks/C2_stable_repulsive_lowest_force.ipynb`;
* `results/c2x/<set>/*.json` (every run, every line), `results/c2x/summary.md|csv`,
  `results/c2x/offline/`, `results/c2x/logs/`;
* A's original runs: `results/bench/c0*_c2.json` (unchanged).
