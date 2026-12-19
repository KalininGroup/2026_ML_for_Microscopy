# DriftTwin: when a straight AFM image misses the target

Microscopy Hackathon 2026, Challenge 2.10 "When Heat Bends the Image" (Denis Alikin, University of Aveiro).
Team: **Drift Auditors**. Code: [github.com/Alif1831/DriftTwin](https://github.com/Alif1831/DriftTwin). Video: [Google Drive](https://drive.google.com/drive/folders/1VrMJbEB7dGf_w9U_eJo5UhBBqGk0RhRD?usp=sharing).

A heated AFM can produce a straight-looking image of the wrong place. DriftTwin is a virtual heated AFM, causal drift predictors
(a physical 7-state thermal twin and heater-history regressions), a **measured reference-strip registration with a learned
"is this strip safe to lock on?" guard**, and a test bench that asks the question an operator actually has: **will the next raster
measure the same feature, undistorted, at the temperature I intended, and how many position references does that cost?**

**Quick start**
```
pip install -r requirements.txt             # requirements-lock.txt has the exact versions used for outputs/
python -m pytest -q tests                   # 19 tests (one needs Node.js for the browser twin), ~1 min
python -m drifttwin.pipeline --quick        # 3 instruments, writes to outputs_quick/ (never overwrites outputs/)
python -m drifttwin.pipeline                # full study: 12 instruments x 6 programmes, ~25 min on 4 cores
python -m drifttwin.figures                 # all figures from outputs/
python -m drifttwin.real_textures <folder>  # optional: strip test on the unDrift frames (download them yourself, see below)
```
Open `web/index.html` in any browser for the interactive twin (one self-contained file, no server, no Python).
`notebooks/01_drift_twin.ipynb` walks through the minimum demonstration step by step. To use the fitted models without re-running:
`from drifttwin.models import load_calibration; cal = load_calibration("outputs/fitted_models.json", instrument=-1)`.

## The answer in six lines

All drift numbers are simulated: 12 virtual instruments (nominal + 11 perturbed), each calibrated on programme A only, tested on the
pre-declared held-out programmes B-E (48 runs, 1,656 frames of 256 s). One pixel = 5000/256 = 19.53 nm. B-E were fixed before
testing and never used for fitting, but two external reviews of earlier results informed later method changes, so this is not a blind
final benchmark.

1. **Straight is not on target.** With heater-history correction every frame stays straight (shape < 1 px in 1,656/1,656), but
   without position references after calibration only **62%** of frames keep every line within one pixel of the intended site.
   One reference every 4th frame gives **96%**, every frame **99%**. (Fig. 9)
2. **A real reference costs 8 s and must be chosen.** Re-scanning 8 lines of the template and registering them (sub-pixel SSD,
   ±3 px search) keeps **99.3%** of frames on target (1,597/1,608; median registration error 0.32 nm). A randomly placed strip keeps
   82%, the weakest strip **8%**: with the weakest strip, **57% of all frames** (923/1,608) followed an accepted registration and were
   still off target. A uniqueness screen with a threshold set on simulated calibration run A (threshold 7.05) gives random placement
   **99.4%** with the released seeds; how much screening adds depends on the draw (see Fig. 11 notes). (Fig. 11)
3. **Noise-weighting the heater-history updates matters when references are noisy.** The fitted heater-history regression plus a
   scalar Kalman filter on its residual per lateral axis (random-walk rate per axis fitted on A), instead of a full reset at each
   reference. With 10 nm references it keeps **97%** of frames on target vs 79% (reset) and 73% (twin); lower RMS than reset in 47/48
   runs and than the twin in 46/48. With 3 nm references it ties the reset (same on-target count, 4.6 vs 5.0 nm median RMS, CI of the
   paired difference includes 0), and for whole-frame plans made in advance the reset is better (9.6 vs 9.9 nm XY, 21 vs 42 nm Z), so
   there is no universal best predictor. Line-by-line Z: **2.4 nm** vs 4.9 nm (twin), 8.9 nm (height channel), using recent
   height-channel residuals (simulated as true Z plus 5 nm noise).
4. **Our physical twin is not the best predictor, and its hidden temperatures can be badly wrong.** Its sample-temperature state has a
   median RMSE of 3.3 K (worst 20.9 K) on held-out runs, no better than reading the heater (3.3 K). A heater-history map calibrated
   with an **additional** temporary sample thermometer read at the 204 calibration times of run A gets **0.15 K** (worst 0.20 K); it
   needs that instrument-specific calibration trace and cannot come from the four ordinary channels. (Fig. 12)
5. **Do not trust a thermistor plateau.** "Start when the holder sensor is flat" fires in 92/96 holds, ~10 min after the setpoint;
   39/92 of those first frames are distorted by more than a pixel and 86/92 move more than a pixel from where they started.
6. **Real AFM frames give no accepted strips.** On 7 published unDrift frame pairs (six calcite in water, one CaF2 in ultrahigh
   vacuum; Dickbreder et al. 2023) a post-match uniqueness diagnostic accepts 0/161 strips, and the strips disagree by 13-26 px. Known
   shifts are recovered in 644/644 cases within one frame but only 456/644 between frames. This is negative evidence: it cannot
   establish safe operation on hardware. (Fig. 13)

**Measurement budget assumed.** In Figs. 3, 9 and 10, references are the true displacement plus Gaussian noise (3 or 10 nm per lateral
axis, 1 nm Z) with re-scan time not charged; Fig. 11 replaces them with measured strips (8 lines, 8 s, about 3% of a 256 s frame).
Calibration uses one 109-min run A with a reference every 32 s (204 references). The virtual instrument under-predicts a published
heating experiment (0.54 um vs about 2 um in 40 s; see Grounding), so drift numbers describe this simulated instrument family, not a
real microscope.

![reference frequency](figures/fig9_reference_frequency.png)

**Fig. 9** Frames on target (every line within one pixel of the intended site; pre-declared set, 1,656 frames, line updates). Left:
references with 3 nm noise; right: 10 nm. Counts are frames, so longer programmes weigh more; they are not the probability that a new
instrument is safe.

![target vs shape](figures/fig10_target_vs_shape.png)

**Fig. 10** Nominal instrument, programme B, heater-history correction. Without references after calibration, 23/23 frames are
straight but only 3/23 on target; with one reference per frame, 23/23 on target.

## Measured reference strips: which lines to re-scan, and when to refuse

![strips](figures/fig11_reference_strips.png)

**Fig. 11** Left: the calibration template (5 um, pillar grating with a terrace and scattered particles) and three 8-line strips.
Right: frames on target with each policy (pre-declared set, heater-history predictor, one strip re-scan per frame unless stated) and
frames that were off target although the previous registration was accepted.

At the end of each frame the scanner re-scans 8 lines of the area imaged during calibration (8 s). The strip is registered to the
calibration image by row-centred sum-of-squared differences on a half-pixel grid within ±3 px, refined with a parabola; a minimum on
the edge of the search is rejected. The measured offset becomes the reference for the predictor. Three checks decide whether a strip is
usable, all from the template alone:

- **Precision**: the Cramér-Rao bound for shift estimation (Robinson & Milanfar 2004) must be below 3 nm. Every strip passed this,
  including the weakest, so precision alone cannot reject a strip.
- **Uniqueness**: how much worse the template matches itself 2-6 px away, in units of the noise SSD. The threshold (7.05) comes from
  30 counterfactual re-scans of the nominal run-A trajectory (24 visits each), labelled with the **simulator's true displacement**: it
  is the smallest margin above which every trial strip had a 95th-percentile registration error of 3 nm or less (12 of the 30 strips
  are above it; `outputs/strip_guard.json`, where `accepted` is the fraction of visits whose match was accepted). So the guard uses
  simulation truth from A, none from B-G, and the true position never enters the live update. It is a simulated calibration, not a
  hardware one.
- **Capture range vs repeat spacing**: the live matcher searches ±3 px (±58.6 nm per axis) and rejects a minimum on the edge, so a
  drift step larger than that between references cannot be captured. The ~1 um repeat spacing of the grating is a separate, diagnostic
  number: on the particle-free grating a 1,000 nm shift registers as 0.02 nm (the next repeat), a 500 nm shift is rejected, a 10 nm
  shift is recovered as 9.98 nm. The predictor leaves 15-60 nm between references, inside the capture range.

Strips are chosen by the smallest eigenvalue of the structure tensor (texture in both X and Y; Shi & Tomasi 1994), then checked.

"Verified" means only that the **previous** registration was accepted (an interior minimum that passed the checks); it is a
computational event, not a calibrated confidence or an independent site confirmation.

| Policy (pre-declared set) | On target | Off target after an accepted update | Median / p95 registration error |
|---|---|---|---|
| No reference after calibration | 1,028/1,656 (62%) | 0 | |
| Selected strip, every frame | 1,597/1,608 (99.3%) | 11 | 0.32 / 1.0 nm |
| Selected strip, every 4th frame | 1,604/1,656 (96.9%) | 44 | 0.41 / 0.79 nm |
| Random strip, no guard | 1,326/1,608 (82%) | 215 | 0.73 / 155 nm |
| Weakest strip, no guard | 126/1,608 (8%) | 923 | 52 / 124 nm |
| Random strip + guard (resample until it passes) | 1,599/1,608 (99.4%) | 9 | 0.58 / 2.6 nm |

With measured strips the on-target rate matches the 3 nm simulated references. On every instrument the guarded random policy found a
usable strip. Two cautions from the final external audit: (1) the random and guarded policies drew different first candidates, and two
instruments contribute 254 of the 282 unguarded misses; when both start from the same candidate the gain from screening ranged from 18
to 272 frames, so screening protects against occasional disastrous choices rather than giving a fixed improvement; (2) 1,599 vs 1,597
frames for guarded random vs selected is not a ranking. The audit also re-scored every acquired pixel (not just line midpoints): the
selected strip every frame keeps 1,593/1,608 within one pixel, but only 906/1,608 within 5 nm. One pixel is an operating threshold for
this image scale, not atomic-resolution precision. Every 4th frame costs 396 visits instead of 1,608; whether it is worth it depends on
the tolerance and time budget (all-pixel score: 1,582 vs 1,593 frames).

## Real AFM frames (unDrift data)

The unDrift supplementary data (Dickbreder et al. 2023, Beilstein J. Nanotechnol., files S2, S4, S5) contain consecutive
atomic-resolution frames: six calcite-water pairs (512 px over 15 nm) and one CaF2(111) pair in ultrahigh vacuum (500 px over 7 nm). We
test what the strip method does on real texture: band-pass each frame (Gaussian 1.5 px minus 25 px, which keeps the lattice and removes
line noise), take 23 8-line strips per frame, register each against the next frame within ±32 px, and impose known shifts (uniform
±1.5 px per axis, four per strip) as controls. This real-data check is not the same calibration as the simulated guard: here the noise
floor is the best cross-frame mismatch and only the margin is used, so reusing the number 7.05 does not transfer the simulated
calibration.

| unDrift pair | Pixel | Strips passing the guard | Strips agreeing on one drift (within 1 px of the median) | Known shift recovered: same frame / next frame | Median uniqueness margin (guard needs 7.05) |
|---|---|---|---|---|---|
| S2 calcite (Fig. 2) | 0.029 nm | 0/23 | 0/23 | 92/92 / 69/92 | 0.36 |
| S4 calcite (Fig. 4e,f) | 0.029 nm | 0/23 | 0/23 | 92/92 / 43/92 | 0.38 |
| S4 calcite (Fig. 4j,k) | 0.029 nm | 0/23 | 0/23 | 92/92 / 65/92 | 0.13 |
| S4 CaF2 (Fig. 4a,b) | 0.014 nm | 0/23 | 0/23 | 92/92 / 43/92 | 0.16 |
| S5 calcite 0916 | 0.029 nm | 0/23 | 0/23 | 92/92 / 75/92 | 0.37 |
| S5 calcite 1110 | 0.029 nm | 0/23 | 0/23 | 92/92 / 81/92 | 0.53 |
| S5 calcite 1310 | 0.029 nm | 0/23 | 0/23 | 92/92 / 80/92 | 0.36 |
| **All** | | **0/161** | **0/161** | **644/644 / 456/644** | 0.32 |

![real lattice](figures/fig13_real_lattice_strip.png)

**Fig. 13** unDrift S2 calcite, frame 1 band-passed, one strip, and its mismatch map against frame 2: a periodic set of near-equal
minima and no unique match.

**What this shows.** Within one frame (unchanged content, starting near the right shift) a known shift is recovered within 1 px in
**644/644** cases. Across frames an extra imposed shift is recovered in only **456/644** (71%), and that tests an increment around an
estimated match: the true native displacement is unknown. The 23 strips of a pair disagree by 13-26 px (standard deviation of the x
estimates); within-frame distortion can contribute to that. The frame-to-frame mismatch is as large as the template's self-mismatch a
few pixels away (median margin 0.32), and this exploratory post-match diagnostic **accepts 0/161 strips** (the audit found the same with
two alternative noise proxies). With zero coverage, the error of accepted real matches is undefined: these data show that our strips
found no confident match on these pairs, not that every rejected strip was unusable, nor that 8-line strips fail in general at atomic
resolution. These data also lack synchronized thermal input and independently known tip position, so they test registration only.

The data are not redistributed here. `drifttwin/real_textures.py` lists the 14 files with their SHA-256 prefixes; download S2, S4 and S5
from the article's supporting information and run `python -m drifttwin.real_textures <folder>`.
## Three meanings of a good scan

| Question | Quantity (e_i = lateral error of line i) | Name in the code |
|---|---|---|
| Did the shape deform? | max_i \|e_i - mean(e)\| < 1 px | `shape_ok` |
| Is the frame centred on the intended site? | \|mean(e)\| | `offset_nm` |
| Did every line stay on target? | max_i \|e_i\| < 1 px | `on_target_ok` |
| How far did the tip move since the frame started? | max_i \|e_i - e_0\| < 1 px | `travel_fail` (readiness only) |

A rigid 100 nm translation has perfect shape and misses the site by five pixels. In v1 we reported shape for correction and
start-referenced travel for readiness under one name; v2 reports each by name (`outputs/frame_quality.csv`, `outputs/readiness.csv`).

## What the challenge asked, and where it is

| Asked for | Where |
|---|---|
| Runnable twin: programme -> relative tip-sample displacement in X, Y, Z | `drifttwin/twin.py` (twin), `drifttwin/instrument.py` (virtual AFM), `web/index.html` |
| Up to four temperature sensors on the holder, with noise | `observe.py`: heater controller (0.1 C resolution) + 3 thermistors (4 s lag, 0.01 K noise and resolution) |
| A defined cantilever observable | free-resonance shift, -5.2 Hz/K, PLL noise 0.3 Hz every 10 s |
| Plots of thermal response, sensor readings, X/Y/Z drift over heat / hold / cool | Fig. 1 |
| Reference vs distorted height maps; lateral shift and apparent height change | Fig. 2, `outputs/morphology.csv` |
| A second run with a programme kept separate from model setup; heating rate and hold | `programmes/*.json`, Figs. 5-6, `outputs/rate_hold_sweep.csv` |
| One programme not used to select model parameters | B-E (pre-declared) and F-G (added later): never read during calibration (enforced by a test) |
| Repeat a heating-cooling cycle; does the twin reproduce direction and time course | programme D, Fig. 8, `outputs/repeat_cycles.csv` |
| State components, mechanical effects, assumed vs calibrated parameters, sensor noise | "Model and assumptions" |
| Optional: sensor placement | Fig. 7, `outputs/sensor_placement.csv` |
| Optional: hidden drift from limited observations | Kalman filter (`correct.kalman`), Fig. 1, Fig. 4 |
| Optional: scan correction in simulation | Figs. 3, 9, 10; `outputs/correction_results.csv`, `outputs/reference_frequency.csv` |

## Minimum demonstration

![twin network](figures/fig0_twin_network.png)

![thermal response](figures/fig1_thermal_response.png)

**Fig. 1** Held-out programme B (25 -> 80 C at 10 C/min, 20 min hold, passive cooling). Top: the virtual instrument's true
temperatures; the head and cantilever are hidden from the holder sensors, and the sample lags the heater by 10 K at hold onset
(69.9 vs 79.9 C; 72.1 C by the end of the hold). Middle: the four virtual sensors and two hidden states the twin infers. Bottom: true
X/Y/Z drift, the twin's open-loop prediction from the heater reading alone, and the one-per-frame references. Lateral drift keeps
growing for 20 min after the heater plateaus; Z overshoots and relaxes as the frame warms.

![images](figures/fig2_images.png)

**Fig. 2** One 5 um, 256-line frame started the moment the setpoint (60 C) is reached, at two heating rates. Frames are re-centred on
their first line (shape view). Lateral drift shears and bends the pillar grid (cyan crosses: true centres); the twin-corrected frame
sits on them. Height fidelity, measured on the nominal pixel grid so that a misplaced image fails (`outputs/morphology.csv`):

| 60 C frame | Pillar vs substrate on the same row (true 20 nm) | Terrace (true 1.5 nm; 0.97 nm for the plane-levelled reference) |
|---|---|---|
| 10 C/min uncorrected, plane levelled | -16.3 nm (pillars are not where they should be) | 198 nm |
| 10 C/min twin, plane levelled | 19.9 nm | 1.1 nm |
| 2 C/min uncorrected, plane levelled | 19.7 nm | 49 nm |
| 2 C/min twin, plane levelled | 19.9 nm | 1.8 nm |
| any of the above, row flattened | 19.9-20.0 nm (uncorrected 10 C/min: -16.7 nm) | 0.05-0.08 nm (erased) |

The v1 claim "pillar height 66-242 nm uncorrected vs 23 nm twin" used a global contrast statistic that row flattening alone recovers
(20.0 nm), so we no longer use it as evidence. Uncorrected images are referenced to their first line; twin images give the same
numbers re-centred and in absolute position (within 0.05 nm).

## Second run: heating rate and hold duration

![rate hold](figures/fig5_rate_hold.png)
![rate traces](figures/fig6_rate_traces.png)

**Figs. 5-6** 25 -> 60 C on the nominal instrument, no correction; a frame must fit entirely inside the hold, otherwise "no qualifying
frame". A frame started at the setpoint distorts by 41 nm at 1 C/min and 351 nm at 20 C/min. The first straight frame starts
3-4 min into the hold at 1 C/min and 10-13 min at 5-20 C/min; with a 10 min hold there is no qualifying frame at 2-20 C/min.
Counted from the start of heating, 20 C/min reaches the first straight frame at about 14.75 min (1.75 + 13) and 1 C/min at about 38 min
(35 + 3); add 4.3 min to finish the frame. The sample reaches only 55 C at a 60 C heater setpoint, so a user studying a transition needs
the sample temperature, not the heater reading, and "ramp fast, then wait" is a recipe for this virtual instrument, not for a sample that
must equilibrate. Hold duration sets how far the frame warms, so after a full cycle the stage does not return: at 20 C/min, 74 nm lateral
after a 10 min hold, 212 nm after 80 min.

## Repeat cycles

![repeat](figures/fig8_repeat_cycles.png)

**Fig. 8** Three identical cycles (programme D, 10 C/min to 60 C, 25 min hold). Direction and time course repeat (correlation between
cycles 2 and 3 >= 0.997 on every axis), but cycle 1 differs by 47-54 nm RMS in x (18-30 nm between cycles 2 and 3) because the
frame starts colder. The open-loop twin (heater reading only) follows x and y to 29-36 nm and 3-6 nm RMS, but drifts by about 200 nm
in z late in each cycle: the slow frame mode is the least identifiable part.

## Correction methods and protocol

![correction](figures/fig3_correction.png)

**Fig. 3** Lateral drift left on the 48 pre-declared held-out runs. Left: each line's correction is computed at the start of that line
from data up to then. Right: the whole frame is planned at its start (programmed heater setpoint and a passive-cooling law fitted on A).

**Calibration (truth-free).** Each instrument runs programme A once, with a reference every 32 s. The twin, the regressions and the
heater-history map are fitted to those references. Kalman-filter settings and the forecast-uncertainty scale are chosen by giving the
filter only every 8th reference (one per frame, as at test time) and scoring it on the 7 withheld references in between; no simulated
truth is used. Test programmes are never read during calibration (`test_calibration_only_reads_programme_A`). Corrections are causal
(`test_kalman_is_causal`). Every method sees the same test-time data: heater + 3 holder sensors, cantilever resonance, the height channel
(line means; topography acts as 5 nm noise) and one reference at the end of each 256 s frame. Baselines take Z from the height channel.

| Method | Idea | Line-by-line, median lateral RMS | Frame-ahead |
|---|---|---|---|
| No correction | | 917 nm | |
| Offset tracking | re-centre on the last reference (Checa Nualart et al. 2023) | 141 nm | 141 nm |
| Linear extrapolation | constant velocity from the last two references (unDrift; Mosse et al. 2026) | 113 nm | 113 nm |
| Sensor regression | linear map from sensor rises, re-zeroed at references (Mares et al. 2020) | 17.1 nm | 141 nm |
| Lagged sensor regression | same with 2/10/40 min low-pass copies | 16.4 nm | 141 nm |
| Heater history | heater rise + 9 low-pass copies (5 s to 80 min), ridge 1, reset to each reference | 5.0 nm | 9.6 nm |
| **Heater history, noise-weighted** | same map; residual offset tracked by a scalar random-walk Kalman filter (rate fitted on A) | **4.6 nm** | 9.9 nm |
| **Twin (Kalman filter)** | 7 thermal states + integrated random-walk residual (13 filter states) | 6.0 nm | 10.7 nm |

Twin vs heater history, paired by run (pre-declared B-E): heater history is lower in 46/48 line-by-line and 45/48 frame-ahead runs.
Noise-weighted vs plain heater history with 3 nm references: lower in 29/48 runs, paired 0.27 nm (95% CI -0.03 to 0.48): a tie at clean
references, no gain frame-ahead (9.9 vs 9.6 nm). Noise-weighted vs twin: lower in 42/48 (paired 1.2 nm, CI 1.0-2.2). The weighting was
added after the second external audit; its random-walk rate comes from run A and its measurement noise is the stated reference noise.
Extra programmes F (70 C at 15 C/min, 35 min hold, 2 C/min cooling) and G (65 C, partial cool to 45 C, reheat to 75 C), added after
the audit: 5.4 vs 6.8 nm line-by-line (heater history lower in 23/24), 7.4 vs 10.8 nm frame-ahead (21/24). Against the v1 baselines
the twin's paired ratio is 2.1x line-by-line (CI 1.7-2.7, better in 47/48; median of per-run ratios to the best of the four v1
baselines in that run) and 7.6x frame-ahead (48/48). We keep these only with that definition; the absolute errors are the claim.

**Reference frequency** (`outputs/reference_frequency_summary.csv`, pre-declared set, 1,656 frames):

| References during the test run | Heater history: RMS / on target | Noise-weighted: RMS / on target | Twin: RMS / on target |
|---|---|---|---|
| none (calibration only) | 15.2 nm / 62.1% | 15.2 nm / 62.1% | 15.6 nm / 60.7% |
| every 8th frame, 3 nm | 10.5 nm / 90.3% | 9.8 nm / 91.7% | 14.7 nm / 64.7% |
| every 4th frame, 3 nm | 7.5 nm / 96.1% | 7.7 nm / 96.4% | 11.4 nm / 76.4% |
| every 2nd frame, 3 nm | 5.7 nm / 97.9% | 6.1 nm / 98.4% | 8.3 nm / 86.8% |
| every frame, 3 nm | 5.0 nm / 99.1% | 4.6 nm / 99.1% | 6.0 nm / 92.3% |
| every frame, 10 nm | 14.0 nm / 78.5% | **8.1 nm / 96.7%** | 12.5 nm / 73.3% |
| every 4th frame, 10 nm | 14.5 nm / 74.8% | 10.9 nm / 87.7% | 17.9 nm / 53.9% |

With 10 nm references every frame, the noise-weighted predictor has lower RMS than the twin in 46/48 runs and than plain heater history in
47/48 (extra programmes F-G: 23/24 and 23/24). In v2 the twin won this condition (41/48 vs plain heater history); that advantage came
from the filter's noise model, not the physics, and a one-state filter on the heater-history residual captures it. All methods now use
one common reference noise stream per run, sub-sampled for sparser schedules.

One pixel is a choice: at 10 nm tolerance, every-frame 3 nm references keep 89% (heater history), 88% (noise-weighted) and 67% (twin) of frames on target.
Shape passes stay at 100% (heater history) and 97% (twin) whatever the schedule.

![forecast](figures/fig4_forecast_band.png)

**Fig. 4** Frame-ahead planning on programme B. The twin's 95% band, scaled on withheld calibration references, covers a median 85% (x),
89% (y), 83% (z) of test points (range 38-100%): too narrow. Marginal bands cannot certify a whole trajectory.

## When to start imaging (readiness)

96 holds (B-E x 12 instruments); each rule is checked once a minute while a whole frame still fits in the hold
(`outputs/readiness.csv`). "Shape fail" = first frame distorted by > 1 px; "travel fail" = tip moved > 1 px from its starting position.

| Rule | Fired | Shape fail | Travel fail | Median start after setpoint |
|---|---|---|---|---|
| Holder thermistor flat (< 0.05 K per minute) | 92/96 | 39/92 | 86/92 | 10 min |
| Fixed wait 10 min | 96/96 | 51/96 | 87/96 | 10 min |
| Fixed wait 30 min | 12/96 (holds long enough) | 0/12 | 1/12 | 30 min |
| Twin forecast < 1 px | 7/96 | 0/7 | 0/7 | 55 min |

The twin's forecast rule had zero observed failures in the 7 holds where it fired, all on programme C (slow, long holds); with 7 trials
the one-sided 95% upper bound on its failure rate is 35%, so we do not call it safe. It almost never fires; the plateau rule fires early
and is often wrong. Readiness stays experimental;
the correction results above are the usable part. The 39/92 is not a before/after comparison with the correction frame counts.

## Sensor placement

![placement](figures/fig7_placement.png)

**Fig. 7** All 42 sets of zero to three extra thermistors from six candidate positions (heater sensor always present), on four
instruments and programmes B and E, with references and the height channel live. The twin stays at 5-10 nm (heater only 5.6 nm, best set
5.3 nm); a sensor regression needs the sensors (83 nm heater only, 17 nm with B2+B3+G2). A descriptive result for this design, not a
placement rule for a new microscope.

## Hidden temperatures: what the twin can and cannot tell you

![sample temperature](figures/fig12_sample_temperature.png)

**Fig. 12** The held-out run where the twin's sample-temperature state is worst (perturbed instrument 5, programme F).

`outputs/hidden_temperature.csv` compares the twin's hidden states with the virtual instrument's true temperatures on every held-out run
(pre-declared set, median / worst RMSE): sample 3.3 / 20.5 K, head 0.9 / 1.6 K, cantilever 3.6 / 7.1 K. Simply reading the heater as the
sample temperature gives 3.3 / 6.8 K. The twin's lever-arm fit does not need correct temperatures to predict drift, so its states drift
toward whatever explains displacement. If you need the sample temperature, measure it once: a heater-history map (same features as the
drift predictor) fitted to a temporary sample thermometer read at the 204 calibration reference times gives 0.15 / 0.20 K
(`correct.SampleTemperature`). We therefore no longer present the twin's hidden temperatures as a result; the 55 C at a 60 C setpoint
quoted below is the virtual instrument's true value.

## Model and assumptions

**Virtual instrument (truth, `configs/instrument_nominal.json`).** Tip-scanning AFM with a resistive sample heater (PI controller, 15 W,
heating only, so cooling is passive) on a steel holder, aluminium XY stage, aluminium frame columns on the near and far side, AFM head with
flexure scanner, cantilever, and the enclosure air: **16 nodes including air**. Heat capacities from part masses and handbook specific
heats; conductances give holder, stage and frame time constants of about 2, 15 and 60+ min. Convection h ~ dT^0.25; sample-cantilever gap
coupling grows with T^3. Mechanics: lateral = thermal expansion of each part times the offset of the imaged spot from its thermal centre,
plus frame bending from a near-far gradient (alpha L^2 / 2w); Z = stack heights (sample, heater, holder, stage up; frame lifts the head;
head hangs down) and cantilever bimorph. Also stick-slip of the magnetic sample disc (threshold 10 +- 3 nm), scanner gain +4e-4 /K,
random-walk creep 0.05 nm/sqrt(s), room temperature +-0.15 K per hour. CTEs: steel 17.3, Al 23.6, alumina 7.0, Si 2.6 ppm/K.
Perturbed instruments vary capacities, links, lever arms, lengths, directions and gap conductance (log-normal, sd 25%); topology, several
material properties and controller settings are shared.

**Twin.** Assumed: 7-node topology (sample, holder, stage, two frame sides, head, cantilever), heat capacities from geometry, prior
conductances, linear lever arms. Calibrated on run A: 16 conductance multipliers (regularised toward the prior), 21 lever arms (Gaussian
prior 300 nm/K lateral, 1500 nm/K vertical), per-sensor gains (the cantilever resonance is used here, during identification), the
passive-cooling law, filter noise levels and the forecast-uncertainty scale. As a Kalman filter it has 13 states: 7 thermal plus an
integrated random walk (offset and velocity) per lateral axis and a random walk in Z. Lever arms are **effective coefficients**: large
cancelling Z gains (thousands of nm/K for frame and head) can reproduce the output without identifying the parts, so we do not claim to
recover physical states beyond the temperatures. `outputs/fitted_models.json` stores every fitted twin and heater-history map.

**Heater history.** Features: heater rise above its start and nine first-order low-pass copies (time constants 5, 20, 60, 120, 300,
600, 1200, 2400, 4800 s) plus an intercept; unscaled ridge regression (penalty 1) on the 204 calibration references; re-anchored to the
latest reference. The frame plan advances the filters with the programmed heater. It is a thermal-error-compensation model in the
machine-tool tradition (Mares et al. 2020), proposed as a comparator by an external audit.

**Sensors.** H = heater controller; B1, B3 = thermistors on the holder; G2 = thermistor on the stage rim (a proxy for the stage;
the virtual stage has no sensor on its body). **Sensor noise.** Thermistors: first-order lag 4 s, white noise 0.01 K, resolution 0.01 K. Heater controller: lag 2 s, resolution 0.1 C.
Cantilever: -5.2 Hz/K, 0.3 Hz. Height channel: 5 nm per line mean (the grating's row means are strongly correlated between rows, which the
filter treats as independent). References: 3 nm lateral, 1 nm Z, generated from the true displacement.

### Grounding: model values next to published anchors (`outputs/anchors.csv`)

| Anchor | Literature | Model (nominal), same clock |
|---|---|---|
| Lateral motion during a 30 -> 70 C ramp in 40 s | ~2 um over 40 s (Checa Nualart et al. 2023, Fig. 2a, untracked) | **0.54 um at 40 s** (0.07 / 0.21 / 0.36 um at 10 / 20 / 30 s); 1.26 um at 340 s |
| Z motion during the same ramp | no Z trace published (6 um is the Z travel range) | 1.20 um at 40 s |
| Drift speed late in a hold | context only: 7 nm/min after stabilisation at 750 C (Broekmaat et al. 2008) | 2.9 nm/min after 45 min at 60 C |
| Settling | context only: steep drop over ~800 s, stable near ~8000 s (unDrift, liquid cell) | speed falls 10x in 7 min |
| Heater power for 10 C/min to 80 C | feasibility only: HT heater rated > 10 C/min (Bruker) | 5.8 W peak (limit 15 W) |

Under the same nominal temperature command our virtual instrument moves about 4x less than the published experiment in the first 40 s.
We did not tune a lever arm to force agreement; different instruments, sample stacks and actual temperatures limit the comparison.

## Honest negatives and limits

- **No accepted strips on real AFM data.** See "Real AFM frames". The most valuable next experiment would record synchronized heater
  and holder data with independently tracked, non-periodic fiducials on a heated specimen: calibrate on one ramp, freeze the model,
  and count accepted matches, missed sites, rejected frames and elapsed time on an unseen ramp.

- **Drift itself is simulated.** The unDrift frames test registration, not our thermal model: they have no synchronized thermal
  input or independently known tip position.
- **The physical twin is not the most accurate predictor here**, laterally, in Z, or with noisy references; its hidden temperatures can be
  wrong by up to 20 K. It remains the interpretable model of the instrument (which parts, which time constants) and drives the browser
  demo, but the recommended predictor is the noise-weighted heater history.
- **Strip registration is tested on a simulated template.** The virtual re-scan includes drift within the strip, scanner gain, noise and
  particles but not tip changes or feedback artefacts. The guard threshold is learned on one sample.
- **The cantilever thermometer did not help** live: the filter's calibration chose it in 1 of 12 instruments. It is still used during
  identification, so this is not an end-to-end test without it.
- **Forecast bands are too narrow** (83-89% median coverage for 95% bands).
- **The slow frame mode is weakly identified** from a 109-min calibration run (Z open-loop error ~200 nm late in repeat cycles).
- **One design family.** Perturbed instruments vary parameters, not topology. A sample-scanning AFM would need a different network.
- **Calibration provenance.** Run A is used both to fit the models and to choose filter settings and the guard threshold (on withheld
  references), so A is not a test of anything.
- **Reproducibility.** Refitting changes the twin slightly (v1 5.9 nm vs v2 6.0 nm median). `outputs/` were produced with the versions in
  `requirements-lock.txt` (also in `outputs/summary.json`, key `environment`), and the fitted models are saved.

## What changed after the second external audit (v3)

Added: measured reference strips (`strips.py`) with precision, uniqueness and lock-range checks and a guard learned on A; the real-data
strip test on unDrift frames (`real_textures.py`); noise-weighted re-anchoring and its Z model; the sample-temperature map and the
hidden-temperature check; a model loader (`models.py`); causal image rendering (the correction is applied with the information available
when each line was scanned); one common reference noise stream across schedules; the one-sided bound on readiness; sensor labels.
Withdrawn: "the twin wins with noisy references" and the twin's hidden temperatures as a result.

After the final audit: corrected the guard's acceptance counter (rows 57, 129, 137 now 17/24, 23/24, 23/24; threshold unchanged) and
added a test; `strip_passes_guard` now also requires the precision check (no decision changes); CaF2 described as UHV; capture range
separated from repeat spacing; "verified" defined; claims about screening, the real data and the best predictor narrowed.

## What changed after the first external audit (v2)

Added the heater-history comparator (Python and browser), the reference-frequency study, shape / offset / on-target metrics, extra
programmes F-G, truth-free calibration on withheld references, the time-matched Checa comparison, hold-window enforcement in the rate
sweep, both readiness definitions, terrace and same-row pillar metrics, preset/label fixes, an absolute-position view and sample
temperature in the browser, and `outputs_quick/` for quick mode. Corrected: 16 nodes (not 15), PI (not PID).

## Repository

```
drifttwin/        programme.py instrument.py observe.py twin.py correct.py scan.py strips.py real_textures.py models.py
                  evaluate.py studies.py figures.py pipeline.py export_web.py
configs/          instrument_nominal.json  (virtual instrument; the twin never reads it)
programmes/       A_calibration (the only one used for fitting); B-E pre-declared tests; F_fast_slowcool, G_partial_reheat (extra)
outputs/          summary.json fitted_models.json correction_results.csv frame_quality.csv reference_frequency(.csv,_summary.csv)
                  forecast_coverage.csv readiness.csv sensor_placement.csv rate_hold_sweep.csv repeat_cycles.csv anchors.csv morphology.csv
                  strip_guard.json strip_frames.csv strip_visits.csv hidden_temperature.csv real_textures.json
figures/          fig0-fig13
web/              index.html (built), template.html, engine.js, twin_data.json, golden.json
notebooks/        01_drift_twin.ipynb
tests/            test_drifttwin.py (18), test_web_engine.py (JS engine vs Python, noiseless run, incl. heater history)
```
Write your own programme as a JSON file in `programmes/` and run it with
`python -c "from drifttwin.programme import Programme; from drifttwin.instrument import simulate; r = simulate(Programme.load('my_programme'))"`.

## AI use disclosure

This project was built with substantial help from an AI assistant, Claude (Anthropic), working under the team's direction. The assistant
wrote most of the code, ran the simulations and analyses, made the figures, and drafted this README, the summary PDF, the slides and
the video script. The team chose the challenge, set the goals, supplied the unDrift data files, commissioned three external reviews of
the work, and decided which review findings to adopt; each adopted change was reproduced by re-running the code before release. All
reported numbers come from the code and outputs in this repository and can be regenerated with `python -m drifttwin.pipeline`. The
team is responsible for the submission and its claims.

## References

Challenge brief: KalininGroup/2026_ML_for_Microscopy, 2.10 (ThermalDrift.pdf) and its references.
- Checa Nualart M. et al., *Nanotechnology* (2023), doi:10.1088/1361-6528/acd34d.
- Broekmaat J. et al., *Appl. Phys. Lett.* 92, 043102 (2008).
- Dickbreder T. et al., unDrift, *Beilstein J. Nanotechnol.* 14 (2023), doi:10.3762/bjnano.14.101.
- Bruker heater/cooler specifications (NanoScope help, "HeaterCooler/Specifications").
- Salmons B.S. et al., *Ultramicroscopy* (2010), doi:10.1016/j.ultramic.2010.01.006; Kizu R. et al., *Meas. Sci. Technol.* (2020), doi:10.1088/1361-6501/ab6b50.
- Zhang et al., *J. Microsc.* (2025), doi:10.1111/jmi.13422; Gemici Deveci et al., *J. Microsc.* (2026), doi:10.1111/jmi.70160.
- Mosse et al., *Ultramicroscopy* (2026), doi:10.1016/j.ultramic.2026.114416.
- Mares M. et al., *Precision Engineering* (2020), doi:10.1016/j.precisioneng.2020.06.010.
- Cross E.J. et al., *Data-Centric Engineering* (2024), doi:10.1017/dce.2024.2.
- Robinson D. & Milanfar P., Fundamental performance limits in image registration, *IEEE Trans. Image Process.* 13, 1185 (2004).
- Shi J. & Tomasi C., Good features to track, *CVPR* (1994).
- Kalman R.E., *J. Basic Eng.* 82, 35 (1960).

License: MIT.
