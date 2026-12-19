# Playbook: one metrology pipeline, sixteen specialisations

Evidence tags, used throughout and to be kept in every worker strategy: **[P]** = measured live in the previous attempt's sandbox logs; **[F]** = seen only on the fake instrument; **[G]** = guess, to be checked offline before the scored run.

None of the previous code is assumed to exist. Only the repo contract is kept: align → locate → measure, all access through `Instrument`, the orchestrator is the only caller of `submit`, no `/samples` or `/designer`, no tuning on seeds divisible by 5.

## 1. Economics that drive every decision

- score = 1000·q·exp(−t/500) − 50·alarms. Decay factor: 60 s 0.89, 90 s 0.84, 120 s 0.79, 180 s 0.70, 240 s 0.62, 300 s 0.55, 420 s 0.43, 540 s 0.34. Every 10 s costs 2 % of the score.
- q goes from 1 (exact) to 0.5 (at tolerance); linear in between is [G]. Design target: total error ≤ tolerance/4 (q ≈ 0.88).
- Wrong = 0 = no answer, so **the agent always submits**. Gates decide when to stop refining and which estimate to send, never whether to send.
- Trade rule for an optional step costing Δt seconds: do it only if (relative gain in P(correct)) + (relative gain in q) > Δt/500.
- No LLM call on the critical path: thinking time is wall time. The run is a deterministic state machine. An LLM or vision fallback is allowed only after locate has failed twice.

| Tier | Challenges | Target submit | Soft deadline (stop refining) |
|---|---|---|---|
| A | mems-pitch, asic-pad, lens-diameter, grating-pitch, lens-period | ≤ 90 s | 150 s |
| B | mems-width, mems-gap, grating-duty, asic-m1..m4, pillar-diameter | ≤ 120 s | 200 s |
| C | spiral-pitch, tilt-height, cladding | ≤ 180 s | 270 s |

- Hard deadline for all: 420 s, submit the best available estimate. Absolute deadline: 540 s. One lost request cost 60-120 s in the lessons [P], so the 600 s budget needs this margin.
- Lessons for scale [P]: align + locate 47-98 s; full MEMS pitch run 70-73 s; width/gap 101-118 s; lens period and grating pitch 113-154 s, of which 20 of 37 frames were the second focus.
- Writes: 180 allowed. Plan ≤ 90, stop optional refinement at 130, never go past 175 before submit. Lessons [P]: align 17-24, locate with coarse focus 15-16. Image reads and waits are free.
- Team hedge (COMPETITION.md: best operator per challenge counts, one run per operator, 4 operators): operator 1 runs with the primary conventions and logs the server reply. A second operator runs a failed challenge only after the cause is fixed offline, or with a pre-registered alternative such as the other edge convention. Never feed coordinates or values from a teammate's scored run into the agent; that this is the fair reading of the rules is [G], confirm with the organisers. This hedge never justifies a weaker first run.

## 2. The one algorithm: oriented-profile metrology (OPM)

Every challenge is the same four steps with different parameters.

1. **Orient.** Put the dimension to be measured along image x (the fast scan axis) using `srot`. Tilt is 0 unless the quantity is a height.
2. **Reduce to 1-D.** Average the raw intensity along the feature's invariant direction: de-skewed row average for straight lines, radial profile about a fitted centre for circles, pillars and spiral turns, one profile per principal axis for lattices (plus unit-cell folding).
3. **Estimate.** Run the same two estimators on the profile: a period estimator and a sub-pixel edge estimator (section 7).
4. **Convert and gate.** px → m with the readout `pixel`, cosine corrections, median/MAD over features, gates (section 9).

Each answer is a fixed formula on (period, edge positions):
- pitch = period
- width = E_right − E_left
- gap = E_left(next) − E_right
- duty = width / period
- side or diameter = distance between opposite edges (or 2·radial edge)
- height = projected edge separation / sin(tilt)
- ratio = h1 / h2

## 3. Stage 0: normalise (target 5 s, 1-3 writes)

1. GET the schema: control names, ranges, enum values for `res` and `detector`, minimum mag. Read `vacuum` and `beam`; pump or switch the beam on if needed. Read `stage.wd`, `wdMin`, `touchAlarm`, `frameTime`.
2. One set: `tilt=0, rot=0, srot=0, bsX=0, bsY=0`, hv and detector from section 10, `res=512x384`, `dwell=6e-7`, `mag=100`.
   - Frame time ≈ pixels × dwell ≈ 0.12 s is [G]; read `frameTime`.
   - Whether a multi-control set is one write is [G]; the lessons count the beam settings as one extra write. Check the ledger in the sandbox.
   - `fastMove` on if the schema shows it is a boolean [G].
3. Why zero everything first:
   - The measured view rule is image = R(srot)·squash_y(cos tilt)·R(rot)·(world + stage) + slide [P, seed 6, to 0.002-0.006].
   - Start tilt 0.39-0.59 rad shrinks one axis by 8-17 % and slides the view by 84.5 µm·sin(tilt) [P].
   - The stage formula ΔstageX = −(u−512)·pixel holds only at srot = 0 and tilt = 0; that it also needs rot = 0 follows from the view rule.
   - Start beam shift is about 10 µm per axis and offsets every position [P].
   - The ASIC band order is defined at zero stage and scan rotation.
   - The lessons do not say whether rotation and tilt were zeroed before mapping. We do it.
4. Safety: never change `wd`; never raise tilt above its start value (that this is safe is [G]); read `touchAlarm` after every stage or tilt change.
5. Freshness:
   - After any change wait `frameTime + 0.05`, then take a full fresh scan; top rows of the first frame can be stale [P].
   - Readouts and panel texts are stale until the clock moves: wait one frame before reading [P].
   - Set the HTTP timeout to about 10 s [G] and retry reads and idempotent sets up to 3 times, including read timeouts, which the old client did not retry [P]. Honour `Retry-After`.
   - Never auto-retry `submit`: on a timeout, read the run status first.

## 4. Stage 1: column alignment (target 20 s, ≤ 25 writes)

Order: gun → aperture → stigmator centre. No focusing here: the start field is empty noise and streaks, and focusing on it wasted 94 s [P].

- **Gun** (`gtX, gtY, gsX, gsY`). The `gunTransmission` readout updates at once [P].
  - Per knob, probe ±δ, fit a parabola to log(transmission), jump to the vertex.
  - One round took 20 % → 100 % and matched `autoSource` to 4 decimals [P]. The scored start is 4 %, so allow a second round.
- **Aperture** (`apX, apY`, meter `apMeta`) and **stigmator centre** (`scX, scY`, meter `scMeta`). The meters give a distance, not a direction.
  - Take 3 non-collinear probes plus the start reading, trilaterate the zero, set, verify. Second round if above 0.5 px.
  - Wait one frame before every panel read: frozen-meter trap [P].
  - Reached 0.1-0.2 px wobble, 0.0 px stig shift, knobs within 0.01-0.02 of the autos [P].
  - Whether `wobble` must be switched on for the meter to be live is not in the lessons [G].
- The correct knob values differ per seed: never hard-code [P].
- hv is set in Stage 0, before the gun. Whether gun alignment survives an hv change is unknown [G]; re-read `gunTransmission` (free) after any later hv change.
- **Gate G1:** transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px. If the gun is below 50 % after two rounds, continue anyway with 4× dwell.

## 5. Stage 2: map and locate (target 15 s, ≤ 8 writes)

- **Map.** Two frames at mag 100 (hfw 1.27 mm), joined into a stage map in metres. Readable even 1.2 mm out of focus [P]. Frame centres (0, ±0.3 mm) are [G].
- **Recognise by shape and relative size, never by stored coordinates.** Layouts, pad counts and sizes change with seed [P], and the scored seeds are unknown.

| Recogniser | Looks for | Used by |
|---|---|---|
| comb | densest patch of parallel lines | 4 MEMS challenges |
| bond pad | solid bright square | asic-pad |
| metal window | large dim block split into steps | asic-m1..m4 |
| grating | wide end of a long wedge | grating-pitch, grating-duty |
| heater | patch of straight parallel lines | spiral-pitch |
| cladding window | small solid rectangle, wider than tall | cladding |
| lens | largest disc | lens-diameter |
| test field | solid square beside the lens | lens-period, pillar-diameter |

- Fixes the lessons paid for [P]:
  - Try brightness cutoffs 35, 25, 15 % of the background-to-brightest range, because pads outshine everything.
  - Remove thin outlines before taking the largest block.
  - Smooth enough that noise does not merge with objects.
  - A comb must fill the upper, middle and lower third (a folded spring also has lines).
  - An empty noisy map must return nothing.
- 15 of 16 targets were found on seed 4, checked by eye only [P].
- **Approach.** Move (1 write), hfw ≈ 120 µm (mag ≈ 1060), coarse focus (section 6). Then fine centring, which was never built before:
  - Re-detect the single feature at 120 µm and centre it (1 write); again at measurement hfw (1 write).
  - Region centring alone left the pad 7-9 µm off, band centres 2-2.5 µm off, and the comb view centred on a gap [P].
- **Failure path.** One retry with the other detector; then go to the best-scoring candidate and mark the result low confidence.
- **Layout priors from sandbox seeds 1-4, 6, 7** (use for plausibility and recogniser shape, never as coordinates):
  - MEMS moving-finger pitch 13.5-20.0 µm, finger width 3.1-4.3 µm, narrow gap 1.6-2.6 µm.
  - Pad side 62-81 µm.
  - ASIC window: five equal 48 µm steps, M1, M2, M3, M4, empty.
  - Lens diameter 309-437 µm; test lattice about 59.8 µm square, period 0.45-0.47 µm.
  - Grating pitch 0.87-1.03 µm.
  - Spiral: two interleaved arms, inner radius 60-80 µm.

## 6. Stage 3: focus and astigmatism (target 20-25 s, ≤ 22 writes)

**Blur model** [G, built from two lesson observations]: blur diameter ≈ 0.01 × defocus.
- 110 µm of defocus hid a 1 µm grating at a 15 µm view; depth of field is about 1 µm at an 8 µm view.
- So defocus up to about hfw/10 costs about 1 px.

**Sharpness S** (the kind that worked [P]):
- Decimate to the native scan resolution first. At `res=512x384` the 768x1024 image is upsampled, so neighbouring rows are not independent; this step is [G] but follows from the upsampling.
- Take the horizontal derivative, split rows into odd and even sets, sum the product of the two sets. Noise cancels and horizontal charging streaks do not count.
- Lessons: sharp pad 29, 1.2 mm defocus 4, noise 0-1 [P]. The plain gradient score ranked noise above a sharp image [P].
- S is blind to horizontal edges: fingers horizontal S ≤ 4, same fingers with scan rotated 90° S 42-55 [P]. Always make the edges vertical with `srot` first.

**L1, coarse, at the 120 µm view.**
- Centre the search on `stage.wd` [G]: one data point (asic seed 2, wd 9.047 mm, autoFocus 8.96 mm); the start `focus` is 0.30-0.64 mm from `wd` in all 16 start states. Otherwise centre on the start focus with ±600 µm.
- 5 frames over ±300 µm, then 3 + 3, vertex from all readings. Using only the last round failed when charge drifted [P].
- Result [P]: within 17-77 µm of autoFocus on 13 of 16. M2, M3 and spiral were 180-780 µm away though they looked sharp; fine tracks aliasing at 117 nm pixels is a [G] explanation, so focus on a coarse edge there.
- If S significance < 4 at every focus value, do not move focus; shift to a neighbouring structure.

**L2, fine, at measurement hfw. Mandatory:** L1 left up to 110 µm at close-up [P].
- Preferred [G]: blur parabola. Fit the edge blur σ² from the edge estimator against focus, 3-4 frames spanning ± the expected residual; the vertex is the focus.
- Proven but slow fallback: S sweep, about 20 frames [P].
- If nothing is resolvable at measurement hfw, add a step at 3-4× that hfw on a coarse edge.

**Astigmatism.**
- Start errors are 0.1-0.3 knob units; they shift best focus by about 40 µm and smear fine detail [P]. Only `stigY` was ever corrected live [P].
- 1-D targets: only blur across x matters. Probe each of `stigX`, `stigY` at 0 and ±0.15, parabola on σ² (or 1/S), skip a knob with a flat response, then 2 focus frames [G].
- 2-D targets (pillars) need both directions: repeat at `srot`+90°.

**Dose rule.**
- Focus and stigmate on a sacrificial site, then move to fresh, equivalent structure and measure there in 1-2 frames.
- Why [P]: MEMS fingers grew 3.11 → 3.57 µm over repeated frames at 15 kV and did not change at 2.5 kV; photonic and metalens brightness ran away at tight views; metalens close-ups burned a dark mark.
- Focus frames use `res=512x384` and short dwell.

## 7. Stage 4: measurement core

**7.1 Acquisition.**
- `res=1024x768`. Ten of the 16 challenges start at 512x384, where half the pixels are interpolated.
- Dwell 1.5e-6 to 3e-6 (frame 1.2-2.4 s).
- One measurement frame plus one confirmation frame.

**7.2 Sampling.**

| Quantity | hfw rule (pixel = hfw/1024) | Gate minimum |
|---|---|---|
| fine period p (grating, lattice, tracks, turns) | 15-30·p; 15 µm proved for grating and lattice [P] | period ≥ 20 px, ≥ 8 periods |
| MEMS pitch P | about 8·P (110-160 µm) | ≥ 5 motifs, finger ≥ 20 px |
| width or gap, smallest dimension d | 12-20·d (MEMS: about 2.2·P = 30-44 µm) | d ≥ 40 px |
| single large object, size D | 1.6-1.8·D | object inside frame with ≥ 5 % margin |
| sub-µm discs | disc ≥ 30 px and ≥ 50 discs folded | |
| projected height h·sin(tilt) | band ≥ 40 px | |

A fixed field-of-view table gave pitches 70-87 % low [F]. The field is always chosen from a coarse estimate of the feature.

**7.3 Profile.**
- Estimate the line angle to 0.05° (maximise profile variance over ±3°).
- Shear rows by sub-pixel shifts before averaging: 0.5° of skew smears 6.7 px over 768 rows.
- Multiply distances along x by cos(skew).
- Use raw intensity, never a thresholded mask.

**7.4 Period.**
- Candidate from the autocorrelation or FFT.
- Anti-harmonic rule: take the longest period whose harmonic family is present. On the grating the strongest component is the third harmonic [P].
- Refine by a least-squares comb fit x_k = x0 + k·p over all same-type edges.
- The run-length rule 2·median(diffs) failed by +19.8 % [F].

**7.5 Edges.**
- Derivative-of-Gaussian extrema on the profile, then a local fit.
- Report three positions per edge: E_out (half-maximum on the outer flank of the bright rim), E_pk (rim peak), E_in (half-maximum on the inner flank). They coincide when there is no rim (BSE step).
- Also report the blur σ.
- Otsu thresholds gave width +10-15 % and gap −14 % [F].
- Default convention until section 8.4 is done: E_out for raised features [G]. It reproduced the autos-based values within 0.3-0.9 % on MEMS [P], but shares any bias of that rule.

**7.6 Aggregate.** Median over features, standard error = 1.4826·MAD/√n, closure checks, gates.

## 8. Calibration

1. **Scale.** Use the `pixel` readout, read one frame after the last mag change. Cross-check against `hfw`/1024 and 0.127/mag; a mismatch above 0.1 % is logged and the readout wins.
2. **Offline, once per specimen:**
   - Stage-shift test: move 20 µm, cross-correlate; expect agreement with the readout pixel within 0.3 %.
   - Isotropy at srot 0 and 90° on the square lattice.
   - Two-magnification consistency.
3. **After any hv change:** the image shifts by up to 3 µm [P], and focus presumably changes too [G]. Re-centre and refocus.
4. **Edge convention: the largest open risk.**
   - Line centre versus outer side moves MEMS width by about 6 % [P].
   - The fake instrument draws fingers about 10 % wider than its own truth [F], so it cannot settle this.
   - Offline tests on dev seeds:
     - (a) kV and detector invariance. Voltage changes the look, not the positions, and the rim thins at low kV [P]. The convention whose value is the same at 2.5, 8, 15 kV ETD and 5 kV BSE is the geometric edge.
     - (b) Two magnifications: a rim constant in µm is physical; constant in px is blur.
     - (c) Tilt: a top width scales as cos(tilt) across the tilt axis.
   - Record E_out, E_pk and E_in in every run so a second operator can switch convention without new code.
5. **Units.** Metres, or a bare ratio. Assert 1e-8 < value < 1e-3 for lengths and a sensible range for ratios before submit.

## 9. Gates and submit policy

| Gate | Pass condition |
|---|---|
| G1 beam | section 4 |
| G2 geometry | tilt, rot, srot readouts (read after one frame) equal the intended values within 0.02 rad |
| G3 identity | recogniser score above threshold and the challenge's context check (band index, finger type, uniform field) |
| G4 sampling | table in 7.2 |
| G5 sharpness | edge blur σ ≤ feature/10 and S significance ≥ 10 |
| G6 stability | saturated pixels < 1 %; `charging` readout off; mean brightness change between the two frames < 5 %; image shift < 1 px; values from the two frames agree within tol/4 |
| G7 precision | standard error ≤ tol/4 |
| G8 cross-check | two independent estimates agree within tol/3 (comb fit vs autocorrelation, x vs y for squares, circles and square lattices, closure 2w + g1 + g2 = pitch, or a second magnification) |
| G9 plausibility | value inside 0.3-3× the sandbox range (catches harmonics and unit slips only) |

Policy:
- All gates pass → submit immediately.
- A gate fails and t < soft deadline and retries < 2 → repair that gate only (fresh site, refocus, re-centre) and re-measure.
- Otherwise → submit the best estimate by this ladder:
  1. Gated value.
  2. Ungated fine value.
  3. Coarse value from the 120 µm view.
  4. Median of the sandbox range.
- Confidence = fraction of gates passed, weighted. Calibrate it offline; it never blocks a submit.

## 10. Canonical imaging state per specimen (set in Stage 0)

| Specimen | hv, detector | Evidence | Exceptions |
|---|---|---|---|
| soimems | 2.5 kV, ETD | BSE made pads outshine the comb; no growth over 6 frames at 2.5 kV [P] | tilt-height re-tilts after locate |
| asic | 15 kV, ETD | clear, no charging, pad rim under passivation visible; 5 kV BSE is also clear but hides the rim [P] | track workers A/B against 5 kV BSE offline; default stays unless dose growth or polarity ambiguity is shown |
| photonic | 1.5 kV, ETD | only setting with flat brightness over 8 frames; 2.5 kV ETD sharp without charging at a 20 µm view [P] | spiral needs ≥ 10 kV (invisible at 7 kV BSE on some seeds, clear at 15 kV) [P]; cladding decides |
| metalens | 1.5 kV, ETD | same charging test [P] | lens-diameter: no charging at 100-240 µm views at 2.5-15 kV [P]; pillar: 2.5 kV faint, 5 kV clear but charges and burns [P] |

- A 15 kV ASIC map at mag 100 was never run live [G]; test the recognisers on the 600 µm-wide 15 kV recordings.
- Low vacuum is stable but streaky and noisy [P]: not used.

## 11. What the lessons proved, and what failed

Proved live [P]:
- Gun, aperture and stig-centre recipe: 32 of 32 runs at full beam.
- Two-frame map at mag 100 with shape recognisers.
- Row-split sharpness and the 5 + 3 + 3 focus search.
- Scan rotation for horizontal features.
- MEMS pitch from the four-edge motif: within 0.05-0.1 % of an independent geometry fit on 3 seeds.
- Lens period and grating pitch at a 15 µm view: 0.01-0.14 % from the autos-based value. No independent truth.
- Low kV against charging.
- Focusing beside the target.

Failed or unusable:
- Plain gradient sharpness; focusing on the start view.
- Otsu edges; a fixed field-of-view table.
- Run-length pitch; the median of all bands for M1-M4.
- Placeholder formulas for cladding (+500-900 %) and tilt height (+320-630 %) [F].
- Texture-driven search (0.55 mm off); stored coordinates.
- Reading meters or controls without a frame wait.
- A long HTTP timeout.
- The fake scenes as a locate, width or tilt benchmark: targets alone on an empty background, wrong sizes, wrong tilt model.
- SAM on the critical path: finger types confused 20-26 %, the touch rule fails on noisy frames, masks are at quarter resolution, only soimems was trained. Its geometry findings are used as priors only.

## 12. Offline validation before any scored run

- Build a replay corpus: for each challenge, sandbox runs from `apply_challenge_start` on dev seeds 1-4, 6, 7, with every frame and readout saved. All image code is tested on replays.
- References, none of which is ground truth:
  - Autos-based repeats (our measurement after the sandbox auto focus and stigmation).
  - Varrun's geometry fits: MEMS pitch, pad side, lens radius.
  - Invariance tests from section 8.
- Go-live gate per challenge:
  - 6 of 6 dev seeds inside tol/2 of the reference.
  - All gates pass.
  - Time within tier.
  - Then one untouched check on holdout seeds 5 and 10.
- The sandbox has dust and the scored runs do not, so the sandbox is the harder case.
- Scored runs need team agreement, the `--live --i-mean-it` flags and both prompts.

## 13. What each worker strategy must contain

1. Exact definition of the measurand and the edge convention, with its evidence tag.
2. Deviations from sections 3-10 and why.
3. Step table with hfw or mag, hv, detector, res, dwell, writes and seconds per step.
4. The OPM specialisation: orientation, profile type, estimator, formula.
5. Gate thresholds in px and %.
6. Fallback ladder and retry actions.
7. Offline tests that must pass before going live.
8. List of guesses.
