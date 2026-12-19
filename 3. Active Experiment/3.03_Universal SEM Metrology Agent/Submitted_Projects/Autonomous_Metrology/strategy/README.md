# Strategy overview

**Verdict on the drafts.** All 16 respect the hard rules (always submit, orchestrator-only submit, no stored coordinates, holdout seeds untouched until the end), and all have gates and a fallback ladder. Three problems cut across them and must be fixed before anyone writes code:

1. **Four different 'shared' ASIC procedures.** The M1, M2, M3 and M4 drafts each claim to be the band-N procedure, yet disagree on focus target, identity test, field rule, edge estimator and site layout. One procedure is fixed below.
2. **Pairs that claim to share code do not.** Width/gap, grating pitch/duty, lens period/pillar and the two height challenges differ in sites, focus ladders and estimators.
3. **Edge convention is open for 9 challenges** (width, gap, pad, M1-M4, duty, pillar). It moved MEMS width by about 6 % [P] and no live gate can catch it. One offline experiment settles it for all of them.

Pass chances and points below are my estimates, not measurements. If everything is built the expectation is about 4,800 of 16,000; the first four work packages hold about 2,500 of that.

## Shared pipeline in brief

normalise (tilt, rot, srot, beam shift to 0; hv and detector per specimen) → column align → two-frame map at mag 100 → shape recogniser → focus ladder → oriented-profile measurement (period estimator + edge estimator on a 1-D profile) → gates → always submit.

Decisions that replace per-draft choices:

- **Align magnification.** Mag 100 for all 16. The mems-width draft aligns at mag 840 on a guess that the wobble meter scales with mag; experiment 1 tests that once, and the result applies to all or none.
- **Map.** Mag 100, frames at (0, ±0.3 mm), 512x384. If the comb recogniser needs 1024x768 (mems-width's argument), all four MEMS challenges use it.
- **Levels.** One `set_levels` routine (1st percentile ≥ 3 %, 99.9th ≤ 92 % of full scale, at most 2 writes), re-checked for free at each new view. Seven drafts invented their own.
- **L1 focus.** Centre on `wd`, 5 frames over ±300 µm, then 3 + 3; if the peak is at an end, extend 300 µm toward the start focus. Evidence: asic seed 2 autoFocus was 87 µm from wd and 443 µm from the start focus [P]. Drafts may not define their own centre rule.
- **Focus ladder.**
  - Sweep spacing is at most half the defocus range over which the feature stays resolved: about 50 × the smallest period or width, from blur ≈ 0.01 × defocus [G].
  - Any measurement at hfw ≤ 20 µm gets a mid rung at 30-40 µm.
  - Every sweep states what happens with fewer than 3 usable readings or a vertex outside the span.
  - Five drafts break one of these.
- **Edge estimator.** One blur-explicit fit: step levels plus an optional rim, convolved with a Gaussian σ. It returns the step position, the deblurred E_out / E_pk / E_in and σ. Raw half-maximum positions are logged only. With a rim narrower than σ they move about 1.2σ per edge (M1 and M3 drafts), so they cannot be the answer for sub-µm features and are suspect on MEMS.
- **Geometry.** One module holding the measured view rule [P]. Stage commands are in the stage frame and do not depend on srot; only the pixel-to-stage conversion does.
- **Heights.** One `height_from_tilt_series(bands, tilts)` fitting Δ(θ) = c + d·cos θ + h·sin θ, used by tilt-height and cladding.
- **Time model.** Seconds per write-plus-frame is measured once; drafts assume 1.0 to 1.5 s.

## The 16 challenges

| Challenge | Quantity (tol.) | Method | Main risk | Pass chance |
|---|---|---|---|---|
| um-mems-pitch | moving-finger pitch (1 %) | 4-edge comb fit in the 120 µm view, 2.5 kV ETD | pixel scale vs organiser truth; tip band giving 2P | 85 % |
| um-pic-grating-pitch | tooth pitch (1 %) | comb fit + Fourier least squares at 15 µm, 1.5 kV | p/3 harmonic; image scale | 70 % |
| um-lens-period | lattice constant (1.5 %) | 2-D lattice basis at 15 µm, 1.5 kV | fine focus finding the lattice; scale | 70 % |
| um-lens-diameter | outside diameter (1 %) | circle fit to 720 rim points, whole lens in frame | low-mag scale and distortion; rim on graded pillar fill | 65 % |
| um-asic-pad | full metal side (1.5 %) | nested-step strip fits, 15 kV ETD | buried rim not seen, or wrong point on it | 55 % |
| um-mems-width | finger width (2 %) | comb edges at 30-40 µm | edge convention (6 %) | 45 % |
| um-mems-gap | narrow gap (3 %) | same frames as width | edge convention (7-12 %); blur | 40 % |
| um-asic-m1-width | track width (4 %) | band-N procedure, N = 1 | never measured; polarity; convention | 40 % |
| um-asic-m2-width | track width (4 %) | band-N, N = 2 | same | 40 % |
| um-asic-m3-width | track width (2.5 %) | band-N, N = 3 | same, plus band slip | 35 % |
| um-asic-m4-width | track width (2 %) | band-N, N = 4 | same, tightest tolerance | 30 % |
| um-pic-spiral-pitch | turn spacing (2 %) | polar unwrap + comb fit, 15 kV | line spacing s or per-arm 2s | 35 % |
| um-pic-grating-duty | tooth width / pitch (3 %) | folded unit cell, forward model | polarity; ±7 nm per edge | 30 % |
| um-tilt-height | finger height (3 %) | sidewall band at two tilts | base hidden by the neighbour; never measured | 30 % |
| um-lens-pillar-diameter | pillar top diameter (3 %) | lattice fold + radial model | which edge is the top; visibility at low kV | 25 % |
| um-pic-cladding | oxide wall / SiN block height (4 %) | tilted band ratio with tilt-0 reference | what the walls are; SiN band of about 100 nm | 20 % |

## Canonical ASIC band-N procedure (replaces the four drafts' versions)

1. **Beam.** 15 kV ETD, decided once for all four by the convention and dose experiments; 5 kV BSE is the registered alternative.
2. **Identity.**
   - One 300 µm frame at srot 0 showing all five steps (M3 draft).
   - Count from both ends and require the H, V, H, V, empty orientation signature, implemented with the M2 draft's strip orientation energy.
   - Re-check the neighbour pattern at 120 µm.
   - If the count and the signature disagree: re-zero rot and srot, re-image, then follow the signature relative to the empty step and mark low confidence.
3. **L1 focus.** On a bond pad (M2 draft), the only target with live evidence: 17-21 µm from autoFocus [P]. Step-boundary focus replaces it only if it lands within 30 µm on 6 of 6 dev seeds.
4. **Mid focus.** At a 30 µm view on resolved tracks (srot π/2 for N = 1, 3), then a blur parabola at measurement hfw. Stigmation only if σ fails the gate.
5. **Field.** hfw = 1024·m/48 with m = min(track, space); at least 6 complete tracks; floor 20 px; at most 30 µm so the step boundaries stay out.
6. **Sites.** Focus site and measurement site separated in stage Y by hfw + 5 µm. Y is the band's long axis for every N: along the tracks for N = 2, 4 and across them for N = 1, 3.
7. **Measure.**
   - Two ETD frames on the fresh site, shared edge fit, median over complete tracks.
   - A BSE polarity frame only if the offline polarity rule is not 6/6.
   - A π-rotated frame only if scan-direction asymmetry is shown above 0.3 %.

## Build order (expected points per hour of work; hours are guesses)

| Rank | Work package | Challenges | Hours | Expected points | Points / hour |
|---|---|---|---|---|---|
| 0 | Core: instrument wrapper, Stage 0, align, map, focus ladder, geometry, replay recorder, gates | all | 14 | enables all | n/a |
| 1 | Comb pitch | mems-pitch | 3 | 630 | 210 |
| 2 | Periodic estimator, 1-D and 2-D | grating-pitch, lens-period | 6 | 1,020 | 170 |
| 3 | Rim circle fit | lens-diameter | 4 | 475 | 120 |
| 4 | Nested-step square | asic-pad | 5 | 390 | 80 |
| 5 | Band-N tracks | asic-m1..m4 | 12 | 860 | 70 |
| 6 | Comb edges | mems-width, mems-gap | 8 | 545 | 70 |
| 7 | Unit-cell fold | grating-duty | 5 | 180 | 35 |
| 8 | Spiral unwrap | spiral-pitch | 7 | 220 | 30 |
| 9 | Lattice fold | pillar-diameter | 6 | 165 | 27 |
| 10 | Tilt-series height | tilt-height | 8 | 180 | 22 |
| 11 | Tilted ratio | cladding | 10 | 115 | 11 |

- The shared edge fit from package 4 is reused by 5, 6, 7 and 9.
- Score mems-pitch first: a `correct` reply confirms the pixel scale to 1 % for every later length.
- A challenge is scored only after its go-live gate passes; a weak run uses up the single attempt.

## Sandbox experiments to run first

These need operator time, not code, and run in parallel with the core build.

1. **Instrument facts** (one session).
   - Ledger count of a multi-control set.
   - Seconds per write and per frame.
   - Schema ranges: mag, srot, hv, tilt.
   - Whether `wobble` must be on for the meters.
   - Whether the meters scale with mag.
   - Touch alarm when tilt goes to 0.
2. **Scale and geometry.**
   - Stage shift against the `pixel` readout at mag 170 to 25,000 and at three focus values.
   - srot rotation centre and sign.
   - The view rule on asic, photonic and metalens (it was measured on soimems only).
   - This affects all 14 length answers.
3. **Focus.**
   - autoFocus against wd and start focus on all 16 start states.
   - The blur-per-defocus coefficient.
   - The 180-780 µm disagreement on M2, M3 and spiral [P].
4. **Edge-convention battery.**
   - Targets: MEMS fingers, pad rim, M1-M4 tracks, grating teeth, pillars. One script.
   - Conditions: kV and detector, two magnifications, defocus series, tilt.
   - It decides the convention for 9 challenges.
5. **Unknown ranges.**
   - Track width and pitch per band.
   - Spiral spacing and arm count.
   - Duty.
   - Pillar D/p.
   - Finger height against gap.
   - Cladding heights and what the walls look like tilted.
6. **Dose and charging at measurement views.** asic at 15 kV; photonic at 1.5 kV for 2.5-15 µm views; metalens at 1.5 and 2.5 kV for 8 µm views.
7. **Recognisers at the planned beams.** 15 kV ETD asic map, 15 kV ETD heater, 6 kV BSE lens.
8. **Tilt behaviour.** Slide, focus shift, which walls show, on soimems and photonic.

## Questions for the organisers

- Does 'adjacent turns' of the spiral mean neighbouring lines or the same arm?
- May a second operator run a pre-registered alternative convention?
- May our own earlier server reply (mems-width) choose the convention for mems-gap?
- Is there a competition deadline?
