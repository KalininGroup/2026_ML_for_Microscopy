# um-asic-m4-width: width of one M4 metal track in band 4 of the stepped passivation window (metres, 2 % tolerance)

Evidence tags follow the playbook:
- **[P]**: measured live in the previous sandbox logs.
- **[F]**: seen only on the fake instrument.
- **[G]**: a guess that must be checked offline.

This document is the shared **band-N procedure** for all four track challenges, written with N = 4. Section 2.0 lists the only parameters that change between M1, M2, M3 and M4. It follows the canonical band-N procedure:
- Identity comes from a 300 µm five-step frame plus a 120 µm neighbour check.
- L1 focus is done on a bond pad.
- The field of view is hfw = 1024·w0/48, capped at 30 µm.
- The sacrificial and measurement sites are separated in stage Y.

## 1. What is measured

**Measurand.** The lateral width of one metal track in the M4 step of the stepped passivation window.
- Width is taken perpendicular to the track's long axis, at the top surface, seen from above at tilt 0.
- At zero stage and scan rotation, M4 tracks run up and down the image [P, Langa entry 7, SAM log 10]. Their width therefore lies along image x, the fast scan axis, and no scan rotation is needed.
- Report one number in metres: the median width over all complete tracks in view, using the edge convention chosen offline (section 3, step 9).

**Which band: the brief's definition is primary.** M4 is the **fourth band from the left at zero stage and scan rotation**.
- The agent sets `rot = 0` and `srot = 0`, verifies both readouts, and counts the five window steps from the left in a 300 µm frame. Band 4 is the answer.
- The empty fifth step must lie immediately right of band 4. This, and the track orientations of the neighbours, are **consistency checks**, not the definition.
- If the count and the checks disagree, the agent re-zeroes `rot` and `srot`, re-images and recounts. Only if the disagreement persists does it take the track-bearing step adjacent to the empty step, with low confidence (section 5, G3).
- Sandbox geometry: five equal 48 µm steps at world x = 300-540 µm on all six sandbox seeds, ordered M1, M2, M3, M4, empty [P, SAM log 20]. M4 is therefore world x = 444-492 µm. This is used only as an offline validation label, never as a live coordinate.

**Edge convention: the main open risk.**
- Edge positions are **deblurred parameters** of a shared model: an intrinsic step plus a bright rim, convolved with a Gaussian PSF of width σ shared by all edges in the frame (section 3, step 9).
- Four positions are reported per edge:
  - E_step: the material step.
  - E_pk: the rim centre.
  - E_out: the intrinsic rim's dielectric-side boundary.
  - E_in: the intrinsic rim's metal-side boundary.
- Half-maximum crossings of the blurred curve are **not used**. They move about 1.2σ per edge as focus changes. At 48 px per track, a 1 px change in σ would move the width by about 5 %.
- Provisional convention: E_out [G], the playbook default. The MEMS evidence for "outer side" (0.3-0.9 % against the autos-based values [P]) used a blurred-curve rule, so it does not transfer directly to the deblurred E_out.
- The final choice comes from offline test T3 (section 6). All four widths are logged on every run.

**Expected range [G].** No M4 track has ever been measured: the live run ended before the M2-M4 close-ups [P].
- At challenge zoom (86-166 nm pixels) a track is "a few pixels wide, finer than SAM's quarter-resolution mask" [P, SAM log 20]. That suggests sub-micrometre tracks.
- Track size differs by seed and layer [P].
- Design range: **0.3-1.5 µm**. Plausibility gate: 0.1-5 µm.
- The sandbox prior is measured in T0 before going live.

**Tolerance in metres.** 0.02·w.

| w | Tolerance | Design target tol/4 |
|---|---|---|
| 0.3 µm | 6 nm | 1.5 nm |
| 0.5 µm | 10 nm | 2.5 nm |
| 1 µm | 20 nm | 5 nm |
| 1.5 µm | 30 nm | 7.5 nm |

At the planned 48 px per track, the tolerance is 0.96 px of total width, about 0.48 px per edge. The design target is about 0.12 px per edge.

## 2. Instrument plan

### 2.0 Band-N parameters (the only things that differ between the four track challenges)

| N | Layer | Tol. | Tracks at srot 0 [P] | srot for L2 and measurement | Left neighbour (120 µm check) | Right neighbour |
|---|---|---|---|---|---|---|
| 1 | M1 | 4 % | horizontal | +π/2 after final centring | window wall (no tracks) | M2: vertical tracks |
| 2 | M2 | 4 % | vertical | 0 | M1: horizontal | M3: horizontal |
| 3 | M3 | 2.5 % | horizontal | +π/2 after final centring | M2: vertical | M4: vertical |
| **4** | **M4** | **2 %** | **vertical** | **0** | **M3: horizontal** | **empty step: no tracks** |

Rules shared by all four bands:
- Band counting, centring and all stage-move planning are done at srot = 0.
- For N = 1 and 3, the stage moves after the scan is rotated use the rotated pixel→stage matrix.
- **For M4 the scan never leaves srot = 0.**

### 2.1 Step table

Canonical state for the whole run: 15 kV, ETD, spot 5 (start value), tilt 0, rot 0, srot 0, beam shift 0. There is no hv change after Stage 0.

Timing assumption: about 1.2 s per write plus a fresh frame at 512x384 [G]. T9 replaces this figure.

| # | Step | Settings | Writes | Time |
|---|---|---|---|---|
| 0 | Normalise | Read schema, `vacuum`, `beam`, `wd`, `wdMin`, `touchAlarm`, `frameTime`. One set: `tilt=0, rot=0, srot=0, bsX=bsY=0, hv=15000, detector=etd, res=512x384, dwell=6e-7, mag=100`. Leave `wd` untouched. Tilt only decreases (0.471 → 0); read `touchAlarm` afterwards. | 1-3 (up to 9 if each control counts as a write [G]) | 5 s |
| 1 | Column align | Gun: log-parabola per knob, up to 2 rounds (start transmission is 4 %). Then aperture, then stig centre, by trilateration, with a one-frame wait before every panel read [P]. Gate G1. | ≤ 25 | 25 s |
| 2 | Map | 2 frames at mag 100 (hfw 1.27 mm, 2.48 µm native px), stage (0, ±0.3 mm) [G]. Run the window recogniser and the bond-pad recogniser. Choose the pad nearest the window. | 2 | 6 s |
| 3 | L1 on bond pad | Move to the pad centre; mag 1058 (hfw 120 µm). One levels set: pad plateau at about 85 %, passivation at about 20 % [G]. Keep these levels through step 6 for polarity rule P1. Coarse focus on the pad's four edges, centred on `stage.wd` [G]: 5 frames over ±300 µm, then 3 + 3, vertex from all readings [P]. On asic seed 2 this landed 17-21 µm from autoFocus [P]. Tracks are avoided because they alias at 117 nm px, the likely reason M2 and M3 focus was 180-780 µm off [P/G]. | 13 | 16 s |
| 4 | Identity frame | Move to the map's window centre; mag 423 (hfw 300 µm, 586 nm native px; a 48 µm step is 82 native px; the 240 µm window has about 30 µm margin per side). Read back `rot` and `srot` (G2). Count steps from the left, take band 4, check that band 5 is empty (section 3, step 2). | 2 | 4 s |
| 5 | 120 µm neighbour check and recentre | Move to the band 4 centre; mag 1058, `res=1024x768`, `dwell=6e-7`. Run the orientation test on M3, M4 and the empty step (section 3, step 3). Fit both M4 boundaries, then recentre to within 2 µm in x and onto the window's y-centre. | 4 | 6 s |
| 6 | Site F: L2a, coarse w0 | Move to (x_c, y_c + D/2), with D defined below. mag 4233 (hfw 30 µm), `res=512x384`. S sweep on tracks (vertical edges): 5 frames at ±100 µm (50 µm steps), then 3 frames at vertex ±25 µm; vertex from all 8 frames. If the vertex is at the span edge, extend by 50 µm, at most twice. Set the vertex plus `res=1024x768, dwell=1e-6`, take one frame, and from it get w0, p0 and polarity rule P1. | 11 (+2) | 15 s |
| 7 | Site F: L2b fine focus and stig | Set mag = 0.127/hfw_m (field rule below), `res=512x384`, `dwell=1e-6`. Stig: probe `stigX` then `stigY` at ±0.15, fit a σ² parabola per knob, skip a knob with a flat response, set (6 writes). Blur parabola: 3 frames at f* − 8, f*, f* + 8 µm, fit σ²(f), set the vertex, applying the extension rule in section 3, step 10 (4 writes, up to +3). | 11 (+3) | 15 s |
| 8 | Measure at fresh site M | Move to (x_c, y_c − D/2). One set: `res=1024x768`, `dwell=2e-6` (frame about 1.6 s), measurement levels with the 1st-99th percentile in 10-90 %. Take frames F1 and F2. **Only if no ETD polarity rule passed 6/6 in T2:** `detector=bse`, `dwell=4e-6`, frame F3 (+2 writes, about 4 s). | 2 (+2) | 6 s |
| 9 | Compute and submit | Section 3, then gates, then submit. | 1 | 3 s |
| | **Total** | | **≈ 73** (≤ 84 with every extension; cap 130 for repairs; never above 175) | **≈ 101 s** |

Tier B schedule:
- Submit by 120 s (decay factor 0.79).
- Soft deadline 200 s; hard deadline 420 s; absolute deadline 540 s.
- At most 2 repairs, each capped at 30 s and 8 writes.
- Live align plus locate took 47-98 s in the lessons, including server stalls [P], so expect 110-150 s in practice.
- HTTP timeout 10 s, with 3 retries on reads and idempotent sets, including `ReadTimeout`. Never auto-retry `submit`.

**Site separation in stage Y.**
- M4 tracks run along y, so sites F and M lie on the same tracks.
- D = 0.375·30 µm + 0.375·hfw_m + 3 µm. This is half the height of the 30 µm site-F frame, plus half the height of the measurement frame, plus a margin.
- D ranges from 16.6 µm (hfw_m = 6.4 µm) to 25.5 µm (hfw_m = 30 µm).
- Both sites must lie at least 3 µm inside the window's top and bottom edges, as measured on the 300 µm frame.
- If the window is too short, see Open question 6 and gate G6.

**Field of view.** hfw_m = min(1024·w0/48, 30 µm), with w0 the coarse width in metres from step 6. Each track then spans about 48 px.

| w0 | hfw_m | mag | pixel | px per track | periods in view if p = 2w |
|---|---|---|---|---|---|
| 0.3 µm | 6.4 µm | 19 840 | 6.25 nm | 48 | 10.7 |
| 0.5 µm | 10.7 µm | 11 900 | 10.4 nm | 48 | 10.7 |
| 1.0 µm | 21.3 µm | 5 950 | 20.8 nm | 48 | 10.7 |
| 1.5 µm | 30 µm (cap) | 4 233 | 29.3 nm | 51 | 10 |
| 2.5 µm | 30 µm (cap) | 4 233 | 29.3 nm | 85 | 6 |

Constraints:
- If fewer than 5 complete tracks fit, widen to hfw = 1024·w0/40, keeping w ≥ 40 px.
- If 5 tracks still do not fit, add site M2 at x_c ± 0.8·hfw_m. This sees new tracks rather than the same tracks again. It must stay within the band: |offset| + hfw_m/2 + 3 µm ≤ 24 µm.
- The 30 µm cap with ≤ 3 µm centring error keeps every view inside the 48 µm band (15 + 3 < 24 µm), so bands never mix.
- An error of ±15 % in w0 gives 41-56 px per track, still above the G4 minimum.

### 2.2 Detector and kV decision

**15 kV ETD for the whole run.**
- 15 kV ETD is clear on the asic with no charging, and it shows the pad rim under the passivation [P].
- A single hv for the whole run avoids the image shift of up to 3 µm and the refocus that an hv change causes [P].
- BSE is used only as a conditional polarity frame (step 8). Al (Z = 13) against oxide is weak atomic-number contrast and may show nothing.

Switch the whole run to 5 kV BSE only if offline tests show one of:
- (a) No polarity rule works at 15 kV, but BSE contrast at 5 kV does (T2).
- (b) Every deblurred 15 kV convention differs from the invariant geometric value by more than tol/2 (T3).
- (c) Width grows by more than 0.3 % over the first two frames at 15 kV (T4). Dose growth was seen on MEMS at 15 kV [P] and is untested on the asic.

## 3. Measurement algorithm

**Deviations from the playbook, each justified:**
- **L1 on a bond pad instead of the 120 µm target view.** M4 tracks alias at 117 nm px. Focus on M2 and M3 was 180-780 µm off [P], while pad focus was within 17-21 µm [P]. The pad and the window floor differ in height by the passivation stack, a few µm [G], which is well inside the L2a span.
- **Two-level L2.** L2a at 30 µm also yields w0, which the field rule needs.
- **BSE frame only when the offline polarity rule is not 6/6.**
- No playbook rule fails for this challenge.

### 1. Window and pad recognisers (map, srot 0)

1. Smooth with σ = 2 native px.
2. Threshold at 35, 25 and 15 % of the background-to-brightest range, in that order [P]. The window sits at about 24 % [P].
3. Apply a morphological opening with an 8 µm disc to remove thin outlines and the ETD chip outline [P].
4. Window candidate: a block 200-280 µm wide whose column-mean profile has derivative peaks consistent with a 48 ± 4 µm step comb.
5. Compute the extent only from columns more than 50 % inside the block. A lower cutoff caught the outline and shifted M4 by 14 µm [P].
6. Pad candidate: a solid bright square of 50-100 µm side; take the nearest one to the window.
7. Convert to stage coordinates with ΔstageX = −(u−512)·pixel and ΔstageY = −(v−384)·pixel.

### 2. Band count in the 300 µm frame (primary definition, gate G3a)

1. Decimate to native resolution, then compute the column-mean profile over the window's rows (from the recogniser box, shrunk by 10 µm).
2. Fit erf steps at the left wall, at 4 internal step edges and at the right wall, using a joint comb fit x_k = x0 + k·s with s = 48 ± 4 µm.
3. If one internal edge is weak, infer it from the comb and flag it.
4. Bands 1-5 are the intervals between successive edges, counted from the left. Band 4 is the target.
5. Checks:
   - G2 readouts are rot = srot = 0 within 0.02 rad.
   - Band 5 has a pixel standard deviation at most 0.5× the median of bands 1-4. The empty step has no track texture [G]; threshold to be set in T1.
6. If band 1 looks empty instead:
   - Re-set `rot=0, srot=0` (1 write), wait one frame, re-read and re-image.
   - If band 5 is now empty, continue normally.
   - If not, take as M4 the track-bearing band adjacent to the empty one. Mark G3 low confidence and log `orientation_anomaly`.

### 3. Neighbour check at 120 µm (gate G3b)

1. With M4 centred, take three patches:
   - M4 centre: −18 to +18 µm.
   - Left (M3): −56 to −28 µm.
   - Right (empty): +28 to +56 µm.
2. Apply a Hann window and a 2-D FFT to each patch. A patch is periodic if its largest off-DC peak is more than 8× the median of its radial annulus [G, tuned in T1].
3. Orientation is the wavevector angle. This test survives aliasing: a vertical grating has only k_x content, and folding keeps k_y = 0.
4. Expected result:
   - M4: peak within ±10° of the k_x axis.
   - M3: peak within ±10° of the k_y axis.
   - Right patch: no peak.
5. If M4 appears flat because the sampling washes out the tracks, defer the orientation check to the step 6 frame (vertical tracks required). G3b then rests on the M3 and empty checks only.
6. Recentre using the fitted M4 boundaries, and move in y to the window centre.

### 4. Coarse estimate (step 6 vertex frame, 30 µm, 1024x768)

1. Column-mean profile, then autocorrelation, giving p0.
2. Run the edge fit of step 9 with A = 0 to get w0 as E_step widths.
3. Apply polarity rule P1 (step 8 below).
4. If w0 < 10 px (< 0.29 µm), the next zoom still follows the field rule; nothing else changes.

### 5. Pre-processing of F1 and F2

- Convert to float64.
- Flag saturation (≥ 65 000 or ≤ 50); G6 requires fewer than 1 % saturated pixels.
- No global flattening: plateau levels are fitted locally in the edge model.

### 6. Orientation and profile

1. Skew θ ∈ [−3°, 3°] in 0.05° steps, choosing the value that maximises the variance of the column mean after shearing row y by −y·tanθ (linear interpolation).
2. Compute the full profile P(x) and four strip profiles of 192 rows each.
3. Register F2 to F1 by cross-correlating the profiles, with a parabolic peak.
   - If the shift is under 1 px, average the registered profiles for the final fit.
   - Keep per-frame results for G6.
4. Multiply distances by cos θ.

### 7. Period

1. Autocorrelation of P − mean.
2. Anti-harmonic rule: take the longest lag whose harmonic family is present (playbook 7.4).
3. Least-squares comb fit x_k = x0 + k·p, separately over rising and over falling E_step positions.
4. p is the mean of the two fits; they must agree within 0.2 %.
5. Requirement: p ≥ 20 px and ≥ 5 periods.

### 8. Polarity: which stripes are metal

Live, use the first rule that passed **6/6** in T2:

| Rule | Frames | Test |
|---|---|---|
| **P1: pad reference** | ETD only, levels unchanged since step 3 | The stripe type whose plateau is closer to the recorded pad plateau than to the passivation plateau is metal. Assumes the intensity map does not depend on mag [G]. |
| **P2: ETD plateau order** | ETD only | A fixed relation, "brighter stripe = metal" or its opposite, as measured in T2 [G]. |
| **P3: BSE** | F3 at 15 kV | The brighter stripe is metal, accepted only if the plateau difference is at least 5σ_noise. Used only if neither P1 nor P2 is 6/6. |

- If P3 shows no contrast, use the rule with the best seed count in T2 and flag the polarity part of G3 as weak.
- Why this matters: an inverted polarity reports the space width. The error is |1 − 2d|/d, which exceeds the tolerance unless the duty d lies within 0.495-0.505.

### 9. Edges: shared deblurred edge fit

1. Detection: smooth with a derivative of Gaussian, σ_d = max(1 px, 0.03·w px). Keep extrema that alternate rising and falling and whose amplitude exceeds 5× the noise of the derivative.
2. Intrinsic model per edge (rising shown; falling edges mirrored):

   f(x) = L_s + (L_m − L_s)·H(x − x0) + A·rect((x − x_r)/r)

   Observed: I(x) = L_s + (L_m − L_s)·Φ((x − x0)/σ) + A·[Φ((x − x_r + r/2)/σ) − Φ((x − x_r − r/2)/σ)]
3. Joint fit per frame with `scipy.optimize.least_squares`:
   - One shared σ for all edges, because one PSF applies along x.
   - Plateaus L_s and L_m fitted locally per edge.
   - x0, x_r, A and r per edge, with A free in sign, r ≥ 0, and |x_r − x0| ≤ 3σ + 0.1·w.
   - Fit window: ±(4σ + r + 2 px).
   - Initial values come from separate per-edge fits.
4. Degeneracies:
   - If A < 3·SE(A), refit with A = 0. Then E_pk = E_out = E_in = E_step.
   - If r is unresolved (SE(r) > 0.3 px), E_out and E_in carry the uncertainty of r/2. If the chosen convention is E_out or E_in, this is reported to G7.
5. Deblurred positions, oriented so that "out" is the dielectric side:
   - E_step = x0
   - E_pk = x_r
   - E_out = x_r ∓ r/2
   - E_in = x_r ± r/2
6. Record σ for G5 and the blur parabola. Reject edges whose residual RMS exceeds 3× the noise.
7. Common-mode shifts, such as scan lag or asymmetric detector shadowing that moves both edges one way, cancel in the width. Only differential bias remains, which T7 and T3b measure.

### 10. L2b extension rule (blur parabola)

1. Fit σ²(f) = a + b·(f − f*)² to all frames taken so far.
2. Accept the fit if b > 0 and f* lies inside the sampled span.
3. Otherwise add one frame 8 µm beyond the end with the lower σ², and refit. Repeat at most 3 times, reaching ±32 µm.
4. If it is still unbracketed, run a 5-frame S sweep at ±50 µm on the tracks, then 3 blur frames at ±8 µm around the new vertex.
5. Same procedure for the stig parabolas, with ±0.15 extended by 0.15, at most twice.

### 11. Widths

1. For each complete metal track (both edges inside the frame and more than 3σ + r from the border), compute w_conv = E_conv(falling) − E_conv(rising) for each of the four conventions. Spaces s = next rising − this falling, using E_step.
2. Pixel size is the `pixel` readout taken one frame after the last mag change. Cross-check against hfw/1024 and 0.127/mag; a mismatch above 0.1 % is logged and the readout wins.
3. Tilt is 0 and the view rule squashes only y [P], so x widths need no tilt correction.

### 12. Aggregation

1. Per track, take the median over 4 strips × 2 frames, giving 8 estimates.
2. w is the median over tracks; SE = 1.4826·MAD/√n.
3. Unequal tracks:
   - If MAD/median > 1.5 %, split into two groups at the largest gap, if that gap exceeds 3·MAD.
   - Report the median of the larger group, the typical M4 track; ties go to the group nearer the band centre.
   - Log both groups and count it as a G7 failure, which triggers site M2 [G].
4. Closure: w_step + s̄ = p within 0.5 %.

### 13. Output

- value = w_conv in metres, for example 6.12e-7.
- Assert 1e-8 < value < 1e-3 and 0.1 µm ≤ w ≤ 5 µm.

## 4. Error budget

Sizes are relative to w, at 48 px per track. The tolerance is 2 % (0.96 px of width).

| Source | Size | Basis | Control |
|---|---|---|---|
| Pixel scale | ≤ 0.2 % | [G] | T5 stage-shift test ≤ 0.3 % |
| Skew after correction | < 0.01 % | geometry | angle found to 0.05° |
| Edge noise (≥ 5 tracks, 768 rows × 2 frames) | 0.1-0.3 % (≈ 0.05-0.1 px per edge) | [G] | G7 SE ≤ 0.5 % |
| Focus dependence with **deblurred** edges | ≤ 0.2 % over σ = 1-4.8 px for E_step and E_pk; ≤ 0.6 % for E_out and E_in when r < 2σ | [G], to be shown in T3b | G5 σ ≤ 0.1·w; L2b |
| *Focus dependence for blurred half-max, for comparison (rejected)* | *≈ 2.4 px of width per px of σ ≈ 5 %* | geometry | *not used* |
| PSF shape mismatch (non-Gaussian tails, asymmetry) | ≤ 0.1 px per edge for E_step and E_pk; up to 0.3 px for E_out and E_in | [G] | T7 with Lorentzian and asymmetric PSFs; common-mode shifts cancel |
| Dose growth at 15 kV | unknown; MEMS grew 15 % over many frames at 15 kV [P] | [P/G] | Fresh site M, 2 frames; T4 ≤ 0.3 % |
| Drift and charging | < 0.1 %; no charging on asic [P] | [P] | G6 shift < 1 px |
| Track-to-track variation | unknown | | median plus cluster rule |
| Edge convention (systematic) | 0-10 % between conventions (6 % on MEMS [P]) | [P] | T3 must bring the residual to ≤ 1 % |
| Band misidentification | catastrophic; layers differ in width [P] | [P] | G3a count from left, G3b neighbours, re-zero on conflict |
| Polarity inversion | catastrophic unless d ≈ 0.5 | geometry | T2 6/6 rule; BSE fallback; G9 duty |

The random sources combine (RSS) to about 0.4-0.7 %, inside tol/4. With a 1 % convention residual the total is about 1.2 % (q ≈ 0.7 if q is linear [G]). Only offline work (T3) reduces that residual.

## 5. Submit gates and fallbacks

| Gate | Pass condition | Repair (only before 200 s, ≤ 2 repairs) |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | 2nd round; if below 50 % after 2 rounds, continue with 4× dwell |
| G2 geometry | tilt, rot, srot readouts within 0.02 rad of 0, read after one frame | re-set once |
| G3a band count | 5 steps at 48 ± 4 µm; band 4 counted from the left; band 5 empty | Re-zero rot and srot, re-image the 300 µm frame (2 writes, 4 s). If the conflict persists, use the adjacent-to-empty signature, set confidence low, and continue. |
| G3b neighbours | M4 k_x peak; M3 k_y peak; right patch flat (or M4 orientation confirmed at 30 µm) | Repeat at 120 µm with `dwell=1.5e-6`. If it still fails, rely on G3a and flag. |
| G3c polarity | the 6/6 ETD rule decided, or BSE contrast ≥ 5σ | Take the BSE frame if not already taken; otherwise use the best rule and flag. |
| G4 sampling | w ≥ 40 px (30-40 px allowed with a flag), p ≥ 20 px, ≥ 5 complete tracks | Recompute hfw_m from the measured w; 3-frame L2b; re-measure, or add site M2 |
| G5 sharpness | deblurred-fit σ ≤ 0.1·w (px); fit residual ≤ 1.5× noise; S significance ≥ 10 | L2b at ±4 µm plus one stig retry |
| G6 stability | saturation < 1 %; F1/F2 brightness change < 5 %; shift < 1 px; widths agree within 0.5 %; `charging` off; both sites inside the window | Levels set, or a new site at x_c ± 0.8·hfw_m |
| G7 precision | SE ≤ 0.5 %; MAD/median ≤ 1.5 %; chosen-convention position SE ≤ 0.15 px per edge | Add site M2 and pool the tracks |
| G8 cross-check | comb p vs autocorrelation p within 0.2 %; closure within 0.5 %; F1 vs F2 within 0.5 %; strips agree (max-min ≤ 1 %); ETD vs BSE E_step within 0.67 % after the T3 offset, **only if F3 was taken** | no re-measure; submit and flag |
| G9 plausibility | 0.1 µm ≤ w ≤ 5 µm; 0.15 ≤ w/p ≤ 0.85; within 0.3-3× the T0 sandbox M4 range | re-check polarity; report s only if the validated rule says so |

**Policy**
- All gates pass: submit at once, at about 100-110 s.
- Otherwise repair the failing gate only.
- At 200 s, or after 2 repairs, or at 130 writes, submit from this ladder:
  1. Gated fine value, chosen convention.
  2. Fine value with G3a passed but G5, G7 or G8 failed, same convention.
  3. Coarse w0 from the 30 µm vertex frame, if w0 ≥ 15 px (w ≥ 0.44 µm). Use the T3 offset to the chosen convention.
  4. Median of the T0 sandbox M4 range. Almost certainly wrong, but it beats no answer.
- At 420 s, submit whatever rung is available.
- Confidence is a weighted fraction of gates: G3a ×3, G3c ×2, G8 ×2, the others ×1. It is calibrated on replays and never blocks the submit.

**Team hedge.** Pre-register T3's runner-up convention for a second operator. That operator runs only if the first reply was "value out of tolerance".

## 6. Offline validation

Corpus: sandbox replays of `apply_challenge_start(inst, "um-asic-m4-width")` on dev seeds 1, 2, 3, 4, 6, 7, with every frame and readout saved. Holdout seeds 5 and 10 are used once, at the end. The fake instrument is used for plumbing only, because its sizes are wrong [F].

- **T0 Prior.** Autos-based M4 width and pitch on each dev seed: after the sandbox autoFocus and autoStig, at hfw_m on a fresh site, all four conventions. This sets the G9 range and the references. It is not ground truth.
- **T1 Identity.**
  - Recognisers, the 300 µm count and the 120 µm neighbour check on all 6 seeds, at 15 kV ETD and from the 7.5 kV BSE start state.
  - Pass: 6/6 correct band, and M4 centre within 3 µm of the SAM label (world x 444-492 µm) via the measured view rule [P].
  - The periodicity and empty thresholds are tuned here, and confirmed on the holdout seeds.
  - Also inject rot = π and srot = π and check that the re-zero path recovers.
- **T2 Polarity.**
  - On each seed, with levels fixed as in step 3, record the plateaus of the pad, passivation, empty step and both stripe types at 15 kV ETD, 15 kV BSE and 5 kV BSE. The truth comes from the SAM geometry (pad = Al) and by eye.
  - Pass: the live rule is the first of P1, P2, P3 that is 6/6. Record whether BSE contrast is ≥ 5σ at all.
- **T3 Edge convention.**
  - Image the same tracks at 2.5, 8 and 15 kV ETD and at 5 and 15 kV BSE, each at hfw_m and 2·hfw_m.
  - Choose the deblurred convention with the smallest spread (the geometric edge). If a rim is constant in px rather than µm, it is blur.
  - Optional: tilt 0.4 rad with rot = π/2, where the top width should scale as cos(tilt).
  - Pass: spread ≤ 1 % on 6/6 seeds. Record the offsets between conventions, and to BSE E_step.
- **T3b Defocus invariance (new).**
  - At one site, step focus so that σ = 1, 2, 3, 4.8 px.
  - Pass: the deblurred chosen-convention width varies by ≤ 0.5 % over that range on 6/6 seeds.
  - Also log the blurred half-max width to confirm the roughly 5 % per px slope that justifies the deblur.
- **T4 Dose.** 8 frames on one spot at 15 kV and hfw_m. Pass: ≤ 0.3 % change over the first 2 frames. Otherwise switch per section 2.2.
- **T5 Scale.**
  - Stage-shift test of 10 µm at hfw 30 µm: pixel within 0.3 %.
  - Pitch at 30 µm vs at hfw_m within 0.3 %.
  - BSE detector switch shifts the image by < 0.5 px.
- **T6 Focus.**
  - Pad L1 vs autoFocus at the window, and the pad-to-window focus offset.
  - Pass: L2a always brackets; L2b lands within 5 µm of the σ minimum; our width is within 0.5 % of the autos width on 6/6 seeds.
  - Count how often the L2b extension rule fires.
- **T7 Estimator unit tests.**
  - Synthetic profiles: steps with rims of r = 0-3 px and A of both signs, σ = 0.7-6 px, Gaussian, Lorentzian-tailed and asymmetric PSFs, noise.
  - Pass:
    - E_step and E_pk bias < 0.05 px (Gaussian PSF) and < 0.1 px (others).
    - Correct degeneracy handling.
    - Harmonic, polarity and cluster rules correct.
- **T8 End-to-end replays** with fault injection (frozen meters, 503, `ReadTimeout`, a failure every 7th call).
  - Pass on 6/6 dev seeds:
    - within 1 % of the T0 reference;
    - all gates pass;
    - median time ≤ 120 s and maximum ≤ 200 s;
    - ≤ 90 writes;
    - zero touch alarms.
  - Then one untouched run each on holdout seeds 5 and 10.
- **T9 Time model.** Replace the 1.2 s per write+frame guess with replay timings and re-check the budget.

## 7. Open questions

All five review points are adopted. No disagreement is kept.

1. **Edge convention** among the deblurred E_step, E_pk, E_out and E_in. This is the dominant systematic error (T3, T3b).
2. **Polarity:** is there an ETD-only rule that is 6/6, and does BSE show any Al/oxide contrast at all? (T2)
3. **M4 width and pitch range,** which sets hfw_m (T0).
4. **Field rule:** this strategy reads the canonical "hfw = 1024·m/48" as m = the coarse track width w0, giving 48 px per track. Confirm with the orchestrator.
5. **Pad-to-window focus offset,** and whether L2a's ±100 µm always brackets the best focus (T6).
6. **Window height:** whether it fits D + view heights (up to 48 µm) in y. If not, offset the sites in x within the band, or measure on site F with frames taken before L2b and flag.
7. **Dose growth on the asic at 15 kV** (T4).
8. **Unequal tracks** within the band (wide power rails, end tracks), and whether "an M4 track" then means the typical one.
9. **Tracks at 120 µm:** do they alias (orientation still usable) or wash out (defer to 30 µm)? (T1)
10. **Writes:** does a multi-control set count as one write? What are the true seconds per write+frame? Does lowering tilt from 0.47 rad to 0 ever raise `touchAlarm`?
11. **q linearity** between tolerance and exact; this affects only the tol/4 design target.
