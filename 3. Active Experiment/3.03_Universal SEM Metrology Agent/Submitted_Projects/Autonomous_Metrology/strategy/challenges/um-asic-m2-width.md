# um-asic-m2-width: width of one M2 metal track (2nd step of the stepped passivation window), in metres

Evidence tags follow the playbook:
- **[P]** measured live in the previous sandbox logs;
- **[F]** seen only on the fake instrument;
- **[G]** a guess, to be checked offline before the scored run.

This document is the shared **band-N procedure** for `um-asic-m1-width`, `-m2-width`, `-m3-width` and `-m4-width`, written out for N = 2. Only the parameter table in section 2 changes for other values of N. It incorporates the review changes:
- a 300 µm five-step frame before the 120 µm check;
- a target of 48 px on min(track, space), with a 20 px floor;
- a 30 µm field ceiling;
- deblurred edge positions from the shared fit;
- a conditional BSE frame;
- a two-ended step count before the map-index fallback.

## 1. What is measured

**Measurand.** The lateral width of one metal track in the M2 step of the passivation window, seen from above. It is the distance across the track, perpendicular to its length, between its two metal/dielectric boundaries.
- At srot = 0 and rot = 0, M2 tracks run up and down [P], so the width is a distance along image x.
- Reported value: the median over all whole tracks in the measurement view, in metres.

**Edge convention.** All positions come from the **deblurred sharp model** of the shared edge fit (section 3). Half-maximum points of the blurred profile are never used, because they carry the blur.

For each edge the fit reports four deblurred positions:

| Position | Meaning |
|---|---|
| E_step | the material step between the track plateau and the space plateau |
| E_pk | the centre of the edge rim |
| E_out | the outer boundary of the rim |
| E_in | the inner boundary of the rim |

- Default convention: **E_out** for a raised feature [G]. It is the playbook default and reproduced the autos-based MEMS widths within 0.3-0.9 % [P], but it shares any bias of that rule.
- If the fit rejects the rim term (flush track, pure material contrast, or BSE), all four positions collapse to E_step.
- The final choice is fixed by offline test T3 before going live. All four widths are logged on every run, so a second operator can switch convention without new code.
- Whether the tracks are raised or flush is unknown [G]. This matters because a rim-based convention changed MEMS widths by about 6 % [P], more than this 4 % tolerance.

**Expected range: 0.2-1.0 µm [G].**
- "At challenge zoom a track is a few pixels wide" [P]. Challenge fields are 88-170 µm wide, i.e. 86-166 nm per pixel. Reading "a few" as 2-6 px gives 0.17-1.0 µm.
- The orchestrator's brief guesses that lower layers are finest [G], which puts M2 toward the low end.
- Track sizes differ by seed and layer [P]. The range is therefore only a prior, never an answer unless everything else fails.
- Plausibility window (gate G9): 0.06-3 µm, and the width must be less than the track pitch.

**Tolerance.** 4 % relative: 8 nm at 0.2 µm, 20 nm at 0.5 µm, 40 nm at 1.0 µm. Design target: total error ≤ 1 % (tol/4).

**Geometry prior [P].**
- The window is a staircase of five equal 48 µm steps, left to right: M1, M2, M3, M4, empty. Total width 240 µm.
- It sat in the same place on 6 sandbox seeds. That position is a sanity check only, never a coordinate.
- The M2 step is 48 µm wide, centred 72 µm right of the window's left edge.
- Its neighbours are M1 on the left and M3 on the right. Both have sideways tracks [P].

## 2. Instrument plan

**Band-N parameters** (the only part that differs between N values):

| N | Track direction at srot 0 [P] | srot for focus and measurement | Count from left / from right (300 µm frame) | Orientation signature: left / this / right | Centre from window left edge |
|---|---|---|---|---|---|
| 1 | sideways | +π/2 (after the identity check) | 1 / 5 | outside / H / V | 24 µm |
| **2** | **up-down** | **0** | **2 / 4** | **H / V / H** | **72 µm** |
| 3 | sideways | +π/2 (after the identity check) | 3 / 3 | V / H / V | 120 µm |
| 4 | up-down | 0 | 4 / 2 | H / V / empty | 168 µm |

H means horizontal tracks (image energy along ky). V means vertical tracks (energy along kx).

For N = 2 this gives three simplifications:
- No scan rotation is needed, so "left" stays left.
- The row-split sharpness score S sees the tracks directly.
- The tilt squash (squash_y) never touches the measured x axis.

**Common settings.** 15 kV, ETD, spot 5 (unchanged), tilt 0, rot 0, srot 0. `wd` is never touched. `touchAlarm` is read after every stage move.

| # | Step | Field (hfw / mag / pixel) | res, dwell | Writes | Time |
|---|---|---|---|---|---|
| 0 | **Normalise.** Read schema, vacuum, beam, wd, wdMin, frameTime. One set: tilt 0, rot 0, srot 0, bsX 0, bsY 0, hv 15000, detector etd, res 512x384, dwell 6e-7, mag 100. HTTP timeout about 10 s; retry reads and idempotent sets ×3, including read timeouts [P]. | 1.27 mm / 100 / 1.24 µm | 512x384, 6e-7 | 1-3 | 5 s |
| 1 | **Column.** Gun: parabola on log(transmission), 1-2 rounds. Aperture and stigmator centre: trilateration, one frame wait before every meter read [P]. Gate G1. | as step 0 | as step 0 | 17-25 [P] | 20-30 s |
| 2 | **Map and recognise.** Two frames at stage (0, ±0.3 mm) [G]. Run the bond-pad recogniser and the metal-window recogniser: cutoffs 35/25/15 % [P], thin outlines removed first [P]. Window width W must be 240 µm ± 5 %. If saturation > 1 % or the mean is outside 20-80 %, apply one proportional brightness correction. | 1.27 mm | 512x384, 6e-7 | 2-3 | 8 s |
| 3 | **L1 coarse focus on the bond pad** (section 3, deviation 1). Move to the pad at the 120 µm view. Centre the search on stage.wd [G]. 5 frames over ±300 µm, then 3 + 3; the vertex uses every reading [P]. | 120 µm / 1058 / 117 nm | 512x384, 6e-7 | 12-13 | 12 s |
| 4 | **Five-step frame.** Move to the window centre from the map. Count steps from both ends (section 3). Output: window edges, step boundaries, band-2 centre x and the window's vertical extent. | 300 µm / 423 / 293 nm | 1024x768, 1e-6 (≈0.8 s) | 2 | 4 s |
| 5 | **Band approach and identity.** Move to the band-2 centre from step 4, vertically mid-window. One frame. Run the orientation signature, estimate pitch p0 and width w0, re-centre in x to ±1 µm (1 write). | 120 µm / 1058 / 117 nm | 1024x768, 1e-6 | 3 | 5 s |
| 6 | **Sacrificial site S.** Place it at band centre x − 12 µm (so the M1/M2 step boundary sits 12 µm left of frame centre) and y0 + 20 µm (or +0.3·H_band if H_band < 80 µm). **L1.5 mid focus:** 5 frames over ±60 µm, then 3 frames at ±10 µm, plus 2 more if the vertex falls at the end of the sweep. Focus metric in section 3. **Stigmator:** stigX and stigY at ±0.15, parabola on 1/S, skip a knob with a flat response, set the best value, 2 refocus frames. Brightness check (0-1 write). | 30 µm / 4233 / 29.3 nm | 512x384, 6e-7 | 15-18 | 13 s |
| 7 | **L2 fine focus at hfw_meas**, still at S, on the tracks. Frames at Δf = −8, −3, +3, +8 µm about L1.5. Fit σ² (global σ from the shared edge fit) to a parabola in focus and set the vertex. One check frame for G5. If hfw_meas ≥ 24 µm, L1.5 already ran at this field, so use only 2 frames at ±3 µm. | hfw_meas | 512x384, 6e-7; 1024x768 if min(w, p − w) < 12 native px | 4-6 | 6 s |
| 8 | **Measurement site M**: band centre x, y0 − 20 µm, never imaged at fine zoom. Move, set res 1024x768 and dwell 2e-6, then take **two independent ETD frames**. **BSE frame only if the polarity rule calls for it** (section 3; +1 write, +2.5 s). | hfw_meas | 1024x768, 2e-6 (≈1.6 s) | 2-3 | 6-9 s |
| 9 | Compute, gates, **submit** (orchestrator only). | | | 1 | 1 s |
| | **Nominal total** | | | **≈ 61-77** | **≈ 80-100 s** |

**Choosing hfw_meas** (canonical rule; polarity-independent because it uses the smaller of track and space). Let m = min(w0, p0 − w0).

1. hfw_meas = clamp(1024·m / 48, 8 µm, 30 µm), aiming for 48 px on the smaller feature.
2. The 8 µm floor is a depth-of-field and time limit. Below 375 nm, m therefore gets 20-48 px.
3. If m would still be below 20 px at 8 µm (m < 156 nm), set hfw_meas = max(1024·m / 20, 5 µm). This keeps the **20 px floor**.
4. Clamp to the schema's maximum mag.
5. The 30 µm ceiling keeps the frame 9 µm inside the step boundaries at ±24 µm. Those boundaries are parallel vertical edges and must stay out of the profile.

| w0 (p0 = 2·w0) | hfw_meas | mag | pixel | m in px | Tracks in view |
|---|---|---|---|---|---|
| 1.4 µm | 30 µm (cap) | 4230 | 29.3 nm | 48 | 11 |
| 1.0 µm | 21.3 µm | 5960 | 20.8 nm | 48 | 11 |
| 0.5 µm | 10.7 µm | 11900 | 10.4 nm | 48 | 11 |
| 0.3 µm | 8.0 µm (floor) | 15900 | 7.8 nm | 38 | 13 |
| 0.2 µm | 8.0 µm | 15900 | 7.8 nm | 26 | 20 |
| 0.12 µm | 6.1 µm | 20700 | 6.0 nm | 20 | 25 |

**If p0 is not resolved at 117 nm** (no spectral peak with SNR ≥ 5 inside band 2):
- Take one 1024x768 frame at site S (29 nm pixel, resolves p ≥ 0.12 µm) and measure p0 and w0 there.
- That frame also stands in for the 120 µm orientation signature (G3 ladder).

**Time and writes.**
- Nominal ≈ 90 s and ≈ 70 writes. Realistic with server latency: 110-150 s [G]. Align + locate alone took 47-98 s in the lessons [P].
- Tier B deadlines:

| Deadline | Time | Action |
|---|---|---|
| Target submit | ≤ 120 s | |
| Soft | 200 s | stop repairing |
| Hard | 420 s | submit best estimate |
| Absolute | 540 s | |

- Optional repairs stop at 130 writes. Never exceed 175 writes before submit.
- At most 2 repairs, each ≤ 15 s and ≤ 10 writes.

**Dose rule.**
- All focus and stigmator frames are taken at S. The measurement frames are taken at M, 40 µm away along the same tracks.
- Dose per area scales as 1/hfw², so a 30 µm mid frame deposits about 1/9 the per-area dose of a 10 µm frame.
- Asic dose behaviour at 15 kV is untested, and MEMS fingers grew at 15 kV [P]. Hence only 2-3 frames are taken at M.

## 3. Measurement algorithm

**Deviations from the playbook** (all adopted into the canonical band-N procedure)

1. **L1 runs on the bond pad, not on the band.**
   - Coarse focus on the M2 band ended 180-780 µm from autoFocus [P]. On the pad it ended 17-21 µm away (asic seed 2) [P].
   - At tilt 0 on a flat chip, pad-to-window focus transfer should fall well inside the ±60 µm L1.5 span [G, test T5].
   - Fallback when no pad is recognised: S on the M1/M2 step-boundary strip (see the focus metric below).
2. **Minimum width is 20 px, not the playbook's 40 px**, when 48 px would need hfw < 8 µm.
   - The shared fit models the blur explicitly. The profile averages about 730 rows perpendicular to the width.
   - Random edge error is about 0.05-0.1 px per edge [G]: 0.35-0.7 % per track at 20 px, about 0.3 % after the median over ≥ 6 tracks and 2 frames.
   - Reaching 48 px at w = 0.2 µm would need a 4 nm pixel and about 0.4 µm depth of field. A blurred frame is the larger risk there.
   - Hard floor: 12 px, with a low-confidence flag below 20 px.
3. **Extra 300 µm five-step frame** (2 writes, about 4 s, about 0.8 % of score). It gives an identity check counted from both window ends before the 120 µm signature. A one-band slip is a total loss, so this is worth more than its cost.
4. **Field ceiling 30 µm**, tighter than the playbook's 12-20·d rule for large tracks, to keep step boundaries out of the profile.
5. **L1.5 at 30 µm is mandatory.** Even the pad L1 residual (≥ 20 µm) blurs a 10 µm view by about 0.2 µm [G: blur ≈ 0.01 × defocus], which is more than the track width.
6. **BSE is conditional**, not taken on every run (polarity, below).

Everything else follows the playbook's oriented-profile metrology (OPM).

**Identity: five-step frame (step 4, 300 µm, 293 nm pixel)**

1. Restrict to the window rows found on the map, minus 10 % margins. Compute:
   - M(x), the column mean of raw intensity;
   - T(x), the column mean of squared Laplacian-of-Gaussian response (σ = 1 px), a texture-energy measure;
   - if tracks are resolved, the orientation index O(x) in 14 px strips (as at 120 µm, below).
2. Boundary candidates: peaks of |dM/dx| and |dT/dx| after Gaussian smoothing (σ = 2 px), each required to be ≥ 3× the median off-peak level.
3. **Left count.** Start at the window's left outer edge. Walk right through candidates spaced 48 ± 5 µm. Segment 2 is between the 1st and 2nd internal boundary.
4. **Right count.** Start at the right outer edge. Walk left. Segment 4 from the right is between the 3rd and 4th internal boundary counted from the right.
5. **Empty-step anchor.** The rightmost segment must have T < 0.3 × the median T of the other four.
6. **Pass:** both counts give the same segment (centres within 6 µm), the empty-step anchor holds, and the segment width is 48 ± 5 µm.
7. **Single-ended pass** (medium confidence): one end is ambiguous, for example the chip outline merges with the left edge. Accept the other count only if it is anchored at the empty step, or if spacing is 48 ± 5 µm along all counted boundaries.

**Identity: 120 µm orientation signature (step 5, 117 nm pixel)**

1. Split the frame into 34 px (4 µm) vertical strips, overlapping by half.
2. For each strip, take the FFT of the Hann-windowed strip, keeping 1/(8 µm) < |k| < 0.45 cycles/px.
   - Ex = energy within ±20° of kx; Ey = the same about ky.
   - O = (Ex − Ey)/(Ex + Ey).
3. Smooth O over 3 strips. Zero crossings mark the band boundaries.
4. **Pass:**
   - centre segment O ≥ +0.3;
   - both neighbours O ≤ −0.3 (or a contrast O_centre − O_neighbour ≥ 0.4, in case buried M1 shows through at 15 kV [G]);
   - centre width 48 ± 4 µm;
   - centre within ±6 µm of the band-2 centre from step 4.
5. The signature H / V / H is unique to band 2; band 4 shows H / V / empty.

**Focus metric that does not alias**

- **L1 (pad).** Row-split S on 2×-decimated native pixels [P].
- **L1.5 (30 µm, 58.6 nm native pixel at 512x384).**
  - If p0 ≥ 6 native px: S on the tracks, band-passed around the fundamental 1/p0 (0.7-1.4×).
  - Otherwise: S restricted to a ±20 px strip around the M1/M2 step boundary, a coarse vertical edge that cannot alias.
  - Compute both and log both; the rule above decides which one sets the vertex.
- **L2 (hfw_meas).** The global blur σ from the shared edge fit on the tracks themselves, which are ≥ 20 px wide. A model fit to the actual profile cannot be fooled by moiré the way an energy score can.

**Profile (per frame, native 1024x768)**

1. Convert to float. Keep rows 16-751.
2. Estimate the track angle θ:
   - shear row r by tan θ·(r − 384) px, using linear interpolation;
   - maximise the variance of the row-mean profile over θ ∈ [−3°, +3°] in 0.25° steps;
   - refine with a parabola to 0.02°.
3. Keep the sheared mean P(x) and 8 row-block profiles (about 92 rows each) for the error estimate and drift checks.
4. Use only columns 102-921 (the central 80 %), to guard against scan non-linearity [G].

**Period**

1. Hann-windowed FFT of P, zero-padded 8×.
2. Anti-harmonic rule: take the longest candidate whose harmonics 2 and 3 are present, so an ETD double rim cannot report p/2.
3. Refine with an autocorrelation parabola, then a least-squares comb fit x_k = x0 + k·p on the track centres (E_pk midpoints).

**Shared edge fit (deblurred)**

1. **Initial edges.** Take derivative-of-Gaussian extrema (σ_d = max(1 px, 0.08·p_px)), alternating rising and falling, at least 0.15·p apart. Pair them into intervals and assign the track type by polarity (below).
2. **Sharp model per track k:**
   s(x) = B + b·x + A·1[xL_k ≤ x ≤ xR_k] + R·(1[|x − cL_k| ≤ r/2] + 1[|x − cR_k| ≤ r/2])
3. **Observed model:** I = s ⊗ N(0, σ²). This is analytic, using differences of Φ.
4. **Joint fit per frame** over all whole tracks in the central 80 %, by Levenberg-Marquardt on the raw profile.
   - Global parameters: B, b, A, R, r, σ.
   - Per-track parameters: xL, xR, cL, cR.
   - Sharing σ and r across 6-25 tracks is what makes them identifiable.
5. Keep the rim term only if it lowers AIC by ≥ 10. Otherwise R = 0 and all positions equal E_step.
6. **Deblurred positions:** E_step = xL, xR; E_pk = cL, cR; E_out = cL − r/2, cR + r/2; E_in = cL + r/2, cR − r/2.
7. Record σ and the covariance matrix. Width standard errors per convention come from the covariance, including the r-uncertainty for E_out.
8. The raw half-maximum width is computed **only as a diagnostic**. With a rim it is biased outward by about 2.35σ (section 4).

**Polarity (which interval is metal)**

1. **Offline (T4)** fixes an ETD rule at 15 kV, for example "brighter plateau is metal" or "metal is the side where the rim sits", that holds on 6/6 dev seeds.
2. **Live ETD indicator:** plateau contrast C = (I_track − I_space)/(I_track + I_space) under the rule.
3. **Take the BSE frame at M** (detector bse, 1 write) **only if** at least one of these holds:
   - T4 produced no 6/6 rule;
   - |C| < 0.05 live;
   - the ETD rule and the rim side disagree;
   - the merged-track check flags a polarity flip.

   In every case polarity must also matter, i.e. |w − (p − w)|/w ≥ 2 %.
4. When BSE is taken: register it to ETD by profile cross-correlation (a detector switch may shift the image [G]). The brighter BSE plateau is metal [G: Z contrast]. This applies only if the BSE plateau contrast is ≥ 5 %; otherwise keep the ETD rule with low confidence.

**Number**

1. Per frame: w_px = median over whole tracks of (right − left) for the chosen convention.
2. Discard a track whose width is outside median ± 25 %. If more than 20 % are discarded, the merged-track gate fails.
3. Per-frame standard error = 1.4826·MAD/√n. Check it against the row-block spread and the fit covariance; take the largest.
4. width_px = mean of the two ETD frames, if they agree (G6).
5. Convert: width_m = width_px · pixel · cos θ.
   - `pixel` is read one frame after the last mag change, cross-checked against hfw/1024 and 0.127/mag. Log a mismatch above 0.1 %; the readout wins.
   - cos θ corrects for track skew.
   - No tilt correction: tilt = 0 is verified by G2, and tilt only squashes y [P].
   - Square pixels are assumed [G, test T6].
6. Assert 6e-8 < width_m < 3e-6 and width_m < p_m before submit.

## 4. Error budget

Worked example: w = 0.5 µm at 10.4 nm/px (48 px). Tolerance 20 nm = 1.9 px.

| Source | Estimate | Control |
|---|---|---|
| Pixel scale (readout vs true) | 0.1-0.3 % [G] | T6 |
| Random edge fit, median of ≥ 6 tracks, 2 frames | 0.2-0.4 % (≈ 0.6-0.8 % at 20-26 px) [G] | G7 |
| **Raw half-max E_out** (not used) | biased +2.35σ/w: at σ = 3 px, +15 % at 48 px, +18 % at 40 px, +27 % at 26 px | replaced by deblurred positions |
| Deblurred-model residual: non-Gaussian PSF tails, rim-shape mismatch | ≤ 0.5-1 % at σ ≤ w/8 [G] | G5, T2b defocus series |
| Rim width r poorly determined (E_out only) | δw = δr; becomes large if r < σ | fit SE gate in G7; zoom repair |
| Residual skew after shear | < 0.01 % | angle fit |
| Scan non-linearity (central 80 %) | ≤ 0.5 % [G] | T6 |
| Dose growth over 2 fresh-site frames | 0-1 % [G]; MEMS +15 % after many frames at 15 kV [P] | fresh site, G6, T7 |
| Charging | none seen on asic [P]; < 0.2 % | G6 |
| Pixel anisotropy | ≤ 0.3 % [G] | T6 |
| **Root sum of squares of the controllable terms** | **≈ 1.0-1.4 %** | target tol/4 = 1 %, limit 4 % |
| Edge convention (E_out vs E_step vs E_pk) | 0-6 %; about 6 % on MEMS [P, analogous] | T3: the dominant open risk |
| Wrong polarity | catastrophic: \|p − 2w\|/w | polarity rule, conditional BSE |
| Band slip (M1 or M3 measured) | catastrophic: widths differ by layer [P] | two-ended count plus signature (G3) |
| Merged or unresolved tracks | catastrophic: +52 % seen [F] | G4, merged-track gate |
| True track-to-track variation | unknown | median, CV gate |

## 5. Submit gates and fallbacks

Repairs are allowed only before the 200 s soft deadline, with at most 2 repairs in total.

| Gate | Pass condition (N = 2) | If it fails |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | Second round. If the gun is still < 50 %: continue with dwell ×4 |
| G2 geometry | tilt, rot, srot readouts (after one frame) within 0.02 rad of 0 | Re-set once (1 write) |
| G3 identity | five-step two-ended count agrees on segment 2 **and** 120 µm signature H / V / H **and** width 48 ± 4 µm | Ladder below |
| G4 sampling | min(w, p − w) ≥ 20 px (12-20 px flagged); ≥ 6 whole tracks in the central 80 %; p ≥ 8 px | hfw × 0.6 (not below 5 µm), repeat L2 on fresh S (5 writes) |
| Merged-track check | width CV ≤ 8 %; ≤ 20 % discarded; track count = span/p ± 1; 0.1 ≤ w/p ≤ 0.9; FFT period = median centre spacing within 2 % | Widths cluster near p or 2× the median: suspect polarity, take the BSE frame. Otherwise under-resolved: hfw × 0.6, re-measure |
| G5 sharpness | global σ ≤ min(3 px, w_px/8); S significance ≥ 10 | One more L2 at half span (4 writes). Still failing: stigmator probe at hfw_meas (4 writes) |
| G6 stability | saturation < 1 %; brightness change < 5 %; image shift < 1 px; the two frame widths agree within 1 % | Fresh site M′ = M − (hfw + 2 µm) in y, 1 frame. A monotone trend means using the first frame of each fresh site |
| G7 precision | standard error ≤ 1 %, including the fit-covariance SE of the chosen convention (for E_out this includes δr) | Add 1 fresh-site frame. If δr dominates: hfw × 0.7 (not below 8 µm) to resolve the rim |
| G8 cross-check | comb-fit period vs FFT period within 0.5 %. If no rim term was kept: model E_step width vs raw half-max width within 1 % (unbiased for a pure blurred step). If BSE was taken: BSE vs ETD width within 1.3 % for the chosen convention | No repair: log and lower confidence |
| G9 plausibility | 0.06 µm ≤ w ≤ 3 µm and w < p | Harmonic or unit slip: recompute from the next period candidate |

**G3 fallback ladder** (in order):
1. Five-step count and signature both pass: accept.
2. Signature unresolved or contradictory, but the two-ended 300 µm count passes: accept the counted segment and move to it if needed. Medium-high confidence.
3. Counts from the two ends disagree: re-take the 300 µm frame at dwell 3e-6, with one proportional contrast adjustment (2 writes), and recount from both ends. Then take 40 µm views (39 nm pixel) at −48, 0 and +48 µm (3 writes) and apply the signature to each.
4. Single-ended count anchored at the empty step: accept, medium confidence.
5. **Last rung only:** map index (window_left + 1.5·W/5), low confidence.

**Submit policy.**
- All gates pass: submit at once.
- Otherwise, at the soft deadline, after 2 repairs, or after 130 writes, submit the first available value from this ladder:
  1. Gated fine value.
  2. Ungated fine deblurred value.
  3. Deblurred width from the 30 µm frame at S, if ≥ 8 px there.
  4. Width from the 120 µm frame, if p0 was resolved.
  5. 0.5 × p0.
  6. 0.5 µm (prior median).
- Always submit a value: a wrong answer and no answer both score 0.
- Never auto-retry `submit`. On a timeout, read the run status first.

## 6. Offline validation

**Basis.**
- There is no ground truth for track widths: the asic geometry labels whole bands [P].
- All tests run on sandbox replays of `apply_challenge_start(inst, "um-asic-m2-width")` on dev seeds 1, 2, 3, 4, 6 and 7, with every frame and readout saved.
- The fake instrument is not used for widths [F].

| Test | What | Pass |
|---|---|---|
| T1 identity | Five-step two-ended count and signature on 6 seeds from the start state. Also centre deliberately on bands 1, 3 and 4 to test rejection. Also blank one window end in software to test the single-ended path | 6/6 correct; 0 false accepts; single-ended path still correct |
| T2 reference | After sandbox autoFocus and autoStig, measure w at fields giving 20, 30 and 48 px, on fresh sites | Spread of the chosen convention ≤ 1 % |
| T2b deblur | Deliberate defocus series giving σ = 1, 2, 3, 4 px on fresh sites | Deblurred width constant within 1 %; raw half-max E_out width grows ≈ 2.35Δσ (confirms the model) |
| T3 convention | kV and detector invariance: 2.5, 5, 8, 15 kV ETD and 5, 15 kV BSE on the same tracks. Two magnifications (rim r constant in µm means physical). Optional: rot = π/2, tilt 0.3 rad, top width ∝ cos(tilt) | Adopt the convention varying ≤ 1.5 %. If none does, escalate to the team before going live |
| T4 polarity | ETD 15 kV vs BSE: which interval is metal; does buried M1 show through; image shift on detector switch | An ETD rule holding on 6/6 seeds (makes BSE conditional) |
| T5 focus | Pad L1 vs band autoFocus; residual after L1.5 and after L2; width vs Δf = ±2 µm | L1 within 60 µm; L2 within 1 µm; width change ≤ 1 % |
| T6 scale | 20 µm stage-shift cross-correlation; isotropy at srot 0 and 90° on the pad; column non-linearity | Pixel readout within 0.3 %; anisotropy ≤ 0.3 % |
| T7 dose | 10 frames at hfw_meas on one spot, 15 kV ETD | Width drift ≤ 0.5 % over the first 2 frames |
| T8 detector A/B | Full pipeline at 15 kV ETD vs 5 kV BSE | Keep 15 kV ETD unless 5 kV BSE wins on G5 and T3 at equal time |
| T9 dry runs | Full state machine from the start state, timed, writes counted, BSE trigger rate logged | ≤ 150 s, ≤ 100 writes, all gates pass |

**Go-live gate.**
1. 6/6 dev seeds within 2 % (tol/2) of the T2 reference using the adopted convention.
2. T2b passes and T9 is met.
3. Then one untouched check on holdout seeds 5 and 10. No parameter changes after it.
4. The scored run needs team agreement, `--live --i-mean-it` and both prompts.

## 7. Open questions

**Review points.** All four are adopted; there is no disagreement.
- The 8 µm floor is kept together with the 48 px target. For 156 nm < m < 375 nm this gives 20-48 px, which is consistent with the kept 20 px floor.
- At hfw_meas = 30 µm, L2 shrinks to 2 frames because L1.5 already ran at that field.

**Still to settle in the sandbox:**
- **Edge convention** of the organisers: E_out, E_step or E_pk (T3). Are the tracks raised or flush?
- **Rim identifiability.** Is r resolved (r > σ) at the planned fields, or does E_out need a smaller hfw (T2b/T3)?
- **Actual M2 width and pitch** on dev seeds. If w < 0.12 µm, does the schema's maximum mag reach 20 px?
- **ETD polarity** at 15 kV, and whether buried M1 shows through the M2 band (T4). This decides how often BSE triggers.
- **Five-step frame contrast at 300 µm.** Are all four internal boundaries visible at 15 kV ETD? Is the empty step reliably low in texture?
- **Why L1 on M2 ended 180-780 µm from autoFocus** [P]. Does pad-to-window focus transfer stay within 60 µm (T5)?
- **Window height H_band.** Is there room for S and M 40 µm apart along the tracks? Do tracks run the full height?
- **Dose growth** at 15 kV on asic (T7).
- **Image shift** after an hv change (up to 3 µm seen on photonic [P]) and after a detector switch.
- **Write accounting.** Is a multi-control set one write? Is `fastMove` available?
- **A 15 kV map at mag 100** has never been run live [G]. Do the recognisers still find the pad and the window?
- **Spot size.** Would spot 3 cut σ by ≥ 20 % without shifting the image [G]?
- **Linearity of q** between exact and tolerance [G]. It sets the time-versus-accuracy trade.
