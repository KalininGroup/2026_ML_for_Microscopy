# um-pic-spiral-pitch: radial centre-to-centre spacing of adjacent turns of the buried double-spiral waveguide

## 1. What is measured

Evidence tags follow the playbook: **[P]** was measured live in the previous sandbox logs, **[F]** was seen on the fake instrument only, **[G]** is a guess to be checked offline.

**Measurand.** The spacing between the centrelines of two radially neighbouring waveguide lines of the buried SiN spiral, taken along the local radius. The answer is reported in metres.

- **Edge convention does not matter.** The quantity is a centre-to-centre spacing, so any common edge bias cancels. Each line's centre is the sub-pixel ridge of its profile. The E_out/E_pk/E_in risk of the width challenges does not apply here.
- **Radial versus normal spacing.** The radial spacing is converted to the local normal by multiplying by cos ψ, where ψ = atan(P/(2πr)) is the spiral's pitch angle. ψ is below 1°, so the correction is at most 1.5·10⁻⁴.

**Which spacing (the factor-2 decision).** The sandbox spiral has two interleaved arms around the heater centre [P, Varrun's photonic geometry, seeds 1-4, 6, 7]. Going outward along a radius, the lines alternate arm A, arm B, arm A.

- **Primary answer: s, the nearest-neighbour line spacing.** For a uniform interleave, s = P/2, where P is the per-arm pitch. The reasons are below; all are [G] because no ground truth exists.
  1. The brief says "the buried spiral waveguide", in the singular. A two-arm spiral is one waveguide: it goes in on one arm and out on the other through a central S-bend. The turn radially next to a given turn is the other arm's segment.
  2. These briefs say so explicitly when a neighbour must be skipped. mems-pitch says "Skip the fixed finger between them"; this brief does not.
  3. "Centre-to-centre spacing of adjacent turns" is the standard crosstalk spacing between neighbouring waveguides.
- **Pre-registered alternative: 2s, the per-arm pitch.** A second operator submits 2s only if three things hold: the primary run returns "value out of tolerance", all of its gates passed, and the organisers have not answered the definition question (section 6, D4).
- **One arm only.** If the arm test (section 3, step 2) finds one arm, the turn spacing is the measured spacing and there is no ambiguity. The factor-2 guard (section 3, step 6) must still pass, so that a missed arm is not mistaken for a one-arm spiral.
- **Interleave uniformity (one threshold, used everywhere): φ ∈ [0.45, 0.55].**
  - φ is the offset of the odd-index lines from the even-index lines, in units of P.
  - Outside that range the nearest-neighbour spacings alternate between φ·P and (1−φ)·P. With φ = 0.40 they alternate 0.8s and 1.2s.
  - In that case the agent still submits the mean spacing P/2. It equals the comb-fit slope whenever indices are assigned correctly, and section 3 handles φ outside (0.25, 0.75).
  - The result is flagged `interleave_nonuniform` and confidence is lowered.
  - The value is not changed: "the spacing of adjacent turns" of an alternating pattern has no other single value.

**Expected range: unknown. It is the first offline deliverable.**
- The previous attempt never measured the live spiral spacing.
- Sandbox geometry [P]: inner radius 60, 70 or 80 µm; 4 or 6 turns per arm, which gives 8 or 12 visible lines.
- The spiral was labelled in 15 kV images 240 µm wide (234 nm pixels). That suggests s ≳ 1.4 µm [G].
- The fake scene solved at mag 2000 [F] says nothing about the real value.
- Working guess: s = 1.5-6 µm [G]. Offline experiment D3 replaces it with `S_PRIOR_RANGE` and `S_PRIOR_MEDIAN` from dev seeds 1-4, 6, 7.

**Tolerance.** 2 % relative, which is 30-120 nm for s = 1.5-6 µm. Design target: total error ≤ 0.5 % (q ≈ 0.88, assuming q is linear in error [G]).

## 2. Instrument plan

**Measuring beam: 15 kV, ETD, spot 7** (the start spot).
- The spiral is clear at 15 kV but faint or invisible at 7 kV BSE, the start state [P].
- Labels exist only for images taken at ≥ 10 kV [P].
- The photonic canonical beam of 1.5 kV does not reach the buried layer [P].
- Charging stayed off at 100-240 µm views at 2.5-15 kV [P]. It was seen only at views of about 20 µm, and gate G6 covers that case.

**Locate beam: a config switch `SPIRAL_LOCATE_BEAM`, decided by offline experiment D2.**
- **Branch A (default only if D2 passes 6 of 6 seeds).** Map, focus and measure all at 15 kV ETD, with no hv change.
- **Branch B (default if D2 fails on any seed).**
  - Align the column and map at the start beam, 7 kV BSE. This is the only setting where the heater recogniser is proven [P].
  - At the approach, make one change to 15 kV ETD, followed by one gun round.
  - The image shift of up to 3 µm on an hv change [P] is 3 px at the 120 µm view and ≤ 1.2 % of a 250-500 µm coarse frame. It is harmless because the coarse frame re-detects the centre.
  - L1 runs after the hv change, not before it. Section 7 gives the reason.
- In both branches every frame used for the measurement is at 15 kV. hv never changes after L1.

| # | Step | Settings | Writes | Time |
|---|---|---|---|---|
| 0 | Schema, readouts | Read `vacuum`, `beam`, `wd`, `wdMin`, `touchAlarm`, `frameTime`; pump or switch the beam on if needed. HTTP timeout 10 s [G]; 3 retries on reads and idempotent sets, including ReadTimeout; honour `Retry-After`. Never auto-retry submit | 0 | 2 s |
| 1 | Normalise | tilt 0, rot 0, srot 0, bsX = bsY = 0, res 512x384, dwell 6e-7, mag 100. A: hv 15000, detector etd. B: hv 7000, detector bse (unchanged). Never touch `wd`; read `touchAlarm` after the change | 1 (up to 9 if each control counts as a write [G]) | 3 s |
| 2 | Gun `gtX, gtY, gsX, gsY` | ±δ probes, parabola on log transmission, up to 2 rounds; the start is 4 % [P recipe] | ≤ 12 | 10 s |
| 3 | Aperture `apX, apY`; stig centre `scX, scY` | 3 probes plus the start reading, trilaterate, verify. One-frame wait before every panel read (frozen meters) [P] | ≤ 12 | 12 s |
| 4 | Brightness and contrast | 1 frame; put the 0.5-99.5 percentiles at 5-95 % of range (linear model [G]) | 1 | 2 s |
| 5 | Map | mag 100 (hfw 1.27 mm, pixel 1.24 µm), 2 frames at stage (0, ±0.3 mm) [G]. Heater recogniser: patch of straight parallel lines [P at 7 kV BSE] | 2 | 6 s |
| 6 | Approach heater | Stage move to the heater bbox centre; mag 1058 (hfw 120 µm, pixel 117 nm) | 2 | 3 s |
| 6B | Branch B only: beam change | hv 15000, detector etd (same set as the mag change if multi-control sets are one write). Wait one frame, read `gunTransmission` (free). If below 90 %, run one gun round. Read `apMeta`/`scMeta` after a one-frame wait (free); run one trilateration round only if G1 fails (≤ 6 writes, 6 s, not in the planned total). Re-check contrast | 0-1 + 8 + 1 | 10 s |
| 7 | L1 coarse focus at 15 kV ETD | On heater edges, heater lines vertical in the image (srot = 0 or 90° from the map angle). Row-split sharpness S on native 512x384 rows. 5 frames over ±300 µm about `wd` [G], then 3 + 3; vertex from all readings [P] | 11 | 14 s |
| 8 | Coarse spiral frame | srot 0, hfw_c = clamp(1.4·max(bbox_w, bbox_h/0.75), 250, 500) µm, pixel 245-490 nm. res 1024x768, dwell 3e-6 (2.4 s), 2 frames. Outputs: centre, r_in, r_out, s0, line count, heater angle α_h and pitch h, arm test, s_coarse | 2 | 8 s |
| 9 | L2 fine focus | Branch chosen by offline experiment D1 (section 6). (a) or (b): at the spiral centre, where the inner disc r < r_in has heater lines but no spiral (a sacrificial site). mag for hfw_m (step 11), 512x384, dwell 6e-7, heater lines vertical. 5 frames over ±200 µm, then 3 over ±40 µm. (b) also adds the offset Δ in the last set. (c): spiral-contrast focus at a sacrificial site at θ = 45° from û (section 3, step 3) | (a) 9; (b) 9; (c) 10 | 11-13 s |
| 10 | North site | Stage move to centre + r_mid·û, where û is the heater-line direction in stage coordinates and r_mid = (r_in + r_out)/2. Then srot so û lies along image +x: heater lines horizontal, spiral turns vertical. res 1024x768, dwell 3e-6. Contrast check | 3 | 4 s |
| 11 | North frames | hfw_m = clamp(25·s0, 1.2·(r_out − r_in) + 4·s0, 45·s0), limited to 30-160 µm. 25·s0 gives 41 px per spacing (s0 = 3 µm → hfw 75 µm, mag 1693, pixel 73 nm). 2 frames | 0 | 6 s |
| 12 | South site | One stage move by −2·r_mid·û. srot unchanged: moves are commanded in the stage frame and do not depend on scan rotation. The radius now points along −x and turns stay vertical. 2 frames | 1 | 7 s |
| 13 | Compute, gates, submit | Orchestrator submits | 1 | 2 s |

**Budget.**
- Branch A: about 58 writes and about 90 s of steps. Submit at about 115 s including 20-30 s of request latency (decay factor 0.79).
- Branch B: about 67 writes and about 100 s; submit at about 125 s (0.78).
- Worst planned case (B, aperture re-round, L2 branch (c)): about 75 writes.
- One repair cycle is allowed: at most 40 s and 15 writes.
- Time limits: soft deadline 270 s (stop refining), hard deadline 420 s (submit the best estimate), absolute deadline 540 s.
- Write limits: stop optional work at 130 writes; never go past 175 before submit.

**Geometry of moves.**
- Every stage target is computed in stage coordinates from the coarse frame, taken at srot 0, tilt 0, rot 0, using `ΔstageX = −(u−512)·pixel` and `ΔstageY = −(v−384)·pixel`.
- Moves are executed at whatever srot is current.
- To predict where the spiral centre falls in a rotated measurement frame, the agent applies R(srot) from the measured view rule [P].
- The rotation centre of srot is checked offline (P4).

**Dose.**
- Focus frames land on the spiral-free inner disc, or on the 45° sacrificial site in branch (c).
- Each measurement site gets exactly 2 fresh frames.

**Astigmatism is not corrected.** Section 3 explains why.

## 3. Measurement algorithm

**Deviations from the playbook, and why.**
1. **hv.** 15 kV ETD for measurement, not the photonic 1.5 kV. The playbook's own exception for the spiral applies. Branch B keeps the proven 7 kV BSE locate beam.
2. **No stigmation step.**
   - Symmetric blur from residual astigmatism or defocus lowers ridge contrast but does not move line centres.
   - Residual stig shifts best focus by about 40 µm [P]. By the blur model that is about 0.4 µm of blur at a 100 µm view [G], below the target of s/4.
   - Skipping it saves about 15 s (3 % of the score) and 6-8 writes. Gate G5 catches the cases where blur does matter.
3. **No "longest period whose harmonics are present" rule (playbook 7.4).**
   - With two arms of slightly unequal contrast, that rule returns P = 2s.
   - The period here is a comb fit over every detected ridge at nearest-neighbour index.
   - The rule is replaced by the explicit factor-2 guard in step 6.
4. **Polar unwrap with shear instead of a full radial average.** A 360° average of an Archimedean spiral smears the profile by one arm pitch and the lines vanish.
5. **"≥ 8 periods" is relaxed** to ≥ 5 spacings per site and ≥ 10 over both sites, because a 4-turn spiral has only 7 spacings.

**Steps (orient → reduce to 1-D → estimate → convert and gate).**

1. **Coarse frame analysis** (step 8; native 1024x768, average of the 2 frames).
   - **Heater.** In the 2-D FFT, the angularly sharp peak (straight lines) gives α_h and the heater pitch h. The spiral shows up as a broad ring.
   - **Annulus.**
     - Apply an oriented band-pass around 1/s that rejects the ±10° wedge around α_h.
     - Smooth the local energy over 2·s0 and threshold it to get the annulus mask.
     - Least-squares circle fits to its inner and outer boundaries give the centre (cx, cy), r_in, r_out, and the circularity (x/y radius ratio, which also checks tilt and isotropy).
     - The centre must lie within 10 µm of the heater bbox centre [G].
   - **s0.** In ±8° sectors along ±û, the radius runs parallel to the heater lines, so the heater averages out. Take the profile's autocorrelation; s0 is the first strong peak, refined with a parabola.
   - **n_coarse.** Count the ridges between r_in and r_out.
2. **Arm test and s_coarse** (coarse frame).
   - Polar unwrap the annulus with Δr = 1 px and Δθ = 1 px/r_mid.
   - In 72 sectors of 5°, fit a sinusoid at 1/s0 to the radial profile and record its phase φ_θ. Skip sectors within 30° of the heater normal and interpolate across them.
   - The total unwrapped phase advance over 2π, in cycles, is P/s0, the number of arms. Accept [1.7, 2.3] as two arms and [0.85, 1.15] as one arm.
   - A centre error adds a once-per-turn modulation that integrates to zero.
   - s_coarse: de-shear the unwrap with slope P/(2π), average the usable sectors, then comb-fit as in step 5.
3. **L2 focus metric.** The branch is fixed by D1 before the build.
   - (a) No offset: heater S at the inner disc.
   - (b) Consistent offset Δ across seeds: heater S, then add Δ.
   - (c) No consistent offset: spiral contrast measured directly.
     - Metric: energy in the annular frequency band 1/s0 ± 20 %, excluding a ±15° wedge about the heater spectral direction.
     - Site: a sacrificial point at r_mid and θ = 45° from û. There the spiral turns cross the heater lines at about 45°, so the two spectra separate in angle even if h ≈ s.
     - Frames: 5 over ±200 µm, then 3 over ±40 µm; vertex from all readings.
4. **Measurement frames** (north and south, 2 frames each).
   - Cross-correlate the two frames: shift must be below 1 px. Then average them.
   - The predicted spiral centre lies about r_mid/pixel off-frame along −x (north) or +x (south).
5. **De-curve, de-shear, line centres, comb fit.**
   - **Unwrap.** Polar unwrap about the predicted centre over r ∈ [r_in − 2s0, r_out + 2s0] and θ ∈ ±15°, with Δr = 1 px and bilinear sampling of native pixels.
   - **Model fit.** Maximise the variance of the θ-averaged profile over:
     - d, the centre distance, within ±10 µm;
     - k, the shear, within ±P_max/(2π);
     - a straight-line alternative (plain 0.05° de-skew), in case the sides are straight [G]. The better model wins.
   - **Row weights** equal each row's power at 1/s0, so rows where heater metal occludes the spiral count less. Here the heater lines run along r, so they are constant in the profile and drop out.
   - **Profile.** High-pass it (subtract a Gaussian with σ = 2·s0), then apply a matched Gaussian filter with σ = half the line width, estimated from the width of the autocorrelation peak.
   - **Ridges.** Find the extrema in the window W = [r_in + s0, r_out], which excludes the inner S-bend. Keep those with SNR ≥ 4 and refine each with a 5-point parabola to get x_k.
   - **Polarity.** Use the extrema set (maxima or minima) with the lower comb residual.
   - **Comb fit.**
     - Assign indices i_k = round((x_k − x_0)/s0) and fit x_k = x0 + i_k·s by least squares; s_site is the slope.
     - This slope equals P/2 for any φ in (0.25, 0.75).
     - If the per-arm fits put φ outside (0.25, 0.75), fit the even and odd sets separately with pitch P and report P/2.
   - **Diagnostics.** Residual RMS; trend of local spacing against index; φ = (x_odd,0 − x_even,0)/P from separate even and odd fits with pitch P; three θ-bins of 10°, each comb-fitted.
6. **Factor-2 guard.** It has three parts, and all must pass.
   - **(i) Completeness.**
     - The comb fit uses every detected ridge in W; outlier rejection may drop at most one.
     - All consecutive index differences must be 1.
     - |n_used − n_exp| ≤ 1, where n_exp = (r_out − r_in − s0)/s + 1. r_in and r_out come from the coarse annulus fit, which does not use ridge detection.
     - This catches skipped ridges and gaps.
     - It cannot catch a uniformly invisible arm: then s_meas = 2s and n_exp shrinks by the same factor. Parts (ii) and (iii) cover that case.
   - **(ii) Half-period fold.**
     - Fold the de-curved profile, with all samples and no detection, at period s_meas over W.
     - A secondary peak at 0.5 ± 0.1 of the cell with amplitude ≥ 20 % of the main peak and ≥ 3σ means a weak arm was missed.
     - Then s = s_meas/2, and φ is read from the peak position.
   - **(iii) Arm consistency.** The arm test from step 2 must equal round(n_coarse/(turns implied)). In practice: two arms requires that n_used against the sandbox prior of 8-12 lines is not halved (4-6 lines while two arms are detected fails the guard).
   - **Repair on failure.**
     - Lower the ridge threshold to SNR ≥ 2 and refit.
     - If (ii) fires, take s from the fold-maximised period near s_meas/2, computed with all samples.
     - If one arm with no mid-peak is still the result, run the G5 visibility repair once. If nothing changes, submit s_meas flagged `one_arm`.
7. **Cross-check estimator.** Autocorrelation of the de-curved profile near s0, refined with a parabola.
   - If φ ∉ [0.45, 0.55], the A(s) peak is split, so A(P)/2 is used instead.
   - Report the ratio A(2s)/A(s).
8. **Convert.**
   - s_m = s_px · pixel · cos ψ.
   - `pixel` is the readout, taken one frame after the last mag change. It is cross-checked against hfw/1024 and 0.127/mag; a mismatch above 0.1 % is logged and the readout wins.
   - Final value: the mean of s_north and s_south when G8 passes.
   - Units guard: assert 1e-7 < s < 3e-5 m.

## 4. Error budget

| Source | Estimate | Basis |
|---|---|---|
| Pixel scale (readout vs true) | ≤ 0.3 % | [G]; stage-shift test P4 must show ≤ 0.3 % |
| Ridge-centre noise in the comb fit (n = 8-12, 0.1 px each, 41 px per spacing) | ≤ 0.05 % per site | σ_s ≈ 0.1·√(12/(n(n²−1))) px |
| Centre and curvature model (5 µm error at r = 100 µm) | ≤ 0.05 % | Second order in δ/r; the tangential part is absorbed by the shear |
| Pitch angle ψ | 0.015 %, corrected | Geometry |
| Residual tilt ≤ 0.02 rad (G2) | ≤ 0.02 % | 1 − cos; the uncorrected start tilt of 0.585 rad would give −17 % and is blocked by G2 |
| Scan non-linearity or drift along fast x | ≤ 0.3 % | [G]; measured in P4 |
| Symmetric blur, astigmatism, defocus, buried-layer focus offset | ≈ 0 for centroids | Lowers contrast only; visibility is gated by G5 and handled by the D1 branch |
| Interleave φ ≠ 0.5 | 0 for the reported mean | The comb slope is P/2 for φ ∈ (0.25, 0.75) |
| Real spacing variation across the radius | ≤ 0.3 % | [G]; trend diagnostic |
| Charging distortion | 0 when G6 passes, several % otherwise | Charging only at ~20 µm views [P] |
| hv-change image shift (branch B) | 0 | All measurement frames at 15 kV; hv never changes after L1 |
| **RSS** | **≈ 0.5 %** | Against 2 % tolerance, q ≈ 0.88 [G] |
| Definition s vs 2s | 100 % | Dominant risk; handled by section 1, the organiser question and the pre-registered second operator |
| Missed arm returning 2s | 100 % | Blocked by the step 6 guard |
| Heater period taken as the spiral | catastrophic | Blocked by orientation and gates G3, G8 and G9 |

## 5. Submit gates and fallbacks

| Gate | Pass condition | On failure |
|---|---|---|
| G1 beam | Transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px. In branch B, re-checked after the hv change | Second round. Below 50 % after 2 rounds: continue with 4× dwell |
| G2 geometry | tilt and rot within 0.02 rad of 0; srot within 0.02 rad of the commanded value, read after one frame | Re-set once, then continue with lower confidence |
| G3 identity | Heater found. Annulus with 40 µm ≤ r_in ≤ 120 µm [G] and circularity within 1 %. 6-14 ridges with SNR ≥ 4. Measurement axis within 10° of û. Arm test in [1.7, 2.3] or [0.85, 1.15] | Heater missing in branch A: re-map at 7 kV BSE (becomes branch B: hv change and gun round, +10 writes). Annulus missing: use the heater centre as the spiral centre |
| G4 sampling | s ≥ 20 px (15 px accepted in repair); ≥ 5 spacings per site and ≥ 10 total | Re-zoom with hfw_m from the measured s. If s0 is unresolved in the coarse frame: take a 150 µm frame at the north site to get s0 |
| G5 visibility and sharpness | Focus metric significance ≥ 10 after L2 (heater S, or spiral band energy in branch c). Spiral modulation ≥ 3σ of noise | In order: BSE (1 write) → dwell 6e-6 → average 4 frames → hv up to min(schema max, 20 kV) with a gun re-check [G] → one L2 repeat over ±60 µm, switching to the spiral-contrast metric if (a) or (b) was used |
| G6 stability | Saturation < 1 %; `charging` off; brightness change < 5 %; shift < 1 px; the two frames' s agree within 0.5 % | Move tangentially by 0.6 frame heights to a fresh site; re-acquire at half dwell |
| G7 precision | SE ≤ 0.5 %; comb residual RMS ≤ 0.05·s; θ-bin spread ≤ 0.5 % | Third site; median of three |
| G8 cross-check | s_north vs s_south ≤ 0.67 %; comb vs autocorrelation ≤ 0.67 %; s_coarse vs s ≤ 3 % | Third fresh site at north + 0.6 frame heights; median of three |
| G8i interleave (flag only) | φ ∈ [0.45, 0.55] | Submit P/2 anyway, flag `interleave_nonuniform`, lower confidence. Per-arm fits if φ ∉ (0.25, 0.75) |
| G8b factor-2 guard | All three parts of section 3, step 6 | Section 3, step 6 repair. This gate is never bypassed by the ladder: every rung uses s values that passed it or were corrected by the fold |
| G9 plausibility | s within 0.3-3× `S_PRIOR_RANGE`. Not within 3 % of h, h/2 or 2h unless G3 orientation and the arm test pass | Recompute with heater-aligned sectors only; if it still fails, drop down the ladder |

**Policy.**
- All gates pass: submit immediately.
- A gate fails, t < 270 s and fewer than 2 repairs have been used: run only that gate's repair.
- Otherwise submit by this ladder:
  1. Gated mean of the sites.
  2. Ungated median of the site values.
  3. s_coarse.
  4. `S_PRIOR_MEDIAN`.
- Always submit before 420 s.

Confidence is the weighted fraction of gates passed, calibrated offline. It never blocks a submit.

## 6. Offline validation

**Phase 0: decision experiments. These run before the measurement code is built, because they change the step table and the ladder.**
- **D1, buried-layer focus offset** (fixes L2 branch a, b or c).
  - On sandbox photonic seeds 1-4 and 6, at 15 kV ETD, first set the column with the sandbox autos (allowed in the sandbox).
  - Sweep focus ±800 µm about the heater-S optimum: 100 µm steps, then 20 µm steps near each peak.
  - At each focus value, record heater S at the inner disc and spiral band energy at a 45° site at the planned hfw_m.
  - Compute Δ = argmax(spiral) − argmax(heater), and the spiral's depth of field: the defocus at which ridge modulation halves.
  - Branch rules:
    - (a) if |Δ| ≤ DOF/2 on every seed;
    - (b) if the spread of Δ across seeds is ≤ DOF/4, apply the mean Δ;
    - (c) otherwise.
  - Also compare both optima with autoFocus, to explain or fail to explain the earlier 180-780 µm L1 discrepancy [P].
  - Seed 7 confirms the chosen branch.
- **D2, locate beam** (fixes branch A or B). Rebuild the heater recogniser.
  - First confirm it on 7 kV BSE maps of seeds 1-4, 6, 7; that was proven before [P], but the code is gone.
  - Then run it on 15 kV ETD maps at mag 100.
  - Branch A only if 6 of 6 seeds pass at 15 kV ETD; otherwise branch B.
- **D3, prior range and definition evidence.**
  - Run with autos on the six dev seeds; measure s, P, r_in, r_out, n and φ, and the spacing trend across the radius.
  - Set `S_PRIOR_RANGE` and `S_PRIOR_MEDIAN`.
  - Any seed with φ outside [0.45, 0.55] or a trend above 1 % sends us back to section 1 before going live.
- **D4, definition question.** Ask the organisers whether "adjacent turns" means neighbouring waveguide lines (s) or the same arm one turn out (2s). If the answer is 2s, swap the primary and the alternative.

**Phase 1: build and offline tests.**
- **P1, synthetic generator.** Double Archimedean spiral with a heater-line overlay, noise, blur, rotation, an off-frame centre, s/h ∈ {0.5, 1, 2}, φ ∈ {0.35, 0.5, 0.6}, and one arm at 0-100 % of the other's contrast. Required:
  - s recovered within 0.2 %;
  - the arm test returns 2;
  - never returns 2s or h;
  - G8b catches every case where one arm is under the ridge threshold, and the fold recovers s;
  - centre errors up to 10 µm are tolerated.
- **P2, replay corpus.** Full runs from `apply_challenge_start(inst, "um-pic-spiral-pitch")` on seeds 1-4, 6, 7 without submit, saving every frame and readout. All image code is tested on these replays.
- **P3, beam A/B.** Compare 15 kV ETD, 15 kV BSE and 10 kV ETD on ridge SNR. s must agree across settings within 0.3 %. Also check charging at 37-160 µm views at 15 kV.
- **P4, geometry and scale.**
  - Stage-shift test at the measurement mag: 20 µm move, cross-correlate, readout pixel within 0.3 %.
  - Left versus right of the frame: scan non-linearity ≤ 0.3 %.
  - srot rotation centre, and the sign of stage moves at srot ≠ 0.
  - Circularity at tilt 0: within 1 %.
  - Whether a multi-control set counts as one write (check the ledger).

**Phase 2: go-live gate.**
- 6 of 6 dev seeds within 1 % (tol/2) of the autos-based reference, cross-checked by the line count (r_out − r_in)/(n − 1).
- North/south agreement within G8 on all seeds.
- All gates pass.
- Submit ≤ 180 s with ≤ 90 writes in the chosen branch.
- Replays with injected timeouts and 503s still submit before 420 s.
- Then one untouched run each on holdout seeds 5 and 10.
- Scored run only with team agreement, `--live --i-mean-it` and both prompts.

## 7. Open questions

- **Definition, s or 2s.** The sandbox has no truth for this. The primary answer and the alternative are pre-registered, and D4 asks the organisers.
- **Disagreement with review point 3 (ordering only).** In branch B, L1 runs after the hv change to 15 kV, not at the start beam.
  - Focus may depend on hv [G], and the earlier 7 kV BSE L1 was 180-780 µm from autoFocus on this target [P].
  - Focusing at 7 kV would carry an unknown offset into the coarse frame. Its tolerance is only about hfw/10 = 25-50 µm of defocus.
  - The order costs the same writes and keeps everything the review asked for: the proven 7 kV BSE map, one hv change before the coarse frame, and one budgeted gun round (8 writes, 8 s).
  - If D2 shows the heater is unresolvable for S at 15 kV ETD at 120 µm, L1 moves back before the hv change, and L2 absorbs the offset.
- **Extension of review point 5.** The count check (|n_used − (r_out − r_in)/s| ≤ 1) catches gaps but not a uniformly invisible arm, which halves both counts. That is why the guard adds the half-period fold and arm consistency.
- **Interleave threshold.** [0.45, 0.55] was chosen as the single value: within it, the spacings alternate by at most ±10 %. D3 shows whether real seeds sit inside it.
- **Spiral shape.** Real spacing range, uniformity with radius, and circular versus rounded-rectangular shape (D3).
- **Buried layer in the simulator.** Whether it has its own focus (D1), and whether heater metal fully occludes the spiral where they overlap, which decides how much the row weighting matters.
- **Beam.** Ridge SNR at 15 kV BSE or higher hv (P3); whether the heater recogniser works at 15 kV ETD (D2).
- **Column after an hv change.** Whether gun and aperture alignment survive it (branch B re-check).
- **srot.** Rotation centre (P4); write counting of multi-control sets.
- **Charging and contrast.** Charging at 15 kV for tight views over 2-4 frames; the linear brightness/contrast model; the effect of spot 7 on resolving the buried layer.
