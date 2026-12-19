# um-asic-m1-width: lateral width of one M1 metal track in the first step of the ASIC stepped passivation window

Evidence tags: **[P]** measured live in the previous sandbox logs. **[F]** seen only on the fake instrument. **[G]** a guess that must be checked offline before the scored run. Nothing from the previous code is assumed to exist.

This is the shared **canonical band-N procedure** for `um-asic-m1-width`, `-m2-`, `-m3-` and `-m4-width`, run here with **N = 1**. Only the rows of the band-N table in section 2 differ between the four challenges.

The deblurred rim-box edge fit (M8) and the blur-slope diagnostic (M12) are part of the shared edge estimator.

## 1. What is measured

**Measurand.**
- The width of one M1 metal track, seen top-down at tilt 0, in the first (leftmost) step of the stepped passivation window. "Left" is defined at zero stage rotation and zero scan rotation.
- Width is the perpendicular distance between the track's two long edges.
- M1 tracks run horizontally at zero rotation, many thin ones stacked up [P, Langa entries 5 and 7; SAM log 10]. The width therefore lies along world y.
- Stage tilt squashes world y by cos(tilt) [P, the view rule in SAM log 17]. At the start tilt of 0.394 rad, an unzeroed measurement reads 7.7 % short, about twice the tolerance. **Tilt zeroing is mandatory for M1.**

**Edge convention.**
- Default: the intrinsic outer boundary of the track, meaning the outer edge of the bright edge rim with the fitted blur removed (rim-box model, M8) [G].
- This is the playbook's E_out made independent of focus:
  - it equals E_out when the blur is small compared with the rim;
  - it equals the 50 % step point when there is no rim (BSE).
- Rim-centre (W_mid) and inner-edge (W_in) widths are recorded in every run. The final convention is fixed by offline test T3.

**Feature selection.**
- Measure all complete tracks in two fresh frames at two sites and take the median.
- If the tracks form two width clusters, report the majority cluster (M9).

**Band geometry priors** (for plausibility only, never used as coordinates):
- The window is a staircase of five equal 48 µm steps in the order M1, M2, M3, M4, empty, about 240 µm wide in total [P, SAM log 20, fitted on seeds 1-4, 6, 7].
- M1 and M3 tracks are horizontal; M2 and M4 tracks are vertical [P].
- The window height in y is not recorded in the lessons [G]. T0 measures it.

**Expected range: 0.25-1.0 µm [G].**
- At challenge zoom (pixel 86-166 nm) the SAM log describes a track as "a few pixels", which is roughly 3-6 px.
- M1 is expected to be the finest band [G]. Track sizes differ between seeds [P].
- The fake instrument's +30 % after band isolation [F] says nothing about the true width.
- T0 replaces this range with measured values on seeds 1-4, 6 and 7.

**Tolerance.**
- 4 % of W: 10 nm at 0.25 µm, 20 nm at 0.5 µm, 40 nm at 1.0 µm.
- Design target: total error ≤ 1 % of W (q ≈ 0.88 if q is linear [G]).
- At the planned sampling (W ≈ 48 px), the tolerance is 1.9 px and the design target is 0.5 px.

## 2. Instrument plan

**Band-N parameters** (everything else is identical across the four track challenges):

| N | Challenge | Tol. | Tracks at srot 0 [P] | srot for F2, F3 and measuring | Width axis vs tilt | Site offsets (stage Y) | Left / right neighbour (identity anchors) |
|---|---|---|---|---|---|---|---|
| **1** | **m1-width** | **4 %** | **horizontal** | **π/2 (fallback −π/2)** | **world y, squashed by cos(tilt): tilt gate critical** | **across the tracks** | **window edge (outside, no texture) / M2 (vertical)** |
| 2 | m2-width | 4 % | vertical | 0 | world x, first-order immune | along the tracks | M1 (H) / M3 (H) |
| 3 | m3-width | 2.5 % | horizontal | π/2 (fallback −π/2) | world y | across the tracks | M2 (V) / M4 (V) |
| 4 | m4-width | 2 % | vertical | 0 | world x | along the tracks | M3 (H) / empty step |

Band centre in the window frame: x_N = x_left + (N − 0.5)·W_win/5, where W_win is the measured window width.

**Canonical state.**
- 15 kV ETD, per the playbook for asic: pads bright, the rim under the passivation visible, no charging [P].
- hv is set once in Stage 0 and never changed mid-run. This avoids the image shift of up to 3 µm and the focus change that follow an hv change [P].
- Pre-registered alternatives, chosen offline by T3/T4 and never mid-run:
  - 5 kV BSE: clear, no charging on asic [P].
  - 2.5 kV ETD: the start state; M1 was located at this setting on seed 4 [P].

**Pixel size and scan rotation.**
- hfw = 0.127/mag and pixel = hfw/1024 at every `res`. Always read the `pixel` readout one frame after a mag change.
- **srot range.** In Stage 0, read the `srot` min/max from the schema.
  - The 16 start states only show |srot| ≤ 1.306 rad, which is below π/2.
  - If +π/2 is outside the range, use −π/2. The tracks are just as vertical, and the profile is mirrored, which the estimator does not care about.
  - If neither fits, use stage `rot` = π/2 after the band is centred, then add one 120 µm re-centre frame (+2 writes) [G]. T5 tests this path.

**Time model.**
- The only clean measured figure is the live MEMS-pitch full run: about 43-45 writes (align 24, locate 16, measure about 3-5) in 70-73 s [P]. That is **1.65 s per write cycle**, including request latency, the settle wait, a short frame and computation.
- Long-dwell frames add their excess over a ~0.3 s frame on top.
- Teammates' 1.0-1.2 s is not backed by a lesson run. The sensitivity at 1.1 s is given below the step table.
- T8 measures the real seconds per write of the new code and replaces 1.65 s.

| # | Step | hfw / mag / pixel | hv, det | res, dwell | srot, tilt, rot | Frames | Writes | s |
|---|---|---|---|---|---|---|---|---|
| 0 | **Normalise.** GET the schema, including the srot range and max mag. Read vacuum, beam, wd, wdMin, touchAlarm, frameTime. One set: tilt 0, rot 0, srot 0, bsX = bsY = 0, hv 15000, detector etd, res 512x384, dwell 6e-7, mag 100. Read touchAlarm after the stage has turned by 3.7 rad. | 1.27 mm / 100 / 1.24 µm | 15 kV ETD | 512x384, 6e-7 | 0, 0, 0 | 1 | 3 (≤ 9 if each control is one write [G]) | 6 |
| 1 | **Column.** Gun: up to 2 rounds of parabolas on log transmission. Then aperture and stig-centre trilateration, with a one-frame wait before every panel read [P]. | as 0 | 15 kV ETD | as 0 | 0 | ~6 | ~20 (≤ 25) | 33 |
| 2 | **Map.** 2 frames at stage (0, ±0.3 mm) [G], stitched in metres. M0 contrast check. Window recogniser with cutoffs 35/25/15 % and thin outlines removed first [P]. Bond-pad recogniser. | as 0 | 15 kV ETD | as 0 | 0 | 2 | 3 | 5 |
| 3 | **L1 on a bond pad.** Move to the pad nearest the window, zoom to the 120 µm view. Focus search of 5 frames over ±300 µm centred on `stage.wd`, then 3 + 3 frames; the vertex uses all readings [P]. | 120 µm / 1058 / 117 nm | 15 kV ETD | 512x384, 6e-7 | 0 | 11 | 13 | 21 |
| 4 | **Window ID.** Move to the window centre, zoom to 300 µm, take 1 band-ID frame (M1-step identification). | 300 µm / 423 / 293 nm | 15 kV ETD | 1024x768, 1e-6 (0.79 s) | 0 | 1 | 3 | 6 |
| 5 | **Approach M1.** Move to (x_1, y_c), where y_c is the window's vertical centre, and zoom. Re-detect both band edges (G3) and re-centre to ±1 px. | 120 µm / 1058 / 117 nm | 15 kV ETD | 1024x768, 1e-6 | 0 | 2 | 3 | 5 |
| 6 | **Rotate and coarse fine-focus.** srot π/2, then one frame as orientation proof 2: band edges now horizontal at the rotated positions within 1 µm. Move to site F (stage Y = y_c + 25 µm), zoom to 30 µm, back to 512x384. **F2:** 5 frames over ±80 µm (40 µm steps), then 3 over ±15 µm, vertex from all readings. Also gives the coarse period p1 and width d1. | 30 µm / 4233 / 29.3 nm | 15 kV ETD | 512x384, 6e-7 | π/2 | 9 | 12 | 20 |
| 7 | **Fine focus at measurement hfw.** Zoom to hfw_m = 21.3·d1 (48 px per track, M5), still at site F. **F3:** blur parabola on 4 frames at Δf = −6, −2, +2, +6 µm, then set the vertex. | e.g. d1 = 0.5 µm → 10.7 µm / 11 900 / 10.4 nm | 15 kV ETD | 1024x768, 1e-6 | π/2 | 4 | 7 | 14 |
| 8 | *Conditional* stigmation, only if G5 fails after F3: stigX and stigY at ±0.15, parabola on σ², set, then 2 F3 frames. | as 7 | | as 7 | π/2 | 6 | 8 | 15 |
| 9 | **Site A.** Stage Y = y_c, i.e. back by −25 µm across the tracks. **Frame A.** | as 7 | 15 kV ETD | 1024x768, 2e-6 (1.6 s) | π/2 | 1 | 2 | 5 |
| 10 | **Site B.** Stage Y = y_c − 1.25·hfw_m (−13.4 µm at hfw_m 10.7 µm). **Frame B.** Same srot π/2 by default. The π-rotated variant is used only if the offline flag `B_ROTATE` is set (T5b). | as 7 | 15 kV ETD | as 9 | π/2 (π-rotated variant: 3π/2 or −π/2, whichever the schema allows) | 1 | 1 | 4 |
| 11 | Compute, apply gates, submit (orchestrator). | | | | | | 1 | 3 |
| | **Total** | | | | | ~38 | **68 (76 with stig)** | **~122 (137)** |

**Time and write totals.**
- At a measured 1.1 s per write instead, the totals are about 87 s (96 s with stigmation).
- Tier B: target ≤ 120 s, soft deadline 200 s, hard deadline 420 s, absolute 540 s.
- The 122 s estimate is 2 s over the target, a score cost of about 0.4 %. Two trims are adopted if the sandbox confirms them:
  - Combining stage move and mag change into one set, if a multi-control set is one write [G]: saves about 6 writes, about 10 s.
  - A single gun round when G1 already passes after round 1: saves about 4 writes.
- Writes: plan 68, stop optional work at 130, never exceed 175.

**Site layout: stage Y, i.e. across the tracks for M1.** This replaces the along-track layout of the draft.
- Tracks run along world x and the band spans ±24 µm in x.
- At srot π/2, image x (1024 px, the full hfw) lies along world y, and image y (768 rows, 0.75·hfw) lies along world x.
- Along the tracks, every view is centred at x_1:

| View | Span along the tracks | Margin to the band edge |
|---|---|---|
| 30 µm F2 view | 22.5 µm (±11.25 µm) | 12.75 µm |
| 10.7 µm measurement view | ±4 µm | 20 µm |

- Across the tracks, footprints at hfw_m = 10.7 µm, relative to y_c:

| Site | Offset | Footprint |
|---|---|---|
| F (F2 view) | +25 µm | +10 to +40 µm |
| F (F3, measurement mag) | +25 µm | ±5.35 µm |
| A | 0 | −5.35 to +5.35 µm |
| B | −13.4 µm | −18.75 to −8.05 µm |

- Resulting gaps: A to B 2.7 µm, A to the F2 footprint 4.65 µm. Nothing overlaps.
- The sites need −18.75 to +40 µm plus 3 µm margins inside the window, so the window height must be ≥ 65 µm (the G3 check).
- If the window is shorter, the F2 view shrinks to 20 µm and F moves to +19 µm. If that still does not fit, F goes to the band in the other y half, with B at +13.4 µm.
- The 120 µm approach frames give at least 100× less dose per area than one measurement frame. They are accepted.

**Rotation order.**
- Mapping, band identification and band re-centring all happen at srot 0, where "from the left" is defined.
- The scan is rotated only after the band centre is fixed.
- Rotation about the image centre is [G]. Step 6's frame verifies it; if the check fails, re-centre (1 write).
- All later moves are world-frame stage offsets at rot = 0 and tilt = 0. Because they act in stage coordinates, they do not depend on srot.

**Focus.**
- L1 runs on a bond pad, not on the tracks:
  - On asic seed 2 the pad L1 was within 17-21 µm of autoFocus [P].
  - L1 on the M2 and M3 bands was 180-780 µm away [P].
  - Horizontal M1 tracks give S ≤ 4 at srot 0 [P].
  - The pad focus also spends no dose in the window.
- Carrying the focus from pad to window assumes a flat specimen at tilt 0 [G]. Passivation steps are expected to be about a micron, which is negligible against F2's ±80 µm span. T7 checks this.
- Expected residuals [G, from blur diameter ≈ 0.01 × defocus]:

| Stage | Expected residual | Why this step is needed |
|---|---|---|
| L1 (pad) | ≤ 80 µm | 77 µm worst case seen [P] |
| F2 (30 µm view) | ≤ 5 µm | L1 left up to 110 µm at close-up [P]. At hfw_m, 80 µm of defocus gives about 0.8 µm (77 px) of blur, so nothing is resolvable there. This is the playbook's 3-4× hfw step |
| F3 (measurement hfw) | ≤ 1 µm, about 10 nm or 1 px of blur | |

- If S significance is < 4 at every F2 point, add an intermediate 60 µm step on the same tracks (5 frames, ±150 µm, +6 writes, +10 s).

## 3. Measurement algorithm

**Deviations from the playbook, and why:**
1. **Manual contrast and brightness (M0).** The auto procedures are locked and the playbook does not set these controls.
2. **A two-cue polarity decision with a BSE fallback (M6).** The playbook assumes the polarity is known.
3. **Site offsets are chosen by window height (section 2).** The window height is not in the lessons.

Everything else follows the canonical band-N procedure: L1 on a pad, L2 split into a 3-4× hfw step (F2) and a measurement-hfw step (F3), sites in stage Y, and the rim-box shared edge fit.

**M0. Contrast and brightness** (at most 3 writes per run).
- After the map, if more than 1 % of pixels are saturated at either end, lower contrast by 5 units.
- If the 1-99 percentile span is below 25 % of full scale, raise contrast by 5 units and recentre brightness.
- Re-check (free) at every new magnification and adjust only on failure. Control units and linearity are [G].

**M1. Band identification** (step 4 frame, srot 0, rot 0, tilt 0).
1. Crop the window bounding box. Remove thin outlines first: bright structures ≤ 3 px wide on the perimeter [P fix]. A low cutoff once shifted a band centre by 14 µm [P].
2. Per column, compute texture energies Tx = mean|∂I/∂x| and Ty = mean|∂I/∂y| over the middle 60 % of rows.
3. Split the window into five segments of width W_win/5. Snap each boundary to the nearest brightness or texture step within ±3 µm.
4. Label each segment H (Ty/Tx > 1.5), V (Tx/Ty > 1.5) or E (both < 2× the noise floor). Aliasing keeps the orientation of axis-aligned line patterns, so the labels stay valid even when the tracks are under-resolved at 293 nm pixels.
5. **Orientation proof** (all three must hold):
   - G2 holds: rot ≈ 0 and srot ≈ 0.
   - The labels read H, V, H, V, E from left to right. H, V, H, V, ? is also accepted, and so is ?, V, H, V, E if M1 alone is under-resolved; M2 then decides.
   - W_win = 240 ± 12 µm, each segment 48 ± 3 µm.
6. If the labels read E, V, H, V, H, the view is turned 180°: re-set rot, wait one frame, and repeat.
7. Also measure the window height H_win and its vertical centre y_c, both needed for the site layout.

**M2. Identity re-check at the 120 µm view** (step 5).
- The band is 48 ± 2 µm wide (410 px).
- To its left: the window edge, then textureless passivation. To its right: V texture (M2).
- Inside: H texture, or flat if under-resolved. If flat, confirm M1 in the step 6 frames.
- Re-centre on the midpoint of the two band edges.

**M3. Geometry readouts.**
- One frame after the last change, read tilt, rot, srot and pixel.
- Require |tilt| ≤ 0.02 rad and |rot| ≤ 0.02 rad. srot must be within 0.02 rad of its target, compared modulo 2π.

**M4. Profile** (every frame from step 6 on).
1. Fit the track angle by maximising the variance of the column-mean profile under row shear over ±3°: 0.02° steps, then a parabola, giving ±0.05°.
2. Shear the rows by sub-pixel linear interpolation.
3. Average rows 40-727 (688 rows) into P(x). Also form top-half and bottom-half profiles P₁ and P₂ for the noise estimate.
4. At 512x384 (F2 frames only), first decimate to native resolution with a 2×2 block mean.

**M5. Coarse period and width** (F2 frames at 30 µm).
1. Autocorrelate P after a high-pass filter (subtract a running mean of width 5·p).
2. Anti-harmonic rule: keep the longest period whose harmonic family is present [P rule from the grating]. Refine with a parabola on the peak to get p1.
3. Estimate d1 from the DoG edge pairs (M7).
4. Measurement field: hfw_m = 21.3·d1 (W = 48 px).
   - If that holds fewer than 8 periods, use hfw_m = min(8·p1, 25.6·d1). This keeps W ≥ 40 px and accepts ≥ 6 periods.
   - Clamp hfw_m to 3-30 µm and keep mag within the schema maximum.
5. If no period is found at 30 µm (prominence < 5) but texture is present, zoom to 8 µm and repeat F2 (+6 writes, +10 s).

**M6. Polarity.** Decide which phase of the profile is metal.
- Cue (a): the higher plateau is metal [G; pads are bright [P]].
- Cue (b): fit the rim-box model under both phase hypotheses. The rims belong inside the raised feature, so take the lower χ².
- Accept if (a) and (b) agree and the plateau difference exceeds 3 SE.
- Otherwise switch to BSE at site A (1-2 writes). Material contrast then decides (metal brighter [G]), and BSE becomes the measurement detector.
- The polarity of each candidate setting is also fixed offline (T3). The live cues only guard against surprises.

**M7. Edge candidates.**
- Convolve P with a derivative-of-Gaussian kernel (σ_d = 1.5 px).
- Take extrema above 4× the derivative noise, where the noise is estimated from P₁ − P₂.
- Pair rising then falling edges into tracks, with the polarity applied.

**M8. Rim-box edge model** (shared edge fit), per track, on a window from mid-gap to mid-gap:

I(x) = B + (T − B)·[Φ((x−e_L)/σ) − Φ((x−e_R)/σ)] + A·[Φ((x−e_L)/σ) − Φ((x−e_L−r)/σ) + Φ((x−e_R+r)/σ) − Φ((x−e_R)/σ)]

- Parameters: e_L, e_R, r ≥ 0, A, B, T, σ.
- Fit with Levenberg-Marquardt (`scipy.optimize.least_squares`), initialised from M7. Fit first with a free σ per track, then refit with σ fixed to the frame median.
- Record per track: W_out = e_R − e_L (the default), W_mid = W_out − r, W_in = W_out − 2r, the raw half-maximum width W_hm, σ, and χ²_red.
- With no rim (BSE), A → 0 and r → 0, and all conventions collapse to the 50 % step centre.
- Why deblur: when the rim is narrower than σ, the raw outer half-maximum moves out by about 1.18σ per edge. At σ = 2 px and W = 48 px that is +10 %, which is 2.5× the tolerance. The 3-4 µm MEMS fingers [P] hid this bias.

**M9. Selection.**
- Drop tracks with an edge within 3σ + 5 px of the frame border.
- Drop fits with χ²_red > 3× the frame median, or with r > W/3.
- **Merged/split detector.** Flag any of:
  - an interval > 1.5× or < 0.5× the median;
  - a duty W/p outside 0.15-0.85;
  - a track count outside round(1024·pixel/p) ± 1;
  - the F2 period and the measurement-frame period differing by > 2 %.
- **Clustering.** Sort the widths and split at the largest gap.
  - If both clusters have ≥ 3 tracks and their medians differ by > 10 %, report the larger cluster over A + B.
  - On a tie, report the cluster whose W + G matches the fundamental period [G], and log it.
  - Otherwise use all tracks.

**M10. Convert.**
- w_i [m] = W_px · pixel_readout · cos(θ_skew) / cos(tilt_readout).
- The 1/cos(tilt) applies because the width axis is world y. With |tilt| ≤ 0.02 rad it is ≤ 1.0002.
- Cross-check pixel_readout against hfw/1024 and 0.127/mag. Log any mismatch above 0.1 %; the readout wins.

**M11. Aggregate.**
- Per frame: the median of w_i, with SE = 1.4826·MAD/√n.
- Answer: the mean of A and B, with SEs combined in quadrature.
- Typical count: 8-10 complete tracks per frame, 16-20 in total, each profile averaging 688 rows. A and B sit on different tracks of the same band, so their agreement also tests track uniformity.

**M12. Blur-invariance diagnostic** (shared; free, it reuses the 4 F3 frames, whose σ differs).
- Regress W_out against σ. The intrinsic model should give a slope of about 0. Raw W_hm should show about +2.4 per px of σ when the rim is narrow.
- If |slope_out · σ_A| > 1 % of W, report the value extrapolated to σ = 0 and lower the confidence.

**M13. Sanity before submit.**
- 1e-8 < value < 1e-5 m, value < 0.85·p, and G9.

## 4. Error budget

Reference case: W = 0.5 µm, pixel 10.4 nm, so W = 48 px. The tolerance of 4 % is 20 nm, or 1.9 px.

| Source | Size | Basis | vs tol. |
|---|---|---|---|
| Pixel scale (readout vs true) | ≤ 0.3 % | [G]; checked by T6 | small |
| Residual tilt (≤ 0.02 rad, world-y axis) | ≤ 0.02 % | cos geometry; an unzeroed start tilt would give −7.7 % | small, G2 |
| Track skew after shear correction (±0.05°) | < 0.001 % | geometry | negligible |
| Random edge noise: about 0.1 px per edge, 0.14 px per width, over about 18 tracks | ~0.07 % | [G], SNR of a 688-row average | small |
| Blur bias, intrinsic model, σ ≤ W/10 | ≤ 0.5 % | [G]; checked by M12 | small |
| Blur bias, raw half-maximum (not used) | +2.4σ ≈ +10 % at σ = 2 px | model arithmetic | would fail |
| **Edge convention (out vs mid vs in)** | r/W per step. MEMS: about 6 % at 3.1 µm [P]. M1: possibly 10-30 % [G] | rim width relative to a sub-µm track | **dominant; T3 settles it** |
| Dose growth on one fresh frame at 15 kV | unknown. MEMS: +15 % over repeated frames at 15 kV, 0 at 2.5 kV [P] | untested on asic | **T4 settles it**; A and B are untouched sites, F2/F3 dose stays at site F |
| Scan-direction asymmetry (lag, asymmetric rim) | not cancelled by default. Must be ≤ 0.3 %, otherwise `B_ROTATE` makes A/B cancel it to first order | T5b | small by construction |
| Stage drift during a 1.6 s frame | ≤ 0.2 % [G] | shows up as fitted skew | small |
| Track-to-track width variation (A and B on different tracks) | absorbed by the median; CV logged; checked by G8 | [G] | small unless bimodal |
| Focus carried from pad to window | absorbed by F2/F3 | [G]; T7 | none at the measurement |
| Wrong polarity (reporting the gap) | catastrophic | M6: two cues plus BSE fallback | gated |
| Wrong band (M2 or empty step) | catastrophic | M1/M2 orientation proofs | gated |

Once T3, T4 and T5b are settled, the root-sum-square of the non-catastrophic terms is about 0.7-0.8 %, against 4 %. That gives q ≈ 0.90 if q is linear [G]. The live risk is concentrated in the convention, dose and identity, and each has a gate or an offline test.

## 5. Submit gates and fallbacks

The agent always submits. Gates decide only when to stop refining and which estimate to send.

| Gate | Pass condition (M1 values) | On failure (if t < 200 s and fewer than 2 repairs) |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | second align round. If the gun is < 50 % after 2 rounds, continue with 4× dwell |
| G2 geometry | \|tilt\| ≤ 0.02 rad, \|rot\| ≤ 0.02 rad, srot within 0.02 of its target (mod 2π, the target inside the schema range), each read one frame after its set | re-set, wait one frame, re-read (1 write). If srot π/2 is rejected, use −π/2, then the stage-rot path (section 2) |
| G3 identity | M1 orientation proof; M2 neighbour check; band 48 ± 2 µm; H_win ≥ 65 µm, or the reduced site layout fits; every footprint ≥ 3 µm inside the band and window; texture over ≥ 80 % of the 30 µm frame | retry the map recogniser once with BSE; then take the leftmost fifth of the detected window at rot 0, confidence 0.3 |
| G4 sampling | W ≥ 40 px (target 48); ≥ 6 complete tracks per frame; 688 averaged rows | zoom in to restore 48 px, run F3 at site F, re-measure at a fresh stage-Y site |
| G5 sharpness | σ ≤ min(W/10, 3 px); S significance ≥ 10 | stigmation (step 8), then F3; then a fresh site |
| G6 stability | saturation < 1 %; `charging` readout off; A vs B mean brightness within 5 %; A vs B skew within 0.1° | M0 contrast fix; take frame C at y_c − 2.5·hfw_m |
| G7 precision | combined SE ≤ 1 % of W (tol/4) | frame C (1 write); answer = median of the three |
| G8 cross-check | A vs B (different tracks) within 1.33 % (tol/3); F2 vs measurement period within 2 %; W + G vs period within 1 %; M12 blur slope ≤ 1 % | frame C; answer = median of A, B, C. If the disagreement persists, submit with confidence 0.5 |
| G9 plausibility | inside 0.3-3× the offline M1 range from T0, and < 0.85·p | re-run M6 and the M9 merged-track checks on the existing frames (free); one fresh frame |
| Merged-track | no M9 flags | zoom 1.5×, F3, re-measure |
| Polarity | the two cues agree, plateau difference > 3 SE | BSE frame at the same site; BSE becomes the measurement detector |

**Locate failures.**
- Window not found: try the other detector, then cutoffs 35/25/15 %, then the largest dim rectangular block that is wider than tall.
- No pad found for L1: run L1 on the window's vertical step boundaries at the 300 µm view (5 + 3 frames, ±400 µm). S works there at srot 0.
- No texture at 30 µm: zoom to 8 µm (M5), or add the intermediate 60 µm F2 step.

**Submit ladder** (used at the 200 s soft deadline, at 130 writes, or when repairs are exhausted):
1. The gated mean of A and B.
2. Frame A alone, ungated.
3. The coarse width from the F2 frames at 30 µm, using the same model (needs ≥ 15 px per track).
4. The M1 width at the 120 µm view, if resolved.
5. The median of the offline sandbox M1 range (T0).

At the 420 s hard deadline, submit whatever rung has been reached. `submit` is never auto-retried; on a timeout, read the run status first.

**Confidence** is the weighted fraction of gates passed, with identity, polarity and G8 weighted 3×. It is calibrated offline and never blocks a submit.

## 6. Offline validation

All tests run in the sandbox on dev seeds 1-4, 6 and 7, starting from `apply_challenge_start(inst, "um-asic-m1-width")`. Every frame and readout is recorded into a replay corpus, and all image code is tested on replays. The fake instrument is not used for widths: it draws features about 10 % wider than its own truth [F].

| Test | What | Pass |
|---|---|---|
| T0 range | Track width per seed after autoFocus and autoStig, at 2 magnifications. Also the window height and track uniformity per band. Include `6_m1.png` if the zip is available | replaces the [G] range in section 1; sets G9 and the site layout |
| T1 unit tests | Synthetic M8 profiles: σ 0.5-4 px, r 0-8 px, SNR 5-50, skew ±3°. Synthetic merged and split tracks. A 180°-rotated window | edges recovered within 0.1 px; skew within 0.05°; merged/split flagged 100 %; rotated window rejected |
| T2 band ID | Band ID from all 5 asic challenge start states × 6 seeds, including at the 2.5 kV start | 30/30 correct band and side, against the SAM geometry files and by eye |
| T3 convention and setting | At one site per seed, W_out, W_mid and W_in at 15 kV ETD, 8 kV ETD, 2.5 kV ETD and 5 kV BSE, each at W = 30 and 60 px. Plus the M12 slope on 4 defocused frames, and polarity per setting | choose the convention and setting whose value is invariant across kV/detector and magnification within 1 %, with a blur slope of about 0. Ties go to 15 kV ETD. Record the alternative for operator 2 |
| T4 dose | 10 frames on one site at the measurement settings, for each candidate setting | width drift < 0.3 % per frame at the chosen setting, otherwise switch setting |
| T5 rotation and srot range | Schema srot range. Band-edge shift for srot 0 → π/2 (or −π/2). The stage-rot π/2 fallback path. Sign test of stage-Y offsets at srot π/2 | shift < 1 µm; offsets land within 0.5 µm; fallback re-centres within 1 µm |
| T5b scan asymmetry | Same site and settings at srot π/2 and π/2 + π (expressed inside the schema range): width difference, 3 seeds | difference ≤ 0.3 % → `B_ROTATE = false` (default). Otherwise set it true and confirm the A/B mean lands within 0.3 % |
| T6 scale | 5 µm stage shift at measurement magnification, cross-correlated; period at srot 0 vs π/2 on the same tracks | pixel_readout within 0.3 %; isotropy within 0.3 % |
| T7 focus | L1 on the pad, then F2, then F3, compared with autoFocus at the M1 site on 6 seeds. Also the pad-to-window focus offset | after F3 within 1.5 µm; σ ≤ W/10 on ≥ 5 of 6 without stigmation; pad-to-window offset inside F2's ±80 µm span |
| T8 dry runs and timing | Full pipeline from the challenge start on 6 seeds, no submit. Seconds per write logged from the ledger | 6/6 within 2 % (tol/2) of the T0/T3 reference; all gates pass; median ≤ 120 s, max ≤ 200 s; writes ≤ 90; 0 touch alarms. The measured s/write replaces 1.65 s in section 2 |
| T9 holdout | One untouched run each on seeds 5 and 10, after everything is frozen | within 2 % of the autos-based reference, otherwise do not go live |

Go-live requires T1-T9 to pass and team agreement, then `--live --i-mean-it` and both prompts. The sandbox has dust and the scored specimens do not, so the sandbox is the harder case.

## 7. Open questions

**Review points.** All four review points are adopted:
1. The canonical band-N procedure: L1 on a pad, sites in stage Y, and the π-rotated frame B only with `B_ROTATE` from T5b.
2. The site F geometry problem is removed by the stage-Y layout. Along the tracks the F2 view now keeps a 12.75 µm margin to the band edges, and F, A and B do not overlap.
3. The time model is restated, with one clarification. The only measured figure in the lessons is about 1.65 s per write cycle, from the clean MEMS-pitch run [P]. The 1.0-1.2 s that others assume has no run behind it, so this plan budgets at 1.65 s (122 s total) and shows 87 s at 1.1 s. T8 replaces the figure with our own ledger timing. If the team adopts one shared s/write value after T8, this plan uses it unchanged.
4. The srot range is checked in Stage 0, with −π/2 as the fallback. This check also covers +π/2 itself: no start state shows |srot| above 1.306 rad, so even the main measurement srot is unverified. A stage-rot fallback is listed for the case where neither ±π/2 is allowed.

**Sandbox experiments still needed:**
- **Edge convention** for top-down tracks: outer rim edge, rim centre or inner edge (T3). This is the largest risk. W_mid is the pre-registered switch for a second operator, needing no code change.
- **Measurement setting**: 15 kV ETD, 5 kV BSE or 2.5 kV ETD. This covers rim width, dose growth at 15 kV on asic, and polarity per setting (T3, T4). A 15 kV map at mag 100 was never run live (T2).
- **Width per seed**: the M1 width range, whether all M1 tracks in a band share one width, and the window height (T0).
- **Scan geometry**: the srot range, rotation about the image centre, and scan-direction asymmetry (T5, T5b).
- **Pad-to-window focus offset** (T7).
- **Writes and timing**: whether a multi-control set is one write, and the real seconds per write (T8).
- **Schema limits and controls**:
  - the maximum mag (≥ 24 000 is needed for W = 0.25 µm);
  - contrast/brightness units;
  - whether `wobble` must be on for `apMeta` to be live.
- **Rules**: the fair-use reading of the team hedge (organisers).

**Guesses this plan depends on:**
- The 0.25-1.0 µm range; metal is bright.
- Blur diameter ≈ 0.01 × defocus.
- L1/F2/F3 residuals of 80/5/1 µm.
- Centring L1 on wd; a flat specimen between pad and window.
- Window height ≥ 65 µm.
- Edge noise of about 0.1 px; pixel scale within 0.3 %.
- q linear in error.
- Map frame centres at (0, ±0.3 mm); contrast steps of 5 units.
- The rim-box model describes the simulator's edges.
