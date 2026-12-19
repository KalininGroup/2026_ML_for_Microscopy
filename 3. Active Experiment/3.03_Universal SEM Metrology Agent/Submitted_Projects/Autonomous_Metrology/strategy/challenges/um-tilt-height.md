# um-tilt-height: true base-to-top height of a comb electrode finger, from the projected sidewall at two stage tilts

Evidence tags follow the playbook:
- **[P]** measured live in the previous sandbox logs.
- **[F]** seen only on the fake instrument.
- **[G]** a guess that must be checked offline before the scored run.

Changes since the reviewed draft:
- An untilted fine focus (L2) is added before tilting, with a focus-shift prediction and an extension rule for the tilted sweep.
- Site choice prefers walls that face open space.
- The second tilt is picked from {high, 0.10 rad} by the larger sine difference. The sine-difference threshold is restated with correct arithmetic.
- The tilt gate says honestly what it can resolve.
- Stage rotation is set from the measured finger angle, and the rot gate compares against the set value.
- All arithmetic uses the shared `comb` module and `height_from_tilt_series`.

## 1. What is measured

**Measurand.** The vertical extent *h* of one comb electrode finger, in metres. It is the true height perpendicular to the specimen plane, not the projected length.
- **Top:** the line where a long sidewall of the finger meets the finger's top surface.
- **Base:** the line where that same sidewall meets the floor in front of it.
- The brief says "an electrode finger" with no type restriction, so moving and fixed fingers both qualify. Both are cut from the same device layer, so their heights should be equal [G]; this is checked offline (§6C).

**What the measurement sees.** With the fingers parallel to the tilt axis and the stage tilted by θ, each long sidewall that faces the viewer appears as a bright band of width *h*·sinθ along the projected vertical direction d̂.
- On one side of the band is the finger's top surface.
- On the other side is the floor. Beyond the floor is either the top edge of the neighbouring structure or open space.

**Edge convention (primary)** [G]:
- *Top* = steepest-gradient point between the top-surface plateau and the bright rim/wall band.
- *Base* = steepest-gradient point between the wall band and the floor.
- Alternates logged at every tilt: rim peak, and half-maximum points.
- The two-tilt slope (§3 step 9) cancels any convention offset that does not depend on tilt, and most of any wall taper. This is why the plan uses two tilts.

**Stepped base** (undercut shadow, pedestal, exposed buried oxide): *base* is the end of this finger's own bright wall band, i.e. the first transition. The second transition is logged and listed in §7.

**Expected range.** No height has been measured anywhere in the lessons: no geometry fit, no autos-based repeat, no trustworthy fake.
- Prior: 2-30 µm, typical of SOI device layers [G]. Plausibility window: 1-60 µm [G].
- Geometry context:
  - finger width 3.1-4.3 µm [P];
  - narrow gap 1.6-2.6 µm [P];
  - moving-finger pitch 13.5-20.0 µm [P];
  - wide gap = pitch − 2·width − narrow gap: 4.2 µm (seed 3), 4.7 µm (seed 4), 10.8 µm (seed 2). These are derived from [P] numbers.
- "Side walls visible at 0.5 rad" [P] only implies *h* ≳ 0.3 µm.

**Tolerance.** 3 % relative: 0.06 µm at h = 2 µm, 0.30 µm at 10 µm, 0.90 µm at 30 µm. Design target is a total error ≤ 0.75 % (tol/4). Hard requirement is ≤ 1.5 % (tol/2) on dev seeds.

## 2. Instrument plan

Tier C:
- Time: target submit ≤ 180 s, soft deadline 270 s, hard deadline 420 s, absolute 540 s.
- Writes: plan ≈ 75, stop optional refinement at 130, never above 175 before submit.
- No LLM on the critical path.

**Geometry used throughout.** The view rule [P, seed 6] is image = R(srot)·squash_y(cos tilt)·R(rot)·(world + stage) + slide. From it:
- The tilt axis is the pre-srot image x axis, whatever `rot` is.
- A finger at world angle β appears at β + rot before scan rotation. To put the fingers on the tilt axis, set **rot = −β**, measured, not assumed to be 0 (review point 5).
- With the fingers on the tilt axis, long walls project along pre-srot y. **srot = π/2** then turns that direction into image x, the fast scan axis. Band edges become vertical lines, which suits the row-split sharpness S [P] and row-averaged profiles.
- Slide: 84.5 µm·sinθ along pre-srot y [P]: 8.4 µm at 0.10 rad, 20.9 µm at 0.25, 36.8 µm at 0.45.
- If the slide arises because the surface sits 84.5 µm off the tilt axis, focus moves by Δf_euc(θ) = 84.5 µm·(1 − cosθ): 0.42 µm at 0.10, 2.6 µm at 0.25, 8.4 µm at 0.45 [G, calibrated offline §6B].

| # | Step | Settings | Writes | Time |
|---|---|---|---|---|
| 0 | Normalise | Read schema, `vacuum`, `beam`, `wd`, `wdMin`, `touchAlarm`, `frameTime`. One set: tilt 0, rot 0, srot 0, bsX = bsY = 0, hv 2500, detector etd, res 512x384, dwell 6e-7, mag 100 (hfw 1.27 mm, pixel 1.24 µm). Spot stays 6 [G]. Read `touchAlarm`. | 1-2 | 5 s |
| 1 | Column align | Playbook §4: gun parabola on log transmission (2 rounds allowed from 4 %), then aperture and stig-centre trilateration with a one-frame wait before each panel read [P]. Gate G1. | ≤ 25 | 20-25 s |
| 1b | Levels | One frame. Brightness and contrast set so the 1st and 99th percentiles fall at 5 % and 95 % (linear model fitted offline [G]). | 1-2 | 2 s |
| 2 | Map | 2 frames at mag 100, stage (0, ±0.3 mm) [G]. Comb recogniser (§3 step 1), orientation-agnostic: structure-tensor orientation β_map, then the three-thirds line test in that frame [P]. | 2 | 6 s |
| 3 | Approach + L1 | One set: move to comb centre, mag 1058 (hfw 120 µm, pixel 117 nm), srot = π/2 − β_map so fingers look vertical. L1 [P recipe]: 5 frames over `stage.wd` ± 300 µm [G], then 3 + 3, vertex from all readings. 512x384, dwell 6e-7. Fine-centre on the comb. | 13 | 15 s |
| 4 | Untilted geometry, rot, site | One frame at 120 µm, 1024x768, dwell 1.5e-6 (1.2 s). `comb.fit` gives P₀, w₀, gaps, finger list, clearance *s* per long wall, arm flags, and β to 0.05°. Choose the wall (§3 step 3). One set: rot = rot_now − α_pre (+π if needed to face the chosen wall to the viewer), srot = π/2, stage on the chosen wall via the inverse view rule. One frame to verify the angle (≤ 0.005 rad) and re-centre (1 write if > 2 µm off). | 1-2 | 5 s |
| 4b | L2, untilted fine focus (new) | One set: mag 4233 (hfw 30 µm, pixel 29.3 nm), first focus value. 5 frames at f_L1 + {−120, −60, 0, +60, +120} µm, then 3 at the vertex + {−15, 0, +15} µm. Metric: σ² of erf fits on the vertical finger edges in view, with S as the tie-breaker. Vertex f_L2 from all 8 readings. Frames 512x384, dwell 1e-6. The vertex is not set separately: it goes into step 5a's set. | 8 | 9 s |
| 5a | Tilt A, coarse | One set: tilt θ_A = 0.25, stage compensating the predicted slide, focus f_L2 + Δf_euc(0.25), mag 1058 (120 µm). Read `touchAlarm` and `wd`. One frame 1024x768, dwell 1e-6. Outputs: P_A (pitch-ratio check), visible side, occlusion test, h_coarse. Choose θ_B and hfw_meas (§3 step 4). | 1 | 4 s |
| 5b | Tilt A, fine | One set: centre the wall band at u = 512, mag from hfw_meas (typically 6-25 µm). | 1 | 2 s |
| 5c | Focus at tilt A | 5 frames at 512x384, dwell 1e-6, spanning f_top,pred − m to f_base,pred + m. f_base,pred = f_top,pred + h_coarse·cosθ (sign [G]). Margin m = max(4 µm, 2·ε_pred), with ε_pred = offline-calibrated L2 + tilt-shift residual, default 5 µm [G]. Extension rule in §3 step 6. Final set: focus to the midpoint of v_top and v_base. | 6 (+≤ 4) | 6 s |
| 5d | Measure at tilt A | 2 frames 1024x768, dwell 2e-6 (1.6 s each). Acquire only, no writes. | 0 | 4 s |
| 6 | Tilt B | θ_B from §3 step 4 (high or 0.10). One set: tilt, slide increment 84.5 µm·(sinθ_B − sinθ_A), focus increment Δf_euc(θ_B) − Δf_euc(θ_A), same hfw_meas. If the wall is not found by cross-correlation with the tilt-A frame, zoom to 2·hfw (1 write) and re-centre. Then 1 centring write, a 5-frame focus sweep with m = 4 µm plus the midpoint set, and 2 measurement frames. | 8 (+≤ 5) | 16 s |
| 7 | Compute, gates, submit | §3 steps 8-10, §5. The orchestrator submits. | 1 | 1 s |
| | **Total nominal** | | **≈ 70-76** (worst case with all extensions ≈ 88) | **≈ 112 s** |

**Expected live time.** 140-170 s with request overhead. Lessons for scale: MEMS pitch end to end 70-73 s; width/gap 101-118 s [P]. Score factor about 0.73.

**Fixed choices:**
- **2.5 kV ETD**, the playbook soimems state:
  - no finger growth over 6 frames at 2.5 kV [P];
  - BSE made pads outshine the comb [P];
  - thin edges at low kV [P];
  - never run live for height [P], so it is tested in §6C.
- **Averaging.** No more than 2 frames per tilt. Row averaging along the finger replaces frame averaging: 768 rows cover 6-25 µm of finger length.
- **Safety:**
  - `wd` is never written.
  - Tilt never exceeds 0.4755 (the start value).
  - `touchAlarm` is read after every tilt or stage write.
  - If the alarm fires, tilt goes back at once to the last safe value and the agent continues with the data already in hand.

## 3. Measurement algorithm

**Deviations from the playbook, and why:**
1. **Measured tilted** (two of {0.10, 0.25, θ_hi ≤ 0.45}), because a top-down view has no height. Stage 0 still zeros tilt and rotation for the map, because the recognisers were proven untilted [P].
2. **rot is set from the measured finger angle, and srot = π/2**, so the fingers lie on the tilt axis and d̂ lies along image x.
3. **No cos(skew) factor** (playbook §7.3). The base corner sits exactly *h*·sinθ along d̂ from the top corner, whatever the wall's in-plane angle. So the separation is taken along d̂, not perpendicular to the edges (step 8).
4. **G2 tilt tolerance is 1 mrad, not 0.02 rad.** d(sinθ)/sinθ = cotθ·dθ = 2.07·dθ at 0.45 rad, so 0.02 rad would be a 4 % error. The 1 mrad figure rests on the readout alone. The image-based pitch-ratio check resolves only 4-8 mrad (§5 G2), so readout accuracy is tested offline with a tilt series (§6B).
5. **Band minimum depends on tilt:** ≥ 60 px at θ ≤ 0.12, ≥ 80 px at 0.25, ≥ 120 px at θ ≥ 0.40. The minimum is higher than the playbook's 40 px because differencing amplifies noise by 1/Δsin ≈ 5-7×.
6. **Focus at mid-wall height, not at maximum S.** Top and base are h·cosθ apart in focus.
7. **Focus and measurement on the same wall**, not on a sacrificial site. At 2.5 kV six frames changed nothing [P]. Growth is policed by G6.
8. **"height = projected / sin(tilt)" is a cross-check only.** It is biased by the convention offset and by taper. The primary is the two-tilt slope.
9. **An extra fine focus (L2) at tilt 0** before tilting. L1 leaves 17-77 µm, and up to 110 µm at close-up [P]. That is far larger than the ±(h·cosθ + 2m) tilted sweep.

**Shared code** (the one-algorithm requirement):
- `profile.oriented(img, angle, bins)`: angle search to 0.05°, sub-pixel row shear, raw-intensity averaging.
- `edges.subpixel(profile, window)`: DoG extremum (σ_d = 1.5 px) plus erf fit. Returns E_out, E_pk, E_in and σ.
- `comb.fit(profile, pixel) -> CombFit`: the shared MEMS module, also used by mems-pitch/width/gap. Returns edges, finger list and types (four-edge motif [P]), P (least-squares comb fit, anti-harmonic rule), widths, narrow and wide gaps, clearance per long wall, and arm flags.
- `height_from_tilt_series(deltas, thetas, ses, model) -> HeightFit(h, se, c, d, residuals)`: shared with um-pic-cladding.
  - Model `"c+h"`: Δ = c + h·sinθ. Weighted least squares; with 2 tilts this is exactly (Δ_B − Δ_A)/(sinθ_B − sinθ_A).
  - Model `"c+d+h"`: Δ = c + d·cosθ + h·sinθ, used only with ≥ 4 tilts (offline series).
  - It refuses (returns `None` with a reason) if |Δsin| < 0.14.

**OPM specialisation.**
- Orient: d̂ along image x.
- Profile: sheared row average in row bins.
- Estimator: sub-pixel edge estimator; the period estimator only for P.
- Formula: h = slope of Δ against sinθ.

**Steps.**

1. **Locate (map).** Smooth the map, then compute structure-tensor orientation and coherence in 150 µm windows.
   - Comb candidate: high coherence, a line count consistent with a 13.5-20 µm pitch prior (×0.3-3), and lines filling the upper, middle and lower thirds of the window measured across the lines [P].
   - Return β_map, the window's dominant line angle.
   - Brightness cutoffs 35, 25, 15 % [P]. Thin outlines removed. An empty or noisy map returns nothing.

2. **Untilted geometry** (120 µm frame, fingers vertical).
   - `profile.oriented` gives the angle α_img; α_pre = α_img − srot.
   - `comb.fit` gives P₀, w₀, g_n, g_w and the finger list.
   - Clearance *s* for each long wall: distance to the next top edge on that side, or to the frame edge or a large structure (body, anchor) if no finger follows. Measured on a uniform segment ≥ 15 µm long.
   - **Arm check** (seeds 3 and 7 have thin arms under the fingers [P]): flag any gap with an extra edge pair narrower than 0.5·w₀.

3. **Site choice** (review point 2). Rank candidate long walls:
   1. Walls facing open space (s ≥ 15 µm, no arm flag). Usually the outer wall of the outermost finger on either end of the comb [G: depends on layout].
   2. Wide-gap walls (s = g_w).
   3. Root regions near the spine, where the clearance along the finger may be P − w.

   Among the top rank, pick the one closest to the comb centre.

   Which wall faces the viewer depends on the tilt sign and rot: the visible-side sign σ_t is calibrated offline (§6B). If the chosen wall would be hidden, add π to rot in the same set. G3 at tilt A confirms the side empirically. If the prediction was wrong, use the best *visible* wall instead of rotating again.

4. **Tilt A coarse frame (120 µm) and choice of θ_B.**
   - Confirm the visible side: a band ≥ 3 px brighter than both plateau and floor, on the same side for every finger.
   - Pitch-ratio check: P_A/P₀ ≈ cosθ_A.
   - h_coarse = band·pixel/sinθ_A.
   - Occlusion test: the floor strip between band end and next top edge must be ≥ 8 px with mean < 0.7 × band level. Predicted strip width (s − h·tanθ)·cosθ. The base is visible iff h ≤ s/tanθ.
   - If occluded: h_lb = s/tanθ_A; go to the occlusion actions (§5).
   - **θ_B rule:**
     - θ_vis = atan(0.75·s/h_coarse) and θ_hi = min(0.45, θ_vis).
     - Candidates: θ_hi and θ_lo = 0.10.
     - Take the one with the larger |sinθ − sinθ_A|.
     - With θ_A = 0.25 (sin 0.2474): θ_lo gives |Δsin| = 0.148; θ_hi wins whenever θ_hi ≥ 0.406 (sin 0.395); θ = 0.45 gives 0.188.
   - **Use threshold: |Δsin| ≥ 0.14**, i.e. θ_B ≥ 0.398 or θ_B ≤ 0.107. The reviewed draft wrote "≥ 0.15, i.e. θ_B ≥ 0.40", which was wrong: 0.15 needs θ_B ≥ 0.409. 0.14 is used so that the 0.10 option qualifies; §7 gives the justification.
   - **hfw_meas** (common to both tilts, so one pixel scale serves both):
     - E(θ) = (w₀ + 1 µm)·cosθ + h_coarse·sinθ + 1 µm, the image extent of plateau, band and floor.
     - hfw = 1.5·E(θ_max).
     - If the band at the lower tilt is below its minimum, shrink hfw to max(1.2·E(θ_max), 1024·h_coarse·sinθ_min / N_min).
     - Clamp to [6, 60] µm.
     - Examples [G, h = 10 µm]:
       - seed 4, pair (0.25, 0.45): hfw 13.6 µm, pixel 13.3 nm, bands 186 px and 327 px;
       - pair (0.10, 0.25): hfw ≈ 11 µm, bands 93 px and 230 px;
       - h = 2 µm: hfw 6.7 µm, bands 75 px and 132 px.

5. **L2 (untilted, step 4b).**
   - In each frame, run `edges.subpixel` on every finger edge in view and take the median σ.
   - Fit σ² against focus with a parabola using all 8 points; the vertex is f_L2.
   - If σ² has no convex vertex inside the sampled range, extend 2 frames beyond the low end (≤ 2 extensions), then use the S vertex.

6. **Focus on the tilted wall** (steps 5c, 6).
   - In each sweep frame, fit σ of the top edge and of the base edge separately (erf fit, ±6 px).
   - Parabola of σ² against focus for each edge gives v_top and v_base.
   - Set focus to (v_top + v_base)/2. Each edge is then defocused by h·cosθ/2, about 45 nm of blur at h = 10 µm [G]. This is symmetric and nearly unbiased.
   - Columns are at equal height along the tilt axis, so every row of the wall is equally in focus.
   - **Extension rule:**
     - If either vertex lies outside the sampled range, within half a step of an end, or the parabola is concave: add 2 frames beyond that end at the same step. At most 2 extensions per tilt (≤ 4 writes).
     - If the minimum σ over the sweep exceeds 4 px: zoom to 2·hfw (1 write), re-sweep 5 frames at double step, then return.
   - Cross-check: h_focus = |v_base − v_top|/cosθ [G: focus units are metres per schema, sign to be confirmed].
   - Optional stigmation, only if both σ > 2 px at the vertex: `stigX` and `stigY` at ±0.15, x-blur only, 4 writes (playbook §6).

7. **Edge positions per row bin** (measurement frames).
   - 24 bins of 32 rows, each sheared by the fitted line angle and averaged.
   - Primary: `edges.subpixel` in a window predicted from h_coarse gives x_top and x_base.
   - Secondary, piecewise model fit on [x_top − 15 px, x_base + min(floor, 15 px)]:
     - top plateau T;
     - Gaussian rim at the top corner;
     - linear wall level;
     - floor F;
     - all convolved with a Gaussian of width σ.
   - Primary and secondary must agree within 0.5 px.
   - Log the rim-peak and half-maximum variants.
   - Reject a bin if its floor strip holds an extra edge with amplitude above 30 % of the base edge (arm), or if its Δ is more than 3 MAD from the median.

8. **Projected separation per tilt.**
   - Per bin: Δx = x_base − x_top.
   - Line angle γ from a linear fit of x_top against row; edge normal n.
   - d̂ = R(srot_readout)·(0, σ_t), from readouts taken one frame after the last write.
   - Separation along d̂: Δ = Δx·cosγ·pixel/|n·d̂|. At srot = π/2 exactly this is Δx·pixel.
   - pixel = `pixel` readout taken one frame after the last mag change, cross-checked against hfw/1024 and 0.127/mag. The readout wins.
   - Per tilt: median over bins and walls; SE = 1.4826·MAD/√n. The two frames are averaged if G6 passes.
   - Single-tilt height: h_k = Δ_k/sinθ_k, with θ_k from the tilt readout.

9. **Combine.**
   - Call `height_from_tilt_series([Δ_A, Δ_B], [θ_A, θ_B], [se_A, se_B], "c+h")`.
   - Primary h₂ = (Δ_B − Δ_A)/(sinθ_B − sinθ_A). It removes c exactly and leaves a taper residual of d·|Δcos/Δsin|: 0.365·d for (0.25, 0.45), 0.177·d for (0.10, 0.25).
   - If |Δsin| < 0.14 (only after occlusion repairs): choose the convention variant k (out, peak, in) that minimises |h_A^k − h_B^k|, and submit the inverse-variance mean of h_A^k and h_B^k.
   - Log c = (h_A − h_B)/(1/sinθ_A − 1/sinθ_B) as a diagnostic.

10. **Output.**
    - value = h in metres, asserted 1e-6 ≤ h ≤ 6e-5.
    - Log h₂, h_A, h_B, h_focus, the three conventions, θ pair, site type, and all readouts, so a second operator can switch convention without new code.

## 4. Error budget

Assumptions: h = 10 µm, hfw 13.6 µm (pixel 13.3 nm), edge noise 0.15 px on each Δ after 24 bins. Two configurations: pair H = (0.25, 0.45), |Δsin| 0.188; pair L = (0.10, 0.25), |Δsin| 0.148.

| Source | Size | Single-tilt h at 0.45 | h₂ pair H | h₂ pair L |
|---|---|---|---|---|
| Pixel scale (readout vs real) | ≤ 0.3 % [G, §6B] | 0.3 % | 0.3 % | 0.3 % |
| Tilt readout, common offset | 1 mrad [G] | 0.21 % | 0.04 % | 0.02 % |
| Tilt readout, independent per tilt | 1 mrad [G] | 0.21 % | 0.70 % | 0.94 % |
| Edge noise | 0.15 px = 2.0 nm | 0.05 % | 0.15 % | 0.20 % |
| Convention offset c (rim, ±2 px = 27 nm) | [G] | ±0.63 % (±1.1 % at 0.25) | 0 | 0 |
| Wall taper 1° (d = 0.175 µm) | [G] | +3.6 % (+6.8 % at 0.25) | 0.64 % | 0.31 % |
| Blur asymmetry | 0.5 px single; 0.3 px differential | 0.16 % | 0.22 % | 0.28 % |
| In-frame drift (shear; translation cancels in Δ) | gate < 0.5 px | 0.1 % | 0.1 % | 0.1 % |
| srot / line angle (0.01 rad, γ < 1°) | | < 0.05 % | < 0.05 % | < 0.05 % |
| Dose growth at 2.5 kV | none over 6 frames [P] | < 0.1 % | < 0.1 % | < 0.1 % |
| Arm or occluded floor taken as base | gross, 10-50 % | G4, G8, G9 | same | same |
| Base definition (undercut or step) | unknown | §7 | §7 | §7 |
| Tilt-dependent convention offset (rim contrast changes with tilt) | unknown [G] | — | §6C residuals | §6C residuals |
| **RSS, vertical walls** | | ≈ 0.75 % | ≈ 0.81 % | ≈ 1.05 % |
| **RSS, 1° taper** | | ≈ 3.7 % (fails) | ≈ 1.04 % | ≈ 1.09 % |

Conclusions:
- Both two-tilt configurations stay within tol/2 (1.5 %) under either wall assumption.
- The single-tilt answer is acceptable only if offline tests show vertical walls and an unbiased convention.
- The independent tilt-readout error dominates. If §6B shows the readout is good to 0.3 mrad, the two-tilt RSS falls to about 0.5 %.
- Occlusion repairs that force |Δsin| near 0.08 roughly double the tilt and noise terms, to about 2 %. That is inside tolerance but outside the design target, so confidence is lowered.

## 5. Submit gates and fallbacks

**Gates.**

| Gate | Pass condition | On failure |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | Second round; below 50 % after two rounds, continue with 4× dwell |
| G2 geometry | **tilt readout** = set ± 1 mrad (readout only). **Pitch-ratio check** \|P_θ/P₀ − cosθ\| ≤ 0.2 %: this resolves only 7.8 mrad at 0.25 and 4.1 mrad at 0.45 (tanθ·dθ), so it catches gross errors, not 1 mrad. **rot readout** = rot_set ± 0.005 rad, never compared with 0. srot = π/2 ± 0.01. Measured finger angle in the tilted frame within 0.02 rad of the pre-srot x axis. | Re-read after a one-frame wait. If the pitch ratio is off by > 1 % (≳ 20 mrad), use θ_eff = acos(P_θ/P₀) and flag; otherwise keep the readout. If rot is off, re-set (1 write) |
| G3 identity | Comb recognised (three-thirds rule). ≥ 3 parallel fingers with widths within 20 %. Alternating narrow and wide gaps. Same visible side on every finger | Re-detect at 120 µm. Then the recogniser fallback (playbook §5) |
| G4 sampling and visibility | Band ≥ 60 / 80 / 120 px at θ ≤ 0.12 / 0.25 / ≥ 0.40. Floor strip ≥ 8 px and within 4 px of (s − h·tanθ)·cosθ (unbounded for open space). ≥ 12 of 24 bins valid | Occlusion actions below. Band short: shrink hfw down to 1.2·E |
| G5 sharpness | σ_top and σ_base ≤ 2.5 px and ≤ band/30. S significance ≥ 10 | Re-sweep with half span (5 writes); stigmate if both σ > 2 px |
| G6 stability | Two frames: Δ within 0.5 px, brightness change < 5 %, shift < 1 px, ROI saturation < 1 %, no touch alarm | Saturated: contrast down one step (1 write). Growth: first frame only |
| G7 precision | SE(h₂) ≤ 0.75 % | Third frame (free), or add a second wall at the same tilt |
| G8 cross-checks | h_A and h_B within 1.5 %. h₂ and h_best-single within 1.5 %. Walls within 1 %. Top-to-top across the floor = s·cosθ within 1 % (closed walls). h_focus within max(25 %, 2.5 µm) | Policy below |
| G9 plausibility | 1 µm ≤ h ≤ 60 µm. h ≤ s/tanθ for every tilt used | Investigate an arm or occlusion; when time is up, use the fallback ladder |

**Occlusion actions (G4).** At most 2, both before the 270 s soft deadline.
1. **Next site.** Move to the next-ranked wall in §3 step 3: open space, then a wide gap, then the root region. Moving along the finger (the tilt axis) keeps focus. Cost 1-2 writes, about 4 s.
2. **Lower tilts.** Set θ_A' = atan(0.7·s/h_lb), never below 0.10, and pair it with 0.10, or with the largest visible tilt if 0.10 is θ_A'. Expect |Δsin| < 0.14, so step 9's single-tilt fallback applies.

**Policy.**
- All gates pass: submit h₂ immediately.
- G8 fails only on h_A against h_B: submit h₂, requiring SE(h₂) ≤ 1 %. A convention offset or taper is exactly what h₂ removes.
- G8 fails only on h_focus: submit and lower confidence, because h_focus rests on [G] assumptions.
- Time rule: if t > 200 s when tilt A ends, skip tilt B and submit h_A with the convention §6C found unbiased.

**Fallback ladder** (submit the first available; never withhold an answer):
1. Two-tilt h₂, gated.
2. Single-tilt h_k with the best convention, from the highest tilt that had a visible floor.
3. Coarse h from the 120 µm tilted frame (band/sinθ).
4. h_focus.
5. 1.15·h_lb from an occluded band [G].
6. 10 µm [G], only if nothing was measured at all.

**Confidence.** Weighted fraction of gates passed, calibrated offline. It never blocks submission.

## 6. Offline validation

**A. Own synthetic renderer (no sandbox).** The team fake's tilt model is wrong [P], so it is not used.
- Scene: extruded comb with height h, taper φ, top rim, optional arms, open-space outer walls.
- Projection: the measured view rule [P] plus z·sinθ, with ray-cast occlusion.
- Imaging: blur growing with defocus, and shot noise.
- Sweep: h 2-40 µm, φ ±2°, rim 0-3 px, σ 0.5-3 px, gap sets of seeds 2, 3 and 4.
- Pass criteria:
  - |bias of h₂| ≤ 0.5 % for both pairs H and L;
  - reported SE matches the scatter within a factor of 1.5;
  - θ_B rule, site ranking and occlusion test choose correctly in 100 % of cases built to break them;
  - arm rejection catches all built arm cases.
- Unit tests:
  - `height_from_tilt_series`: exact recovery, refusal at |Δsin| < 0.14, ≥ 4-tilt `"c+d+h"` fits. The same tests serve um-pic-cladding.
  - `comb.fit` on the four real MEMS images in the replay corpus.

**B. Instrument behaviour (sandbox, soimems dev seeds 1-4, 6, 7; never 5 or 10).** Each item settles a [G]:
- σ_t (visible side) as a function of tilt sign and rot, and whether rot + π flips it.
- Slide direction and size (84.5 µm·sinθ), and focus change on tilting Δf_euc(θ). Fit both over θ = 0-0.45 in 0.05 steps.
- ε_pred: residual of f_L2 + Δf_euc against a full focus sweep at each tilt. This sets the margin m.
- **Tilt readout accuracy** (review point 4).
  - Over the same series, fit cosθ_img from the comb pitch measured across the full 120 µm comb with `comb.fit` (P to about 0.03 %, about 0.6-1 mrad at 0.45). Also fit sinθ from the slide.
  - Pass: readout within 1 mrad of both. Otherwise store a readout-to-true correction curve and widen the G2 tolerance and the error budget accordingly.
- Stage-move inverse of the view rule at nonzero tilt, rot and srot (is the stage frame the specimen frame?), and whether rot rotates about the field centre (re-centring cost).
- Whether a multi-control set costs one write.
- Scale: 20 µm stage-shift cross-correlation within 0.3 % of `pixel`, along image x and y.
- Brightness and contrast model at 2.5 kV.
- Touch-alarm behaviour when tilting to 0.4755 at the challenge wd, at off-centre stage positions.

**C. Reference height per dev seed** (not ground truth; uses the sandbox autos for focus and stigmation).
- Tilt series 0.10-0.45 in 0.05 steps. Fit `"c+d+h"` with residuals ≤ 0.3 px.
- Sites: open-space outer wall, wide-gap wall, moving-body edge, far wall of an etch hole, anchor edge.
- Repeats:
  - rot and rot + π (opposite walls of the same finger);
  - 2.5, 8 and 15 kV ETD and 5 kV BSE (geometry should be invariant, the look not [P]);
  - two magnifications.
- Outputs:
  - h_ref per seed;
  - d ≈ 0 or not (vertical walls);
  - whether c depends on tilt (it must not, for h₂ to be unbiased);
  - whether fingers, body and anchors share one height;
  - which single-tilt convention is unbiased;
  - how often open-space walls exist and what clearance they have.

**D. End-to-end replays.** `apply_challenge_start` on dev seeds 1-4, 6, 7, saving every frame and readout. Go-live criteria:
- h₂ within 1.5 % of h_ref on 6 of 6 seeds;
- all gates pass;
- t ≤ 180 s and ≤ 100 writes;
- zero touch alarms;
- seeds 3 and 7 (arms) handled without a gross error;
- at least one seed run through the pair L path.

Then one untouched check on holdout seeds 5 and 10. A scored run needs team agreement, `--live --i-mean-it`, and both prompts.

## 7. Open questions

1. **Base definition.** Does the sim render an undercut or a step below released fingers? If so, is "base" the device-layer bottom or the floor? The §6C series shows whether a second transition exists.
2. **Wall taper and tilt-dependent offset.** If d ≈ 0 and c does not depend on tilt, can single-tilt (saving about 16 s, about 3 % of score) replace h₂? This is decided only by §6C.
3. **Open-space walls.** Do outermost fingers on the scored layout face open space, or a spring, anchor or frame? If not, how often does pair L replace pair H?
4. **Sign conventions:**
   - σ_t;
   - slide direction;
   - Δf_euc sign;
   - sign of `focus` against height, which h_focus needs;
   - whether rot rotates about the field centre.
5. **Tilt readout to 1 mrad**, and whether the stage-translation frame is the specimen frame (§6B).
6. **Arms on seeds 3 and 7:** their height, and how they appear in the tilted floor strip.
7. **2.5 kV for height:** is wall-to-floor contrast at 2.5 kV ETD sufficient, compared with the 7 kV start? Any dose growth on tilted walls?
8. **Touch-alarm model at off-centre positions** (start stageX −0.376 mm).
9. **Team hedge:** organiser confirmation that a second operator may run a pre-registered alternative, e.g. single-tilt with the §6C convention [G].
10. **Where this departs from the review, and why:**
    - **Threshold 0.14 instead of 0.15.** The review's arithmetic is right: 0.15 needs θ_B ≥ 0.409, and that correction is adopted. But the review's own low option, 0.10 rad, gives |Δsin| = 0.148 against θ_A = 0.25, which a 0.15 threshold would reject. 0.14 admits it. §4 shows pair L still totals about 1.05-1.09 %, inside tol/2, so the lower threshold costs no safety. Equivalent bounds: θ_B ≥ 0.398 or ≤ 0.107.
    - **High option is min(0.45, θ_vis), not exactly 0.45.** When 0.45 would occlude the base but θ_vis ≥ 0.406, the intermediate tilt beats 0.10 on sine difference. This generalises the review's rule and reduces to it whenever 0.45 is visible.
    - All other review points are adopted as stated.
