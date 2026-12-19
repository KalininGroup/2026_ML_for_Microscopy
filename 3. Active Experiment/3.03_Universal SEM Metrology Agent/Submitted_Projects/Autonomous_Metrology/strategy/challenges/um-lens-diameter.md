# um-lens-diameter: outside diameter of the circular pillar metalens (metres, ±1 %)

Evidence tags as in the playbook: **[P]** measured live in the previous sandbox logs, **[F]** fake instrument only, **[G]** guess to be checked offline.

**Changes from the previous draft (review)**
1. The beam setting is now chosen offline by a pre-registered A/B test (§6 step 1). The test runs before the build. A config flag sets the result in Stage 0.
2. The rim model has an inside slope term. The plateau comes from 3-6 px inside the edge, and the rim residual is checked against the 0.25 µm of the geometry fits [P].
3. Focus refinement frames run only when G5 fails.
4. Levels and focus use the shared `levels()` and L1 routines with parameters, not challenge-specific code.

## 1. What is measured

**Feature**
- The circular metalens: the disc-shaped field of pillars.
- Not part of it: the square test lattice beside it (about 59.8 µm [P]) and the alignment cross.

**Quantity**
- D = 2R. R is the radius of the best-fit circle to the outer boundary of the pillar field, seen top-down at tilt 0.

**Edge definition**
- At the planned pixel of 0.50-0.70 µm, single pillars are not resolved. They were already invisible at 100-130 µm views [P]. The lens therefore appears as a region whose mean signal differs from the substrate.
- The boundary is the 50 % point between two levels, measured on a ray normal to the rim:
  - the substrate level B outside;
  - the inner level of the outermost pillar zone, P(r_e), extrapolated to the edge by the slope model in §3.3.
- Why 50 % is geometric under the default setting (6 kV BSE):
  - Assume the signal is proportional to the local pillar area fraction and the beam profile is centrosymmetric. Then the 50 % contour of the blurred step lies on the boundary.
  - Curvature bias is σ²/2R < 0.01 µm.
  - Astigmatism makes the profile elliptical but still centrosymmetric, so it does not move the 50 % point.
- Under the ETD alternative (§3.0), the shared edge estimator also reports E_out, E_pk and E_in (playbook 7.5).
  - If a bloom rim appears, the submitted edge is E_out, the playbook default for raised features [G].
  - The §6 A/B measures how far E_out sits from the BSE 50 % point.
- Pillar-field envelope ambiguity: the true outline lies between the outer edge of the outermost pillars and half a period beyond their centres.
  - This is at most (p − d)/2 ≈ 0.1 µm, using the test-lattice period of 0.45-0.47 µm as a proxy [G].
  - That is about 0.05 % of D, so the edge convention is not a significant risk here, unlike for the MEMS width.
- The 25 % and 75 % points are logged per ray, for audit only.

**Top or bottom**
- Tilt is 0, so the top view is measured. Sidewall taper times pillar height should be ≤ 0.1 µm [G].

**Expected range**

Varrun's circle fits on sandbox seeds 1, 2, 3, 4, 6 and 7 used 630-800 rim points per seed, with a residual of about 0.25 µm [P]:

| Seed | 1 | 2 | 3 | 4 | 6 | 7 |
|---|---|---|---|---|---|---|
| D (µm) | 437.0 | 401.0 | 311.2 | 377.0 | 411.2 | 309.4 |

- The scored seed is unknown, and layouts change with seed [P].
- Soft plausibility band: 280-480 µm.
- Hard band (G9, 0.3-3× the sandbox range): 93-1311 µm.

**Tolerance**
- ±1 % is ±3.1 µm at D = 309 µm and ±4.4 µm at D = 437 µm.
- Design target: total error ≤ 0.25 %, that is ≤ 1.1 µm, or about 1.6 px at the planned pixel.
- Submit in metres, for example `3.890e-4`.

## 2. Instrument plan

**Budget (Tier A)**
- Target submit ≤ 90 s. Soft deadline 150 s, hard deadline 420 s, absolute 540 s.
- Writes: plan ≤ 45. Stop optional work at 130. Never go past 175 before submit.

**Config flag `LENS_BEAM`**
- Fixed offline by the §6 step 1 A/B, before the live attempt. Never changed at run time.
- Values:
  - `start`: 6 kV, BSE, spot 5. This is the default, if BSE passes the A/B.
  - `etd15`: 1.5 kV, ETD. This is the shared locate setting for metalens [P].
  - `etd150`: 15 kV, ETD. Third option.
- Stage 0 sets hv and detector before the gun is aligned. The gun is therefore always aligned at the final hv, and no hv change happens after alignment.

| # | Step | Settings | Writes | s |
|---|---|---|---|---|
| 0 | **Normalise.** GET the schema. Read `vacuum`, `beam`, `stage.wd`, `wdMin`, `frameTime`, `touchAlarm`. One set: `tilt=0, rot=0, srot=0, bsX=0, bsY=0, mag=100, res=512x384, dwell=6e-7`, plus hv and detector from `LENS_BEAM` (no-op for `start`). Never touch `wd`. Read `touchAlarm` after the tilt change. | as listed | 1-3 (≤ 10 if each control counts [G]) | 5 |
| 1 | **Column align**, playbook §4. Gun: parabola on log(transmission), second round allowed because the start is 4 %. Then aperture and stig-centre trilateration, with a one-frame wait before every panel read [P]. Gate G1. | 512x384 | ≤ 25 | 20 |
| 2 | **Levels.** Shared `levels()` on the first map frame with its default targets, no challenge override. Re-checked without a write on frame A; it writes only if frame A falls outside the shared limits. | – | 0-2 | 2 |
| 3 | **Map.** Two frames at mag 100 (hfw 1.27 mm, 1.24 µm/px displayed, 2.48 µm native) at stage (0, +0.3 mm) and (0, −0.3 mm) [G], joined in stage metres. Shared lens recogniser (§3.2). Outputs the lens centre in stage coordinates and D_map (§3.6). | mag 100, 512x384, 6e-7 | 2 | 6 |
| 4 | **Approach.** Check the lens centre is inside ±580 µm of travel, then move there. Set hfw_A = clamp(1.65·D_map, 450 µm, 1000 µm), so mag = 0.127/hfw_A, typically 176-249 with pixel 0.70-0.50 µm. The disc is then about 620 px across, 1 % is about 6 px, and the vertical field is 1.24·D (about 74 px margin top and bottom). | 512x384 | 1-2 | 3 |
| 5 | **Centre and fit check.** One frame, coarse disc. If the centre is more than 15 px off, or any bbox margin is under 38 px (5 % of frame height), move by ΔstageX = −(u−512)·pixel, ΔstageY = −(v−384)·pixel (valid at srot = rot = tilt = 0) and retake. If the disc touches an edge, multiply hfw by 1.33 once. | 512x384 | 0-3 | 3 |
| 6 | **Focus, shared L1 rule, at the measurement view.** `focus_L1(centre=stage.wd, span=±300 µm, n=5, refine_rounds=0)`: 5 frames, vertex from a parabola fit to all readings [P method]. If the vertex is at a sweep end, use the shared fallback: 5 frames over ±600 µm centred on the start focus. If S significance is < 4 everywhere, focus is left unchanged. **No refinement round here**; it runs only if G5 fails (§5). | 512x384, 6e-7 | 5 (+5) | 6 |
| 7 | **Frame A.** One set: `res=1024x768, dwell=1.5e-6` (frame about 1.2 s [G], read `frameTime`). Wait `frameTime + 0.05`, take one full fresh frame, then read `pixel` (at least one frame after the mag change). | hfw_A | 1 | 4 |
| 8 | **Frame B.** mag × 0.833, so hfw_B = 1.2·hfw_A and the disc is about 517 px. Wait, take a fresh frame, read `pixel`. This is the confirmation frame and a second-magnification scale check. | hfw_B, 1024x768, 1.5e-6 | 1 | 4 |
| 9 | **Compute, gate, submit.** No LLM on this path. | – | 1 | 3 |
| | **Total** | | **≈ 37-45** | **≈ 56 nominal, ≤ 90 target** |

- Expected score if on time: 1000 · 0.87 · e^(−60/500) ≈ 770 at 60 s; about 730 at 90 s.
- Repair reserve (§5): about 60 s and 25 writes before the soft deadline.

## 3. Measurement algorithm

### 3.0 Deviations from the playbook, and why

**1. Beam: the start state (6 kV BSE) is the default instead of 1.5 kV ETD, but only if the offline A/B confirms it.**

Why BSE is preferred:
- The 1.5 kV rule came from runaway charging in tight views (≤ 20 µm) [P].
- At lens-scale views of 100-240 µm there was no charging at 2.5-15 kV [P]. Our views are 450-1000 µm.
- BSE gives an area-fraction step with no edge bloom, so the 50 % point is geometric.
- ETD bloom on the outward-facing sidewalls of the outermost pillars could bias the edge [G].

Why it is not simply adopted:
- The lens recogniser was proven only at 1.5 kV ETD [P].
- The same locate code serves lens-period and pillar-diameter, which run at 1.5 kV ETD.

Pre-registered decision rule (§6 step 1):

| A/B outcome on dev seeds 1-4, 6, 7 | `LENS_BEAM` |
|---|---|
| 6 kV BSE recognises the lens on 6/6 seeds (centre within 10 µm of the hand-checked centre), its rim RMS is lowest or within 20 % of the lowest, and lens-period and pillar-diameter replays show no regression | `start` (6 kV BSE) |
| BSE fails recognition on **any** seed, and 1.5 kV ETD recognises 6/6 with \|D_ETD(E_out) − D_BSE\| ≤ 0.15 % on the seeds where BSE was hand-centred | `etd15` (1.5 kV ETD) |
| BSE fails and the 1.5 kV ETD spread is > 0.15 % or its rim is noisier | `etd150` (15 kV ETD), if it passes the same two tests; otherwise `etd15`, with the spread entered in the error budget |

- Rejected: map at 1.5 kV ETD, then switch to 6 kV BSE for measurement. This changes hv after gun alignment, whose effect is unknown [G], and shifts the image by up to 3 µm [P]. It would cost a gun re-check and a re-centre.
- Any change to the recogniser made to pass BSE must be re-run on the lens-period and pillar-diameter replays before merge.

**2. No 120 µm approach view, and L1 is run at the measurement view.**
- The measurement field is 4-8× wider than the approach view.
- With blur ≈ 0.01 × defocus [G], the L1 residual class of 17-77 µm [P] gives 0.2-0.8 µm of blur, which is ≤ 1.2 px. A centrosymmetric beam does not move the 50 % point (§1).
- Refinement rounds and stigmation are therefore conditional on G5. The G5 limit (σ_beam ≤ 2 px) corresponds to roughly 100-175 µm of defocus by the blur model, which is larger than the residual expected after the 5-frame sweep.

**3. No sacrificial site.**
- No charging at these views [P].
- Two frames at 0.5-0.7 µm pixels deposit far less dose per area than the 8-10 µm close-ups that burned marks [P].
- G6 checks drift and brightness change.

**4. Whole lens in one frame, scale from the `pixel` readout.**
- Stage coordinates are used only offline, as an independent scale reference (§6 step 4).

### 3.1 Preprocess (each frame)

1. Convert to float64.
   - Measurement frames are native 1024x768.
   - Map, centring and focus frames at 512x384 are 2×2 block-averaged back to native resolution, because `/image` upsamples them.
2. Polarity: decide whether the disc is brighter or darker than the background, from the coarse mask (§3.2).
3. Background flattening:
   - Fit a 2nd-order surface to pixels with r > 1.12·R0 that belong to no other component, and subtract it.
   - Normalise by |median(disc) − median(background)|.
4. Isotropic Gaussian smooth, σ_s = 1.5 px.
   - This suppresses noise and pillar moiré: a 0.45 µm lattice [G] sampled at 0.68 µm aliases to periods of about 1.3 µm.
   - A symmetric kernel does not move a 50 % edge.

### 3.2 Coarse disc (shared lens recogniser; map, centring and measurement frames)

1. Smooth with σ = 6 px (3 native px on the map).
2. Threshold at the shared cutoff ladder of 35/25/15 % of the background-to-brightest range, because other objects can outshine the lens [P].
3. Morphological opening, radius 3 px, to drop thin outlines [P]. Fill holes.
4. Keep the largest component with circularity 4πA/P² ≥ 0.80 and bbox aspect ≥ 0.90.
5. Centre (x0, y0) = centroid; R0 = √(A/π).
6. On the map, require 50 µm ≤ R0 ≤ 400 µm; otherwise try the next candidate.
7. An empty or noise-only map must return nothing.

Heavy smoothing removed the 35 µm centre error seen before [P].

### 3.3 Rim points: erf step with an inside slope

**1. Rays.** Cast 720 rays at 0.5° steps from (x0, y0). Sample the smoothed image along r ∈ [0.85·R0, 1.15·R0] at 0.25 px steps, bilinear.

**2. Candidates.**
- Derivative of Gaussian along each ray, σ_d = 2 px.
- A candidate is an extremum with the disc→background sign and |amplitude| ≥ 4× noise.
- Noise = 1.4826·MAD of the derivative on the outer segment.

**3. Outermost first.** Take the outermost candidate whose amplitude is at least 0.35× the median of all rays' outermost-candidate amplitudes. This stops lock-on to inner zone rings or moiré and ignores faint specks.

**4. Outside-window check.**
- Pixels in [r_e + 4, r_e + 14] px must have a mean within 3σ of the global background and a std ≤ 1.5× the background std.
- Otherwise the ray is dropped. This removes rays that hit the test lattice, the cross or dust.

**5. Sub-pixel model with graded inside level.** A metalens has graded fill and narrow outer zones, so the level inside the rim is not flat [G].
- Model:
  `I(r) = B + (P(r) − B) · ½·erfc((r − r_e)/(√2·σ))`, with `P(r) = L + m·(r − r_e)`.
  - B is the flat substrate level outside; the background was flattened in §3.1.
  - L is the inner level extrapolated to the edge; m is the inside slope.
- Window: r ∈ [r_e − 6, r_e + 10] px. The inside part is kept to 6 px (3-4 µm) so the fit does not cross into the next zone inward.
- Initial values:
  - L₀ = median of I over r ∈ [r_e − 6, r_e − 3] px, the first 3-6 px inside the edge;
  - m₀ = 0;
  - B₀ = median over [r_e + 4, r_e + 10];
  - r_e and σ from the DoG peak.
- Fit (B, L, m, r_e, σ) by Levenberg-Marquardt.
- Constraint |m| ≤ |L − B|/6 per px: the inner level may change by at most 100 % across the window. A fit pinned at that bound is flagged as zone-crossing and the ray is dropped.
- The 50 % edge is at (P(r_e) + B)/2 = (L + B)/2, which is r_e by construction.
- Also store r_25, r_75, σ and m.
- For ETD (`etd15` or `etd150`), call the shared edge estimator on the same ray to get E_out, E_pk and E_in. The submitted edge is E_out [G]. All four positions are logged under every setting.

**6. Accept a ray if all hold:**
- the fit converged;
- |r_e − DoG peak| < 2 px;
- 0.3 ≤ σ ≤ 5 px;
- (L − B) has the expected sign and is ≥ 5 noise σ;
- m is not at its bound.

**7. Expected yield.** At least 600 valid rays of 720.

**8. Model audit.** Every ray is also fitted with m fixed at 0. The median of (r_e(m free) − r_e(m = 0)) is logged as `slope_shift_px`. A value above 0.5 px means the flat-plateau model would have biased D by about 0.15 % or more. Seeing this offline justifies the slope term; seeing it live is only logged.

### 3.4 Fit

1. Start with a Pratt algebraic circle, then a geometric LM fit on (xc, yc, R).
2. Reject points with residual > max(3·1.4826·MAD, 1.5 px) and refit, up to 3 iterations. If more than 15 % would be rejected, run RANSAC first (500 three-point circles, 1.5 px inlier band).
3. Fitzgibbon direct ellipse fit on the inliers gives a, b, θ and axis ratio k = a/b.
4. Arc coverage: the largest angular gap among inliers must be ≤ 30°.
5. Second estimator: azimuthal average about (xc, yc) in 0.25 px bins over [R − 20, R + 20] px, fitted with the same slope-erf model (inside window 6 px). This gives R_prof.
6. **Residual check against the geometry fits.**
   - Inlier rim RMS in µm should be close to the 0.25 µm Varrun measured on the same lenses [P], plus our point noise of about 0.3 px.
   - Expected value: about 0.3 µm (0.4-0.6 px at 0.5-0.7 µm per px). Gate G7: ≤ 0.45 µm.
   - A much larger RMS means ring hopping or a model failure.
7. Per-frame diameter in px: D_px = 2·√(a·b).
   - Equal to 2R within 0.01 % for k ≤ 1.006.
   - To first order it halves any x/y scale anisotropy.
   - 2R, 2a, 2b and θ are also logged.

### 3.5 Scale, geometry and the final number

1. **Pixel size.** p = the `pixel` readout, read at least one frame after the mag change.
   - Cross-check against hfw/1024 and 0.127/mag/1024.
   - A mismatch above 0.1 % is logged, and the readout wins.
2. **Tilt.** The readout must be ≤ 0.02 rad, so cos ≥ 0.9998. No correction is applied. Stage rotation is irrelevant for a circle.
3. **Anisotropy.** If the offline calibration (§6 step 5) finds a y/x scale ratio s with |s − 1| > 0.05 % in this mag range, divide the rim-point y coordinates by s before fitting. The value of s is stored per mag band in `config.py`.
4. **Combine frames.**
   - D_A = D_px,A · p_A and D_B = D_px,B · p_B.
   - If they agree within 0.25 %, D = mean(D_A, D_B).
   - Otherwise take frame C at hfw_A and submit the median of A, B and C.
5. **Final check.** Assert 9.3e-5 m < D < 1.31e-3 m, then submit D in metres.

### 3.6 Coarse estimate D_map (same code path)

- §3.3-3.4 run on the map frame at native 512x384 (2.48 µm/px), with σ_d = 1.5 native px and 360 rays.
- Defocus blur is symmetric, so this should land within about 1 % [G].
- Uses:
  - choosing hfw_A;
  - the G8 cross-check (agreement within 2 %);
  - fallback rung 3.

### 3.7 Focus metric (shared L1, step 6)

- The shared row-split sharpness S on native-decimated frames: horizontal derivative, odd-row × even-row product [P method]. The left and right rim arcs supply the vertical edges.
- Per frame, also the median slope-erf σ on 90 rays around 0° and 180°. This is logged and used by G5.
- Vertex from a parabola fit over all readings. Using only the last round failed under charge drift before [P].

## 4. Error budget

| Source | Size (µm on D ≈ 390) | % | Basis |
|---|---|---|---|
| `pixel` readout vs true scale | ≤ 0.4 before the offline check, ≤ 0.2 after | ≤ 0.10 (budget 0.20) | [G]; stage-coordinate reference, §6 |
| Scan anisotropy or distortion at mag 170-250 | ≤ 0.4 | ≤ 0.10 | [G]; √(ab) halves it; gate k ≤ 1.006 |
| Edge convention (pillar envelope) | ≤ 0.2 | ≤ 0.05 | (p − d)/2, lattice proxy [G] |
| Graded inside level or narrow outer zone, with slope term | ≤ 0.2 | ≤ 0.05 | [G]; without it up to about 0.6 µm; `slope_shift_px` audit; synthetic test §6 |
| Blur mixing zones into the step | ≤ 0.3 | ≤ 0.08 | [G]; G5 σ_beam ≤ 2 px; inside window limited to 6 px |
| Setting bias (ETD bloom), only if `LENS_BEAM ≠ start` | ≤ 0.6 | ≤ 0.15 | gated by the A/B spread, §3.0 |
| Curvature bias σ²/2R | < 0.01 | < 0.005 | geometry |
| Residual tilt ≤ 0.02 rad | ≤ 0.04 | ≤ 0.01 (with √ab) | geometry |
| Rim-point noise: about 0.5 px per point, about 500 independent points | 0.03 | 0.007 | residual 0.25 µm [P] |
| Detector clipping or nonlinearity | ≤ 0.2 | ≤ 0.05 | saturation gate |
| Drift or shift during a 1.2 s frame | ≤ 0.2 | ≤ 0.05 | [G]; no charging at these views [P]; A vs B check |
| Dust or outliers | ≤ 0.1 | ≤ 0.02 | MAD/RANSAC; scored runs have no dust |
| **RSS** | **≈ 0.9** (≈ 1.1 with ETD) | **≈ 0.23 %** (≈ 0.28 % with ETD) | vs tolerance 1 % (3.1-4.4 µm) |
| Gross: wrong object, inner-ring lock, cut disc, tilt not zeroed (−10 % on one axis) | 5-40 % | – | caught by G2, G3, G4, G7, G8; not in the RSS |

- Expected q ≈ 0.88 if q is linear in error [G].
- Scale dominates the budget, so the stage-coordinate check (§6 step 4) is the most valuable offline work after the beam A/B.

## 5. Submit gates and fallbacks

| Gate | Pass condition | On fail |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | Second align round. If the gun is still < 50 %, continue with dwell × 4 |
| G2 geometry | `tilt`, `rot`, `srot` readouts (after one frame) within 0.02 rad of 0 | Set again, wait one frame, re-read. Never continue with tilt ≠ 0, which costs 10 % on one axis |
| G3 identity | circularity ≥ 0.80; largest disc on the map; D in the soft band 280-480 µm, or a test-lattice square beside it | Outside the soft band: re-check the map for a larger disc. If none, accept and flag |
| G4 sampling | D_px ≥ 500; bbox margin ≥ 38 px on every side; ≥ 85 % valid rays; arc gap ≤ 30° | Cut disc: recentre (1 write) or hfw × 1.33 once. If the lens is near the stage limit and cannot be centred, fit the visible arc if coverage is ≥ 240°, and flag |
| G5 sharpness | median slope-erf σ ≤ 2.5 px on the 1.5-px-smoothed profile (σ_beam ≤ 2 px); S significance ≥ 10 | **Only now:** shared L1 refinement round, 3 frames at vertex ± 60 µm (3 writes, about 4 s), then retake A and B. If it still fails and σ_max/σ_min over angle is > 1.8: probe `stigX` and `stigY` at 0 and ±0.15 (4 frames), parabola on σ², then 2 focus frames at vertex ± 30 µm |
| G6 stability | saturation < 1 %; `charging` off; mean brightness A→B changes < 5 %; D_A and D_B agree within 0.25 % | Frame C at hfw_A, median of three. If charging is on: shared `levels()` once and retake. If still on, and `LENS_BEAM = start`: switch to 1.5 kV ETD, re-check gun transmission (free read), refocus with L1 and remeasure (about 25 s) |
| G7 precision | inlier rim RMS ≤ 0.45 µm and ≤ 0.8 px (expected about 0.3 µm, §3.4); standard error of R ≤ 0.05 % | Re-run §3.3 with outermost-first only and 2.5 MAD rejection. If still failing, retake frame A |
| G8 cross-check | \|R − R_prof\|/R ≤ 0.1 %; k ≤ 1.006; \|D − D_map\|/D ≤ 2 % | k > 1.006: re-read tilt and zero it if needed; if tilt is 0, take one frame at `srot = π/2` and average the two √(ab). k > 1.02: treat as a fit failure (cut rim or inner-ring lock) and redo §3.3 outermost-first. Large disagreement with D_map: check identity first |
| G9 plausibility | 93 µm < D < 1311 µm | Unit or harmonic slip: recompute. Otherwise use the next fallback rung |

**Policy**
- All gates pass: submit immediately.
- A gate fails, t < 150 s, fewer than 2 repairs done, and writes < 130: repair that gate only.
- Otherwise submit the best available rung:
  1. Gated D.
  2. Ungated D from frames A and B.
  3. D_map.
  4. Median of the sandbox range, 389 µm. A low chance of being right, but not zero.

**Locate failure**
- One map retry with the other detector (1 write), at the same hv.
- Then go to the largest roundish blob and mark the result low confidence.

**Submit safety**
- Never auto-retry `submit`. On a timeout, read the run status first.

**Team hedge**
- A second operator may run only a pre-registered alternative:
  - the next `LENS_BEAM` value from the §3.0 table; or
  - the x-axis diameter instead of √(ab), if the anisotropy check was inconclusive.
- Values from a teammate's run are never used.

## 6. Offline validation

**1. Beam A/B: run first, before the measurement code is finalised.**
- Sandbox, dev seeds 1, 2, 3, 4, 6, 7, from `apply_challenge_start`.
- Take mag-100 maps at 6 kV BSE, 1.5 kV ETD and 15 kV ETD.
- Run the shared lens recogniser on each and compare with hand-checked centres.
- At the measurement view, compare rim RMS and D under each setting.
- Apply the §3.0 decision table and commit `LENS_BEAM` with the numbers in the PR.
- Re-run the lens-period and pillar-diameter replays on any recogniser change: no regressions allowed.

**2. Synthetic unit tests**, independent of the fake scene. The fake's +0.4 % with a threshold method [F] proves nothing about a disc of sub-pixel pillars. Render:
- a 620 px disc of sub-pixel pillars with radially varying fill;
- an outermost zone 2-8 px wide at 25-40 % of the interior contrast, with the next zone inward at a different level (graded inside);
- Gaussian blur of 0.5-3 px, Poisson noise and a plane gradient;
- dust blobs, and a 60 µm lattice square 20 px outside the rim;
- one case with the rim cut by the frame, and one ellipse with k = 1.01;
- for ETD, an added bloom ridge on the outer flank.

Pass criteria:
- R within 0.05 % with the slope model.
- The flat-plateau model shows the expected bias on graded cases. This confirms the slope term is needed and that `slope_shift_px` detects it.
- Rays that hit the lattice or dust are rejected.
- G4 and G8 trigger exactly on the cut and elliptical cases.

**3. Replay corpus.** Full pipeline runs on the six dev seeds, saving every frame, readout, time and write count.

**4. References.** None of these is ground truth.
- (a) Varrun's 2R values (§1).
- (b) Autos-based repeat: our measurement after sandbox `autoFocus` and `autoStig` at the same view.
- (c) Stage-coordinate diameter, focused at hfw 40 µm:
  - at 8 angles, detect the rim point, drive it within 20 µm of the frame centre, and record stage position plus pixel offset;
  - fit a circle to the 8 points to get D_stage.
  - With offsets ≤ 20 µm the pixel-scale error is negligible, so this tests the `pixel` scale against the stage scale.

**5. Calibration.**
- Stage shift at mag 200: ±200 µm in x and y, cross-correlate, compare with the readout `pixel`. Pass within 0.1 %.
- Isotropy: the same lens at srot 0, 45° and 90°. Pass if the √(ab) spread is ≤ 0.1 % and k ≤ 1.003.
- Magnification: hfw = 1.4, 1.65 and 2.0 × D. Pass if the spread is ≤ 0.15 %.

**6. Rim-model check.**
- On replays, the inlier rim RMS must be 0.15-0.40 µm on every seed, close to the 0.25 µm of the geometry fits [P].
- Log `slope_shift_px` per seed.

**7. Go-live gate.**
- 6/6 dev seeds within 0.5 % of reference (a) and within 0.3 % of (c).
- All gates pass unaided.
- Median t ≤ 90 s, maximum ≤ 150 s, writes ≤ 70.
- Fault injection passes: read timeouts, 503, frozen panel.
- Then one untouched check on holdout seeds 5 and 10.
- If our value differs from Varrun's by a consistent factor across seeds, stop and resolve scale or definition before going live.

## 7. Open questions

**Open**
- Accuracy of the `pixel` readout at mag 170-250, and scan isotropy or distortion at low mag (§6 step 5). This is the dominant error term.
- Outcome of the beam A/B: does the lens recogniser work on 6 kV BSE maps, and how large is the ETD E_out offset from the BSE 50 % point?
- Do the outermost zones on some seeds have very small pillars, so weak rim contrast? Below 0.35× the typical rim amplitude, the outermost-first threshold must be lowered.
- Does the organisers' "outside diameter" match Varrun's fitted boundary? Is there an outer ring or frame around the pillar field?
- Is the focus optimum near `stage.wd`? There is one data point [G]. If not, the shared L1 fallback costs 5 frames.
- Does a multi-control `set` count as one write, and does `mag` snap to discrete values? `pixel` is always read after setting.
- How accurate is the stage scale? Reference (c) assumes it.
- Map frame positions (0, ±0.3 mm), and whether the lens on the scored seed can be centred within ±580 µm of travel.

**Notes on the review: all four points are accepted, with two clarifications on implementation**
- **Point 2.** At σ up to 2.5 px, the 3-6 px inside window still contains some of the step. "Plateau from 3-6 px inside" is therefore the initial value L₀ and the inner limit of the fit window. The final L comes from the joint slope-erf fit, not from a raw mean, which would bias the 50 % point outward by about 0.1-0.2 px at σ = 2.5 px.
- **Point 4.** Running the shared L1 at the measurement view, with `refine_rounds=0` by default, is a parameter choice, not new code. The refinement round is the shared routine's own refine step, triggered by G5.
