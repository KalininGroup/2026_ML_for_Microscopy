# um-pic-cladding: ratio of the cladding-window oxide wall height to the SiN waveguide block height, both measured from the buried-oxide floor (dimensionless)

Evidence tags follow the playbook. **[P]** means measured live in the previous sandbox. **[F]** means seen only on the fake instrument. **[G]** means a guess, to be checked offline before the scored run.

**Build prerequisite (review).** No code for the wall identification (§3.5) or the occlusion checks (§3.6) is written until someone has looked at tilted frames of the cladding window on two photonic dev seeds (§6 step 0). Everything below about which walls are visible is an assumption until then.

## 1. What is measured

**Measurand.** The answer is R = h_O / h_S, a bare ratio.

- **h_O** is the vertical height of the cladding-oxide wall that bounds the cladding window. It runs from the window floor, which is the buried oxide (BOX), up to the top surface of the cladding.
- **h_S** is the vertical height of the silicon-nitride waveguide block inside the same window. It runs from the same BOX floor up to the block's top surface.
- **Common base.** Both feet stand on the one BOX floor. The oxide step is at the window boundary, and the nitride step is at the boundary of the block inside the window [G, to be confirmed by §6 step 0].
- **Swapping O and S inverts the answer,** so identity is gated (G3).

**Which edges.**
- Each height runs from the geometric top edge (where the top surface meets the wall face) to the geometric foot (where the face meets the floor).
- Both are taken on straight walls parallel to the block's long axis. The tapers are excluded, because the lessons' nitride label covers "block and tapers" [P].
- These are full step heights. Nothing is taken at mid-height.

**Edge convention** [G].
- Boundary positions come from a blurred step-plus-rim model fit, not from threshold crossings.
- The convention offset is removed in two stages:
  - subtract the same wall's tilt-0 band;
  - subtract an offline-calibrated offset δ̂ (§3.1).
- E_out, E_pk and E_in are also logged at every boundary (playbook §7.5), so a second operator can switch convention without new code.

**Expected range.** Nothing has been measured on this target. The lessons give a recogniser that found the window live at 1.5 kV on seed 4 [P], and flat masks with no heights [P].
- Assumed heights: h_S 0.2–0.8 µm, h_O 1–3 µm, so R ≈ 1.5–6 [G, typical SiN photonics stacks]. R < 1 is not excluded.
- Plausibility window until offline data exists: 0.3–10 [G]. Afterwards it is 0.3–3× the dev-seed range (playbook G9).

**Tolerance.** 4 % relative on R. There is no tolerance in metres, because pixel size and sin θ cancel in the ratio.
- The error budget is dominated by the SiN band, the shorter of the two bands.
- At the planned sampling the SiN band is about 60 px. There, 4 % is 2.4 px, and the design target of tol/4 = 1 % is 0.6 px.
- With h_S = 0.3 µm [G], 4 % is 12 nm of true height.

## 2. Instrument plan

**Geometry used** [P, view rule measured on soimems seed 6]:

image = R(srot) · squash_y(cos θ) · R(rot) · (world + stage) + slide

- **Projection.** A point at height z is displaced along pre-srot y by z·sin θ.
- **Visible faces.** A wall parallel to pre-srot x that faces the viewer shows a band of width h·sin θ along pre-srot y.
- **Orientation.** srot = +π/2 puts that band along image x, with the edges vertical in the image. That is the orientation the row-split sharpness score needs [P].
- **Visible in one frame [G]:**
  - the far window wall, whose face points across the window toward the viewer;
  - the near long wall of the block.
- **Hidden:** the near window wall and the far block wall. They appear only as occluding top edges. Their shadows limit what is visible (§3.6).

**Fixed settings for the whole run.**

| Setting | Value | Evidence / reason |
|---|---|---|
| hv, detector | `HV_CLADDING`, ETD, set once in Stage 0 and never changed | hv changes shift the image by up to 3 µm [P] |
| Measurement tilt θ_m | 0.40 rad, never above the start tilt 0.405 (playbook safety rule [G]); may be lowered by the occlusion gate, floor 0.20 | sin = 0.389, cos = 0.921, tan = 0.423 |
| wd | never changed | safety |
| spot | 7 (start value) | spot 4 is an offline A/B test only [G] |
| Map and focus frames | res 512x384, dwell 6e-7 | fast |
| Measurement frames | res 1024x768, dwell 1.5e-6 (≈1.2 s), one frame per site, never two frames on one site | charging builds with every frame at tight views [P] |

**Choosing `HV_CLADDING` (review fix 4).** Chosen offline (§6 step 5) from {1.5 kV, 2.5 kV}, by charging and resolution at 2.5 and 5 µm hfw. The default is 1.5 kV until that test has run.

What the lessons show, none of it at the measurement view:
- 1.5 kV was flat over 8 frames at the grating test view, whose size was not recorded [P].
- 2.5 kV ETD was sharp with no charging at a 20 µm grating view [P].
- There was no charging at 100–240 µm views at 2.5–15 kV [P].

If neither voltage passes at 2.5 µm hfw, the minimum hfw_m (`HFW_M_MIN`) is raised to the smallest view that passed.

**Focus ladder (review fix 2).** The draft's ±4 µm sweep at 10 µm after L1 could not bracket the up-to-77–110 µm residual left by L1 [P], so the ladder covers tilt 0 as well as tilt θ.

Rule: each level's half-span is at least the previous level's worst residual. The metric is the edge σ² from the §3.4 fit where an edge is resolved, otherwise 1/S. The vertex is taken from all frames of the level [P: the last-round-only vertex failed under charge drift].

| Level | Where | hfw (pixel) | Centre ± half-span | Frames | Residual after [G] |
|---|---|---|---|---|---|
| L1 | tilt 0, window | 120 µm (117 nm) | `stage.wd` ± 300 µm | 5 + 3 + 3 | ≤ 80 µm [P: 13/16 within 77 µm] |
| L2 | tilt 0, window edges | 30 µm (29.3 nm) | F_L1 ± 80 µm | 3 | ≤ 15 µm |
| L3 | tilt 0, sacrificial stretch of wall | 10 µm (9.8 nm) | F_L2 ± 15 µm | 3 | ≤ 2 µm → F0 |
| Lt1 | tilt θ, window | 30 µm | F0 + Δz_pred ± 12 µm | 3 | ≤ 4 µm |
| Lt2 | tilt θ, sacrificial stretch | 10 µm | F_Lt1 ± 5 µm | 3 | ≤ 1 µm |
| Lt3 | tilt θ, sacrificial stretch | hfw_m | F_Lt2 ± 1.5 µm | 3 | ≤ 0.3 µm |
| Lb | tilt 0, sacrificial stretch | hfw_m | F0 ± 2.5 µm | 3 | ≤ 0.3 µm |

**Δz_pred.** The height change from the tilt and the slide-compensating move: Δz_tilt ≈ 84.5 µm·(1 − cos θ) = 6.7 µm at 0.40. The sign, and whether the 84.5 µm coefficient holds on photonic, are [G]. Combined uncertainty is taken as ±10 µm, which Lt1's ±12 µm covers.

**Extension rule** (every level). The parabola is accepted only if:
- the curvature has the right sign, and
- the vertex lies inside the sampled range shrunk by 15 % at each end.

Otherwise:
- add one frame one half-span beyond the best end (1 write), at most 2 extensions per level;
- if still unbracketed, go back to the previous level's hfw and repeat that level once around the current best focus;
- never move focus more than 2× the half-span from the level's start without a bracket.

**Where focus is valid on a tilted surface.**
- Focus is valid along one line only. The ROI for the metric is the band region.
- Sacrificial sites are displaced along the wall, which is the tilt axis, so focus transfers to the measurement sites unchanged.
- Each sacrificial site is ≥ 1.2× its own hfw from any measurement site.

**Step table.** hfw → mag = 0.127/hfw, pixel = hfw/1024. Writes assume a multi-control `set` is one write [G]. If the ledger counts per control, add about 20 writes (§7).

| # | Step | View | tilt / rot / srot | Frames | Writes | s |
|---|---|---|---|---|---|---|
| 0 | Normalise (playbook §3): schema, vacuum/beam, one set of tilt 0, rot 0, srot 0, bsX/bsY 0, hv `HV_CLADDING`, ETD, res 512x384, dwell 6e-7, mag 100 | 1.27 mm (1.24 µm) | 0/0/0 | 0 | 2 | 5 |
| 1 | Column align: gun → aperture → stig centre (playbook §4), G1. Re-read `gunTransmission` (free) | mag 100 | 0/0/0 | ~10 | 22 (cap 25) | 25 |
| 2 | Map: 2 frames at stage (0, ±0.3 mm) [G], stitch, cladding recogniser (small solid rectangle wider than tall, cutoff ladder 35/25/15 % [P]) | mag 100 | 0/0/0 | 2 | 2 | 5 |
| 3 | Move + mag (1). L1 (11) | 120 µm (1058, 117 nm) | 0/0/0 | 11 | 12 | 10 |
| 4 | Mag 30 µm (1). L2 at srot 0 (3), using the window's vertical edges. From the sharpest L2 frame: block axis φ, both gaps, both orientations, occlusion pre-selection (§3.2). One combined set of rot, srot = +π/2 and stage for centring (1); rotation is about the image centre [P model]. A verification frame doubles as the first L3 view; re-centre only if off by > 0.1·hfw (+1). The confirmation frame is dropped (review fix 3) | 30 µm (4233, 29.3 nm) | 0 / −φ (or −φ+π) / π/2 | 4 | 5 (+1) | 6 |
| 5 | Mag 10 µm + move to a sacrificial stretch along the chosen window wall (1). L3 (3) → F0. Stigmate only if G5a fails: fitted σ across x > 2 px (19.6 nm) at the L3 vertex. Probe stigX, stigY at ±0.15 (4), parabola on σ², set (1), refocus 2 frames (2) | 10 µm (12700, 9.8 nm) | 0 / set / π/2 | 3 (+6) | 4 (+7) | 5 (+8) |
| 6 | One combined set: tilt θ_m, slide compensation of 32.9 µm along pre-srot "up" through the inverse view rule, mag 30 µm (1). Read `touchAlarm`. Re-detect and centre (1). Lt1 (3) | 30 µm | 0.40 / set / π/2 | 4 | 5 | 6 |
| 7 | Mag 15 µm (1), layout frame. Identify the O and S bands (§3.5), coarse bands → coarse heights, occlusion gate G4b (§3.6), coarse ratio R_c (rung 3), choose hfw_m. If G4b fails: switch orientation or lower the tilt (+6) | 15 µm (8467, 14.6 nm) | 0.40 | 1 | 1 (+6) | 4 |
| 8 | Mag 10 µm + move to a sacrificial stretch along the wall (1). Lt2 (3) | 10 µm | 0.40 | 3 | 4 | 4 |
| 9 | Wall O: mag hfw_m + move to a sacrificial site (1). Lt3 (3). Two measurement frames at fresh sites, each 1.2·hfw_m further along the wall (2) | hfw_m | 0.40 | 5 | 6 | 8 |
| 10 | Wall S: one combined set of centring and predicted focus Δf_OS (1). Frame 1 doubles as the σ check (G5); on failure run a 3-frame parabola at a sacrificial site (+3). One more fresh site (1) | hfw_m | 0.40 | 2 (+3) | 2 (+3) | 5 |
| 11 | b0 at tilt 0: one combined set of tilt 0, reverse slide, focus F0, mag 15 µm (1). Re-detect and centre (1). Mag hfw_m + sacrificial site along wall O (1). Lb (3). Fresh O site (1), S site (1). Use fresh sites throughout | 15 µm → hfw_m | 0 / set / π/2 | 6 | 8 | 10 |
| 12 | Compute, gates, submit | | | 0 | 1 | 2 |
| | **Total, nominal** | | | **51** | **74** | **95 nominal, plan 165** |

**Δf_OS** in step 10 is the predicted focus offset between the O-band and S-band centres, computed from the layout frame: Δd = Δy·sin θ − Δz̄·cos θ. Δy is the separation in the tilt direction; Δz̄ = (h_O,c − h_S,c)/2. The sign is set by the §6 geometry test.

**Choosing hfw_m (step 7).** hfw_m = clamp(1024 · bS_c / 60, `HFW_M_MIN` (default 2.5 µm), 15 µm), where bS_c is the coarse projected SiN band in µm. The aim is a 60 px SiN band; the gate minimum is 40 px.
- Example [G]: h_S = 0.3 µm gives a 117 nm band, so hfw_m is clamped to 2.5 µm: mag 50 800, 2.4 nm pixel, band 48 px.
- **Merge rule:** if O band, gap and S band fit inside 0.7·hfw_m, steps 9 and 10 become one pair of frames. That saves 2 writes and about 5 s, and gives the ratio from one frame.
- **O band too long:** if the O band is longer than 0.8·hfw_m, wall O is measured at 2·hfw_m, and each band uses its own readout pixel.
- **Step 11 at two magnifications:** b0 for each wall is taken at the same magnification as that wall's tilted band, because δ may scale with pixel size (§3.1).

**Write budget (review fix 3).**

| Case | Writes |
|---|---|
| Nominal (74 non-merged, 72 merged) | 74 |
| Plus the most expensive single repair (stigmation, +7) | 81 |
| Plus stigmation, an occlusion re-tilt (+6) and one G6 fresh site (+2) | 89 |

All three stay under the playbook's planning figure of 90. Optional repairs stop at 130 writes, and nothing goes past 175 before submit.

**Time.**
- 95 s nominal from frame counts (about 0.7 s per fast focus step, about 1.8 s per measurement frame including settle) [G].
- Planned at 165 s. The lessons' lens-period and grating-pitch runs took 113–154 s [P], and this run has 14 more frames and two tilt changes.

| Deadline | Action |
|---|---|
| Target submit 180 s (Tier C) | |
| t > 230 s at the start of step 11 | Skip step 11; b0 from the offline prediction (rung 2) |
| Soft deadline 270 s | No more repairs |
| Hard deadline 420 s | Submit the best rung |
| Absolute 540 s | Submit whatever exists |

## 3. Measurement algorithm

**Deviations from the playbook, and why.**
1. **Tilt is non-zero for measurement.** The playbook allows this for heights (§2.1). Tilt is still zeroed in Stage 0 for map and locate.
2. **Pixel size and sin θ cancel in R.** Both bands are taken at the same θ and, by default, the same magnification. The readout pixel is logged and cross-checked only.
3. **A tilt-0 reference (step 11) plus an offline offset δ̂.** The single-view h = band/sin θ leaves the whole edge offset δ in the height: 2.57·δ·pix at 0.40. On a 60 px SiN band, δ = 3 px is 5 %, which already fails. The two-view form reduces this to 0.20·δ·pix (§3.1), and δ̂ removes most of the rest.
4. **No third live tilt.** Below 0.405 rad, cos θ only varies from 1 to 0.921. A fit of h, r and δ over live tilts is therefore nearly collinear in r and δ and amplifies noise badly. δ̂ is calibrated offline over 0–0.8 rad in the sandbox instead (§6 step 3) [G that this tilt is reachable there].
5. **Stigmation and fine focus at tilt 0 first,** where the surface is flat. At tilt the surface height changes by 0.42·hfw across the frame.
6. **Stigmation only if the σ gate fails** (review fix 3).
7. **G8 is redefined.** There is no period or x/y symmetry here. The cross-checks are occlusion parallax, coarse versus fine, and site-to-site agreement.
8. **The shared height code is used.** This is `height_from_tilt_series`, the same function as um-tilt-height (review fix 5).

**3.1 Geometry and formula.** Notation:
- bθ is a wall's fitted face band at tilt θ, in px.
- b0 is the same wall's band at tilt 0, at the same magnification.
- r is the wall's horizontal run, r = h·cot α for a wall at angle α.
- δ is the edge-convention offset in px.

For a viewer-facing wall: bθ = (h sin θ + r cos θ)/pix + δ, and b0 = r/pix + δ.

```
h = height_from_tilt_series([(0, b0, pix), (θ, bθ, pix)], delta=δ̂)
  = pix · (bθ − cosθ·b0 − (1 − cosθ)·δ̂) / sinθ
# Residual bias in h: pix · tan(θ/2) · (δ − δ̂) = 0.20·(δ − δ̂)·pix at θ = 0.40.
# The two-view pair (0, 0.40) leaves 0.2 of the convention offset (vs 2.57 for band/sinθ).
# With δ̂ = 0 that is 0.2·δ·pix; δ̂ from §6 step 3 shrinks it to 0.2·|δ − δ̂|·pix.

R = h_O / h_S          # pix and sinθ cancel at the same θ and magnification
```

**What `height_from_tilt_series` must do.**
- **Live mode** (two tilts): δ is fixed to the supplied δ̂, per material. The function returns h, r, the bias bound pix·tan(θ/2)·|δ̂ uncertainty|, and a flag if b0 < σ (b0 then poorly determined).
- **Offline mode** (≥ 5 tilts spanning ≥ 0.6 rad): fits h, r and δ jointly. It returns the fit residuals and the condition number, and refuses δ if the condition number exceeds 1e3 [G threshold].
- **Inputs:** θ from the tilt readout, read after a one-frame wait.
- **Units of δ̂:** nm or units of σ, whichever passes the two-magnification test in §6 step 4.

**3.2 Orientation and occlusion pre-selection** (step 4, tilt 0, srot 0, 29.3 nm pixel).
1. Find the block's long-axis angle φ to 0.1°: dominant gradient orientation over the block mask, refined by a Radon variance maximum over ±3°.
2. Measure both window-to-block gaps along the block normal, g_A and g_B.
3. There are two orientations, rot = −φ and rot = −φ + π (the sign is [G], settled in §6 step 1). Each makes one gap the near gap g_near and the other the far gap g_far.
   - g_near: between the visible block wall and the hidden window wall.
   - g_far: between the visible window wall and the hidden block wall.
4. Pick the orientation that maximises min(g_near / (1.5·R_p·tan θ_m), g_far / (1.5·tan θ_m)), with R_p = 3 [G]. The quantity is in units of h_S, i.e. the clearance in units of h_S. In practice this puts the visible block face on the wider-gap side.
5. Step 7 repeats the test with measured coarse heights (§3.6).
6. Rotation is about the image centre [P model]. Re-centre if the verification frame is off by > 0.1·hfw.

**3.3 Profile extraction** (every frame, raw uint16, no thresholding).
1. **Wall angle.** Maximise profile variance over ±3° in 0.05° steps, inside a strip ±0.15·hfw around the predicted band.
2. **Shear and select rows.** Shear rows by their sub-pixel offset using linear interpolation. Fit a line to the per-row DoG edge positions and drop rows with residual > 1 px. This removes tapers, dust and defects.
3. **Row-blocks.** Split the kept rows into 8 equal row-blocks and average each into a profile P_k(u).
4. **Skew.** Multiply distances by cos(skew); this is ≤ 0.02 % at 1°.

**3.4 Band model fit.** u runs from the top surface toward the floor. Fit by Levenberg–Marquardt:

```
P(u) = [ T·1(u<a) ⊛ G_σa ] + [ (W + k·(u−a))·1(a≤u<b) ] + [ F·1(u≥b) ⊛ G_σb ]   (piecewise-blurred step)
       + A·exp(−(u−a)²/2w²)          [top-edge rim]
       − D·exp(−(u−b)²/2σb²)         [foot shadow, kept only if AIC improves]
```

- **Separate blur at top and foot (σ_a, σ_b).** At tilt, top and foot differ in depth by h·cos θ. For h_O = 2 µm that is 1.8 µm, or about 7 px of blur difference at 2.4 nm [G blur model]. Focus is set to the band's mid-depth.
- **Fit window:** [a₀ − 10 px − 4σ₀, b₀ + 10 px + 4σ₀]. a₀ and b₀ are the strongest opposite-sign DoG extrema (σ = 1.5 px) bracketing the bright structure.
- **Constraints:** b ≥ a, σ ≥ 0.5 px, w ≥ σ_a.
- **Output:** band = b − a in px. Also logged on the smoothed profile: E_out, E_pk, E_in, and the foot half-max.
- **Tilt-0 frames:** the same model gives b0. If b0 < max(σ_a, σ_b), the flag in §3.1 is raised and G7 widens SE(b0) to 0.5 px.
- **Unresolved band:** if b − a < 2σ at tilt, zoom once to hfw_m/2 (not below `HFW_M_MIN`). Otherwise go down the ladder.

**3.5 Identification** [assumption, pending the §6 step 0 look-see]. Done in the step-7 layout frame and re-checked in every fine frame.
- **Visible versus hidden:**
  - visible face band: bθ ≥ b0_coarse + 3 px at 14.6 nm;
  - hidden wall: one sharp occluding edge, band ≤ b0 + 1 px.
  - This also settles the sign of the tilt direction empirically.
- **O band:** the visible step whose top side is the region outside the tilt-0 window outline.
- **S band:** the visible step whose top side is the block.
- **Floor check (G3):** the mean intensity next to each foot agrees within 10 %. The floor is continuous from the O foot to the occluding edge of the hidden block wall, and from the S foot to the occluding edge of the hidden window wall.

**3.6 Occlusion checks** (new, review fix 1).

A hidden wall of height h shadows a horizontal strip of floor h·tan θ long behind its top edge, as seen by the beam. A point on the visible block face at height z, a distance g_near from the hidden near window wall, is visible only if z ≥ h_O − g_near·cot θ.

The S foot is visible only if g_near ≥ h_O·tan θ. That is 0.42–1.27 µm for h_O = 1–3 µm at 0.40. If the gap is smaller, the SiN band is cut short and **R comes out too large.**

Symmetrically, the O foot is visible only if g_far ≥ h_S·tan θ.

**Geometric test (G4b, step 7).** With coarse heights h_O,c and h_S,c from the layout frame (via §3.1 with coarse b0 from step 4), both must hold:
- g_near ≥ 1.5·h_O,c·tan θ;
- g_far ≥ 1.5·h_S,c·tan θ.

The 1.5 factor leaves visible floor beyond each foot for the foot fit and for parallax.

**Image test (G4b, every fine frame).** The fitted foot b is followed by a floor plateau of at least 10 px + 4σ_b before the next occluding top edge, which is a sharp dark-to-bright step. The plateau is flat to within the floor noise.

**Repair**, in this order:
1. If the other orientation passes both geometric tests, switch rot by π: rot (1), re-centre (1), Lt1 (3), layout (1), so +6.
2. Otherwise lower the tilt of both bands to θ' = min over the two tests of atan(g / (1.5·h_c)), if θ' ≥ 0.20, with the same +6 writes. R stays same-θ, so sin θ still cancels.
   - The two-view convention bias shrinks to tan(θ'/2)·δ.
   - The tilted band shrinks by sin θ'/sin θ_m, so hfw_m is recomputed.
3. If θ' < 0.20 in both orientations, use rung 4 for the clipped wall (§5): its height from far-side parallax (§3.8).

**3.7 Combine.**
- **Per wall:** 8 row-blocks × 2 frames = 16 band estimates. Take the median, with SE = 1.4826·MAD/√16. b0 uses 8 estimates from 1 frame.
- **R:** computed by §3.1 with SEs propagated, including the δ̂ uncertainty × (1 − cos θ).
- **Logged plausibility for h_O and h_S** [G]: h_S 0.05–2 µm, h_O 0.1–10 µm.

**3.8 Independent cross-check: occlusion parallax.**
- **h_S, far side.** At tilt 0, g_far is measured between the visible window wall line and the hidden block wall. At θ, D_far is the distance from the O-band foot b to the block's occluding top edge. Then h_S·sin θ = g_far·cos θ − D_far, in px at the same magnification.
- **h_O, near side.** Likewise h_O·sin θ = g_near·cos θ − D_near, from the S foot to the occluding top edge of the hidden window wall.
- This gives R_par from edges other than those used for R. It needs both gaps within 0.8·hfw_m, or within 2·hfw_m using the 15 µm frames.
- G4b guarantees the plateaus needed for D_far and D_near.

**3.9 Output.** Assert 0.3 ≤ R ≤ 10 [G] (tightened after offline runs) and that R is finite. Submit `value = R`, dimensionless.

## 4. Error budget

The design target is ≤ 1 % total (tol/4). The figures assume the SiN band ≈ 60 px, the O band ≈ 60·R px, and θ = 0.40.

| Source | Size on R | Basis |
|---|---|---|
| Edge-fit noise, 0.1 px per boundary, 16 estimates per wall | 0.2 % | [G] |
| b0 noise: 0.15 px resolved, 0.5 px if b0 < σ; × cos θ | 0.2–0.8 % (SiN) | [G]; the Lb focus level exists to keep b0 resolved |
| Convention residual (1 − cos θ)·(δ − δ̂): δ̂ known to ±1 px | 0.13 % | §3.1; **0.4 % with δ̂ = 0 and δ = 3 px; ≈ 5 % without b0** |
| Rim mismatch, tilted vs flat (δθ ≠ δ0), ≈ 0.5 px | 0.8 % (SiN), 0.2 % (O) | [G]; checked by the wide-tilt fit residuals (§6 step 3) |
| Occlusion of a foot | 0 after G4b; up to tens of % without it, always biasing R high | §3.6 geometry |
| Different wall slopes | removed by the r term | geometry |
| Tilt readout error 0.005 rad | < 0.05 % (sin θ cancels; enters only via cos θ·b0) | [P view rule], [G precision] |
| Pixel calibration | 0 at the same magnification; 0.1 % if two magnifications | playbook §8.1 |
| Wall misalignment ≤ 1° to the tilt axis | < 0.02 % | geometry |
| Depth across a band (separate σ_a, σ_b; focus at mid-depth ±0.3 µm) | 0.3 % | [G blur model] |
| Charging drift (G6: < 5 % brightness, < 1 px shift) | 0.5 % | [G], hv from §6 step 5 |
| Dose growth, one frame per site at low kV | ≤ 0.3 % | [P] no growth at 2.5 kV on MEMS |
| Floor not at one level at both feet (over-etch) | unknown, 0–3 % | [G]; the G3 floor check catches only gross cases |
| **RSS** | **≈ 1.1 % (resolved b0) to 1.4 % (b0 < σ); ≈ 3.3 % if the floor term is at its worst** | q ≈ 0.83–0.86 [G, q linear] |

The two largest risks are both outside what the live checks can see:
- the rim mismatch on the short SiN band;
- unknown floor geometry.

§6 steps 0, 3 and 4 target both. The occlusion bias is the largest **gateable** risk, and G4b removes it.

## 5. Submit gates and fallbacks

| Gate | Pass condition | On fail (t < 270 s, ≤ 2 repairs) |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | Second align round; below 50 %, continue with 4× dwell |
| G2 geometry | tilt readout θ ± 0.02 (0 ± 0.02 in step 11); srot π/2 ± 0.02; walls vertical in the image within 1°; `touchAlarm` = 0 | Re-set (1 write). On a touch alarm, drop to tilt 0.30, keep the same-θ formula, log it |
| G3 identity | window recognised; block inside it; O and S identified per §3.5; floor intensities at both feet within 10 %; R > 0 | Back to 30 µm, re-identify; try the other orientation if it also passes G4b |
| G4a sampling | SiN band ≥ 40 px; O band ≥ 40 px and ≤ 0.8·hfw; ≥ 400 straight rows per wall; ≥ 1.2·hfw of straight wall per fresh site | Change hfw per §2. At `HFW_M_MIN` or max mag, accept ≥ 25 px with confidence × 0.7. If the wall is too short, use site spacing 1.0·hfw |
| **G4b occlusion** | g_near ≥ 1.5·h_O,c·tan θ and g_far ≥ 1.5·h_S,c·tan θ; floor plateau ≥ 10 px + 4σ after each foot in every fine frame | Switch orientation (+6), else lower the tilt to θ' ≥ 0.20 (+6), else rung 4 for the clipped wall |
| G5a stig | σ across x ≤ 2 px at the L3 vertex | Stigmate (+7, step 5) |
| G5 sharpness | σ_a, σ_b ≤ 3 px and ≤ 0.1·SiN band; S significance ≥ 10 | 3-frame parabola at a sacrificial site along the wall (+3), re-measure at a fresh site |
| G6 stability | saturated < 1 %; `charging` off; brightness change between a wall's two frames < 5 %; registration shift < 1 px; the two frames' bands agree within 1.5 % | New fresh site ≥ 1.2·hfw along the wall (+2); if repeated, hfw × 1.5 |
| G7 precision | SE(R) ≤ 1 % | One more fresh-site frame per wall (+2, 3 s) |
| G8 cross-check | \|R − R_par\| ≤ max(1.3 %, 2.5·SE) when parallax is available; else \|R − R_c\| ≤ max(3 %, 2.5·SE(R_c)) | Recheck G3, G4b and the b0 frames; if still inconsistent, submit R with a confidence penalty |
| G9 plausibility | 0.3 ≤ R ≤ 10 [G], later 0.3–3× the dev range; heights in the §3.7 ranges | Swapped identity or wrong band: re-run step 7. Submit 1/R only if G3 proves a swap |

**Policy.** All gates pass → submit at once. Otherwise repair only the failing gate, within the soft deadline and retry limit, and then submit the best rung.

**Fallback ladder** (something is always submitted).
1. Gated fine R with live b0.
2. Fine R with b0 predicted from offline calibration (per-material b0 in nm, or in units of σ times the live σ). Used if step 11 was skipped or failed.
3. Coarse R_c from the 15 µm layout frame, with b0 from the step-4 frame scaled by the pixel ratio.
4. R_par, or a mixed estimate: one height from its band, the other from parallax. Used when one band is clipped (G4b) or unresolved.
5. Median R over the dev seeds, if §6 shows it constant across seeds. Window positions repeat across the six sandbox seeds [P]; heights are unknown.

**Only one band resolved.**
- SiN band unresolved even at `HFW_M_MIN`: h_S from parallax (rung 4), otherwise rung 5.
- O band lost (top washed out, or clipped): h_O from near-side parallax.

**Team hedge** (playbook §1). A second operator runs only after a logged failure has been diagnosed offline, or with a pre-registered alternative: rung-2 b0, δ̂ = 0, or E_out bands. Values from a scored run are never reused.

## 6. Offline validation

All runs use photonic dev seeds 1–4, 6, 7 in the sandbox. Full runs use `apply_challenge_start`, and every frame and readout is saved to the replay corpus. Nothing is tuned on seeds divisible by 5.

**0. Look-see before any code** (review). On two dev seeds, by hand, with the sandbox autos for focus and stig, take tilt-0.40 frames of the window in both orientations at 15 µm and about 3 µm hfw. Record:
- which walls show faces;
- whether faces, rims and shadows are rendered;
- whether the "oxide wall" is the window perimeter or a ridge;
- whether the floor is BOX at both feet and continuous;
- gaps compared with h·tan θ;
- straight wall lengths.

§3.5 and §3.6 are written, or rewritten, only after this.

**1. Geometry tests.**
- rot sign and rotation about the image centre.
- Stage-move inverse at srot π/2 and tilt 0.40: centring error < 0.05·hfw.
- The 84.5 µm·sin θ slide on photonic: within 2 µm.
- Δz_tilt and its sign: predicted within 3 µm, which keeps Lt1's ±12 µm safe.
- Sign of Δf_OS.

**2. Synthetic profile tests.** Rendered step + rim + shadow profiles with known h, slope, σ_a ≠ σ_b and noise.
- §3.4 plus `height_from_tilt_series` must recover R within 0.5 % for σ ≤ 3 px and SiN band ≥ 40 px.
- Synthetic partial occlusion of the S foot must trip G4b's image test.
- The fake instrument's tilt model is wrong [P] and is not used.

**3. Wide-tilt reference and δ̂.**
- Per seed, with autos at `HV_CLADDING`, a tilt series θ = 0, 0.2, 0.4, 0.6, 0.8 [G that 0.8 rad is reachable in the sandbox; watch `wdMin`] at hfw_m, for each wall.
- `height_from_tilt_series` in offline mode gives h, r and δ per material. R_ref = h_O/h_S is independent of δ.
- The other orientation, using the other wall pair, must agree within 1 %.
- Fit residuals > 0.3 px mean δ depends on θ (rim mismatch); record its size for §4.

**4. Invariance.**
- The live two-view h (with δ̂) must agree with the wide-tilt h within 1 % at θ = 0.25–0.40.
- It must agree at hfw_m and 2·hfw_m. Whether δ is constant in nm or in σ decides the units of δ̂.
- It must agree at 1.5 and 2.5 kV.
- The step-11-skipped path (rung 2) must stay within 2 %.

**5. Beam test at 2.5 and 5 µm hfw** (review fix 4).
- 1.5 kV and 2.5 kV ETD, 6 frames on one spot at tilt 0.40.
- Pass: brightness change < 5 %, `charging` off, band constant within 0.5 %, σ ≤ 3 px.
- Among the passing voltages, pick the one with the smallest SE(R). Write `HV_CLADDING` and `HFW_M_MIN` to config.
- A/B spot 7 against spot 4 on σ and SNR.

**6. Occlusion gate.** Offline, pick an orientation or tilt where G4b predicts a clipped foot. Confirm that the band shortens and R rises by the predicted amount, and that the live gate trips.

**7. Focus ladder.**
- In start-state runs, compare the residual after every level with the sandbox autoFocus at the same site and tilt.
- Each residual must be within the next level's half-span on 6/6 seeds, with ≤ 1 extension per run on average.

**8. Go-live criterion.**
- 6 dev seeds from the start state: R within 2 % (tol/2) of R_ref, all gates pass with no manual input.
- Median time ≤ 180 s, maximum ≤ 270 s; writes ≤ 95; zero touch alarms.
- Rungs 2 and 3 within 4 % of R_ref on ≥ 5/6 seeds.
- Then one untouched run each on holdout seeds 5 and 10, to the same criterion.
- The scored run needs team agreement, `--live --i-mean-it` and both prompts.

## 7. Open questions

**Review response.** All five points and the build prerequisite are accepted; there are no disagreements.
- **Beyond fix 2:** the focus ladder now also covers tilt 0. The draft's ±4 µm sweep at 10 µm after L1 had the same bracketing flaw.
- **Beyond fix 5:** a third live tilt was considered and rejected. Below 0.405 rad, cos θ varies by only 8 %, so r and δ cannot be separated live. That is why δ̂ is calibrated offline over a wide tilt range.

**Sandbox experiments still needed.**
- **The look-see (§6 step 0):** wall identity, rendered faces, whether the floor is BOX at both feet. If the floor is a partial etch, "from the buried oxide" needs a parallax to a known BOX feature, which is not designed.
- **Real heights and gaps,** and therefore hfw_m, max usable mag, and how often G4b forces a re-tilt.
- **Charging and resolution at 2.5–5 µm hfw** at 1.5 and 2.5 kV, at tilt (§6 step 5).
- **Whether gun alignment holds** after setting hv in Stage 0 before the gun step. Lessons aligned at the start hv and then changed to 1.5 kV and still measured [P].
- **Multi-control `set` = one write?** If not, about +20 writes, still under 130.
- **Tilt safety:** whether tilt 0.40 is touch-alarm safe at wd 9.3 mm, and whether 0.8 rad is reachable in the sandbox for the δ̂ calibration.
- **Straight wall length:** whether the window and block offer ≥ 25 µm of straight wall for sacrificial plus fresh sites.
- **b0-first variant:** if dev-seed heights vary by ≤ ±30 %, fix hfw_m in config and take b0 at tilt 0 before tilting. That removes the return tilt in step 11 (about 8 writes, 10 s). Decide after §6 step 3.

**Guesses register.**

| Guess | Used in |
|---|---|
| h_S 0.2–0.8 µm, h_O 1–3 µm, R_p = 3, plausibility window 0.3–10 | §1, §3.2, G9 |
| Edge precision 0.1 px; δ ≈ 3 px; rim mismatch 0.5 px | §4 |
| Blur ≈ 0.01 × defocus; ladder residuals per level | §2 ladder, §4 |
| Δz_tilt = 84.5 µm·(1 − cos θ), its sign, the slide coefficient on photonic | §2 steps 6, 10 |
| L1 centred on `stage.wd`; map frame centres (0, ±0.3 mm) | §2 steps 2–3 |
| Multi-control set = 1 write; frame overheads; 165 s plan | §2 budget |
| rot sign; rotation about the image centre | §3.2 |
| Spot 4 sharper than spot 7 | §6 step 5 |
| Tilt ≤ start value is safe; 0.8 rad reachable in the sandbox | §2, §6 step 3 |
| q linear between 1 and 0.5 | §4 |
| R constant across seeds (rung 5) | §5 |
| Condition-number threshold 1e3 | §3.1 |
