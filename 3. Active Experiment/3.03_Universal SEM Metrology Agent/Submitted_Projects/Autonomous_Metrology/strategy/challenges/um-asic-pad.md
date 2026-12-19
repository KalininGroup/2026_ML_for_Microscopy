# um-asic-pad: full side length of one square Al bond pad, out to the buried metal edge under the passivation (m)

## 1. What is measured

**Measurand.** The side length of one square aluminium bond pad, from outer metal edge to outer metal edge, in metres. The side includes the ring of metal that lies under the passivation.
- The side is measured perpendicular to a pair of opposite edges.
- The brief says the pad is square, so the two orthogonal sides are averaged.

**What it is not:**
- **The bright passivation opening.** This is the inner, brighter square. It is smaller than the measurand by twice the rim width. The start state (7.5 kV BSE) invites this miss: at 5 kV BSE only the bright square shows [P].
- **The lead.** It joins the pad on one side, and the reference geometry labels it as background [P]. In the seed images it sits below the pad at zero rotation [P]. The algorithm does not rely on which side it is on.
- **Any bounding box.** A box includes the lead and is inflated by residual rotation.

**Edge convention (default).** The outer metal edge is the 50 % point (erf centre, called E_step) of the intensity step from the rim plateau to the surrounding background.
- Any narrow bloom line at that step is fitted as a nuisance term and is not the edge.
- This is **[G]** and departs from the playbook default (E_out of a bright rim). The reasons are in section 3.
- E_step, E_pk, E_out and E_in of the outer edge, and the opening edge, are recorded in every run. The convention can then be switched without new code.

**Evidence that the rim is the measurand:**
- At 15 kV ETD a fainter border is visible around the bright pad [P]. This comes from one set of recordings (SAM log §10), not confirmed per seed.
- The team's reference geometry labels the full square including that border as `bond_pad`, fitted on six seeds [P]. The imaging settings used for those fits are not recorded.
- Rim visibility on every seed at 15 kV ETD is therefore not established. It is offline test 6.2, and it must pass before the default beam is fixed.

**Expected range.**
- Reference geometry fits on sandbox seeds 1, 2, 3, 4, 6, 7: 67.0, 70.0, 80.9, 62.1, 70.0, 80.9 µm [P]. These are fits, not ground truth.
- Working prior: 60-85 µm.
- G9 plausibility band (0.3-3× the range): 19-243 µm.

**Tolerance.** 1.5 % relative:
- 0.93 µm at 62 µm, 1.05 µm at 70 µm, 1.21 µm at 81 µm.
- Design target (tol/4): 0.23-0.30 µm total error.

## 2. Instrument plan

**Assumptions:**
- Writes are counted per control. Whether a multi-control set is one write is [G]; if it is, subtract about 15.
- Seconds assume no server stalls.
- Frame time is about pixels × dwell plus overhead.

| # | Step | Settings | Writes | s |
|---|---|---|---|---|
| 0 | **Normalise.** Read the schema (`res`/`detector` enums, `hv` max, `srot` range), `vacuum`, `beam`, `wd`, `wdMin`, `touchAlarm`, `frameTime`. Set geometry and beam. | `tilt=0, rot=0, srot=0, bsX=0, bsY=0`, **`hv=15000`, `detector=etd`** (pending test 6.2), `res=512x384`, `dwell=6e-7`, `mag=100` | 10 | 5 |
| 1 | **Column (playbook §4).** Gun first, then aperture, then stigmator centre. Wait one frame before every panel read [P]. Re-read `gunTransmission` (free) after any later hv change. | gun aligned at the measuring voltage | ≤ 24 | 20 |
| 2 | **Map.** Two frames at stage (0, ±0.3 mm) [G], joined into a stage map. Apply the **shared exposure rule** once (shared code). | mag 100, hfw 1.27 mm, native pixel 2.48 µm; a pad is 25-33 native px | 4 | 8 |
| 2b | **Locate fallback (only if step 3 finds no valid pad).** (1) Set `hv=7500`, `detector=bse`: the start beam, where pads were found live [P]. (2) Take a frame at the current stage position, move to the other map position, take a frame. (3) Run the recogniser. (4) Set `hv=15000`, `detector=etd`. (5) Read `gunTransmission` and the panel meters (free, one-frame wait). (6) If transmission < 90 %, run one gun round. (7) Step 5's re-detect-and-centre absorbs the hv image shift, up to 3 µm [P on photonic] (about 1 native px at mag 100). | | 5 (+≤ 8 if the gun round runs) | 10 (+6) |
| 3 | **Recognise and pick.** Shared `bond_pad` recogniser: cutoff ladder 35/25/15 %, thin outlines removed first [P]. A valid pad has aspect 0.85-1.15, a side of 19-243 µm, and a same-row neighbour. Choose pad **A** with neighbour **B** and store the A→B stage vector. Move to A. | approach view **hfw 160 µm (mag 794)**, 156 nm output pixel | 2 | 4 |
| 4 | **L1 focus on A: shared routine, shared defaults.** 5 frames over wd ± 300 µm, then 3 + 3, vertex from all readings [P]. Score = shared row-split sharpness, decimated to native res. If significance < 4 everywhere, do not move focus. This challenge supplies only the view and the score region (the pad's edges). | centred on `wd` = 9.047 mm [G: asic seed 2, this start, autoFocus 8.96 mm at 7.5 kV] | 11 | 11 |
| 5 | **Re-detect, centre, zoom.** Fit A's outer square at 160 µm and centre it. Set hfw_meas = clip(1.7·D_coarse, 105, 140) µm. Take one 512x384 check frame and measure outer-edge σ, margins and rim presence. | 62 µm pad: hfw 105 (mag 1210, 103 nm). 81 µm pad: hfw 138 (mag 920, 135 nm). The pad is always about 600 px across. | 2 | 4 |
| 6 | **Conditional L2 / stig on A.** Only if G5 fails: 3 frames at f ± 40 µm, parabola on σ², set. Only if σ_x/σ_y > 1.5: probe `stigX`/`stigY` at 0, ±0.15, parabola on σ² of the worse axis. | 512x384, dwell 6e-7 | 0-8 | 0-12 |
| 7 | **Measure A** (informational frame, ladder fallback). | **res 1024x768, dwell 2e-6** (about 1.6 s) | 2 | 3 |
| 8 | **Measure B (fresh pad).** Move by the A→B vector and take frame B1 at srot 0. If B's outer square is within 5 % of a frame edge, recentre (+1 write) and retake. Then set `srot=π/2` (or −π/2 if the schema range requires) and take frame B2. | same | 2-3 | 6 |
| 9 | **Compute, gate, submit.** | | 1 | 2 |
| | **Total, nominal / worst (L2 + recentre + fallback with gun round)** | | **58 / 80** | **63 / 91** |

**Limits:**
- Tier A: submit ≤ 90 s, soft deadline 150 s, hard deadline 420 s, absolute deadline 540 s.
- Writes: stop optional repairs at 130, never pass 175 before submit.
- Scale from the lessons: on this exact start state, align took 70 s and locate 87 s, both with server stalls [P].
- HTTP timeout about 10 s [G], with retries on read timeouts, which the old client did not retry [P]. Never auto-retry `submit`; on a timeout, read the run status first.

**Safety:**
- `wd` is never written.
- Tilt only goes down (0.422 → 0).
- Read `touchAlarm` after every stage or tilt change.

**Dose plan:**
- A takes all focus frames (11-19). B, the reported pad, gets only 2-3 measurement frames.
- MEMS fingers grew 3.11 → 3.57 µm over repeated frames at 15 kV [P on MEMS]. ASIC growth at 15 kV is unknown [G].
- No charging was seen on ASIC [P].

## 3. Measurement algorithm

### Deviations from the playbook, and why

1. **The measuring beam (15 kV ETD) is set in Stage 0, not kept from the start (7.5 kV BSE).**
   - The rim is invisible at 5 kV BSE [P]. Keeping the start beam risks measuring the opening.
   - Setting hv before the gun step avoids a second gun alignment.
   - A 15 kV map at mag 100 was never run live [G]. Step 2b falls back to the proven 7.5 kV BSE map.
2. **The approach view is 160 µm, not 120 µm.**
   - At 120 µm the frame is 90 µm tall, leaving 4.5 µm of margin around an 81 µm pad.
   - Region centring was 7-9 µm off [P], which would push the pad out of the frame.
3. **L2 fine focus is conditional, not mandatory.**
   - The playbook mandates L2 because a 1 µm grating was invisible at a 15 µm view after L1 [P].
   - Here the pixel is 100-135 nm and the measured edge is a step. A symmetric PSF does not move a step's 50 % point.
   - L1 on a pad reached 17-21 µm of autoFocus [P]. That is about 0.2 µm of blur under the playbook blur model [G].
   - G5 measures σ directly and triggers L2 when blur could couple the two nested edges.
4. **The default edge is E_step of a buried step, not E_out.**
   - E_out was derived from topographic bright rims on MEMS fingers [P].
   - The pad's outer metal edge is seen through the passivation as a level change. Any bloom on it more likely marks the passivation surface step, whose offset from the metal edge depends on passivation thickness [G].
   - E_step does not move with blur or interaction-volume width. Offline test 6.4(a) checks exactly that.
5. **The profile is reduced in short strips along each edge, not by averaging a whole row band.**
   - A square has four edges, and the lead breaks the invariance along one of them.
   - This is still the OPM reduce-to-1-D step, done locally.

### Shared code this challenge contributes and uses

**`fit_edge` (contributed: the shared edge fit for all 16 challenges).** It fits a 1-D profile with a model of one or two nested erf steps plus optional Gaussian bloom terms:

I(s) = L0 + Σ_j ΔL_j·Φ((e_j − s)/σ_j) + Σ_j a_j·exp(−(s − m_j)²/(2w_j²))

- j = 1 or 2 steps. Bloom positions are bounded within ±3σ_j of their step, with w_j ≤ 4 px.
- Levenberg-Marquardt fit, initialised from derivative-of-Gaussian extrema.
- Output per edge: E_step = e_j, E_pk = m_j, E_out and E_in (the half-max points of the bloom), σ_j, the levels, the residual rms, and the model-free 50 % crossing.
- With no bloom term, E_out = E_pk = E_in = E_step, matching playbook §7.5.
- Single-step mode serves widths, gaps and duty; nested-step mode serves this challenge.
- All levels (L0, ΔL_j) come out of the fit itself, so no threshold enters the measurement.

**Used unchanged from shared code:**
- The levels estimator (background mode, brightest mode) and the recogniser cutoff ladder 35/25/15 %.
- The exposure rule.
- The L1 focus routine and the row-split sharpness score.
- Angle estimation and pixel-size readout.

This challenge adds only the strip layout, the nested-step mode and the square geometry.

### OPM specialisation

- **Orient:** `srot=0`, `tilt=0`, `rot=0`, checked by G2 on the readouts. B1 measures the pad's x side along the fast axis. B2, at `srot=π/2`, measures the y side along the fast axis. Each frame also yields the other side along the slow axis.
- **Reduce to 1-D:** strips along each edge.
- **Estimate:** nested-step `fit_edge`.
- **Formula:** side = distance between opposite outer edges.

### Step by step, per frame

1. **Load and scale.**
   - Load the uint16 768×1024 frame as float.
   - Read `pixel` p (m) one frame after the last mag change. Cross-check against hfw/1024 and 0.127/(mag·1024), and log any mismatch above 0.1 %. The readout wins.
   - Fit a plane to the pixels outside a 1.4·D box around the pad and subtract it.
2. **Coarse geometry (places strips only, never the answer).**
   - Shared levels estimator, then Gaussian smoothing σ = 4 px, then threshold at the shared 15 % cutoff.
   - Morphological opening with a disk of radius 0.15·D px to cut the lead.
   - Take the largest component and fit `minAreaRect`: centre c, angle θ, sides a and b.
   - If the rectangle lies within 5 % of the border, the frame goes to recentre.
3. **Strips.**
   - Per side, place strips 24 px wide along the edge over the central 80 % of the side: about 20 strips per side at D ≈ 600 px.
   - Each profile runs along the outward normal, from 0.30·D inside to 0.12·D outside the coarse edge.
   - Sample at 1 px with bilinear interpolation in the θ-rotated frame, and average over the 24 px along the edge.
4. **Edge fit per strip.**
   - Run `fit_edge` in nested mode over [s_in − 8, s_out + 30] px.
   - Levels: background B = L0, rim R, opening O. s_out is the outer E_step (the default); s_in is the opening edge.
   - Record every convention, plus σ_o and the residual rms.
5. **Strip acceptance.** A strip is kept if all of these hold:
   - The fit converges.
   - R − B ≥ 4× the noise rms of a background strip.
   - R − B is within 0.5-2× the side median.
   - Two nested edges are present: s_out − s_in ≥ max(4 px, rim_min from section 5).
   - s_out is within 3·MAD (floor 1 px) of the side median.

   Strips across the lead lose their outer step from the window and fail here. A side needs ≥ 8 accepted strips and ≥ 60 % acceptance.
6. **Line per side.** Fit a total-least-squares line to the accepted s_out points in image coordinates, with Huber weights (k = 1.5·MAD) and 2 iterations. Output: angle φ, offset, residual rms, and the SE of the offset (rms/√n).
7. **World geometry.**
   - Map the line points through the inverse of A = R(srot)·diag(1, cos tilt)·R(rot) [P rule, seed 6], using the readout angles.
   - At the intended readings this is a pure scan rotation. The inverse also corrects a tilt that could not be zeroed.
   - Convert to µm with p.
8. **Side lengths.**
   - For each opposite pair, compute the mean perpendicular distance from one line's sampled points to the other line over their common span.
   - Parallelism ≤ 0.3° and orthogonality 90 ± 0.5° [G] feed G8.
9. **Combine.**
   - B1 and B2 give four values: each pad side once along the fast axis and once along the slow axis.
   - If the fast-axis and slow-axis values agree within 0.2 %, use the mean of all four. Otherwise use the two fast-axis values.
   - A's two values are logged and used only as described in section 5.
10. **Uncertainty.** Per-side SEs combined in quadrature; spread = half of (max − min) of the B values.
11. **Final value.** value_m = mean side (µm) × 1e-6. Assert 19e-6 ≤ value ≤ 243e-6.

**Expected precision.** About 20 strips × 24 lines per side, at about 0.2 px per strip [G], gives about 0.05 px per edge, about 8 nm on the side. Precision is not the limit; edge convention and identity are.

## 4. Error budget

Reference case: 70 µm pad, hfw 119 µm, pixel 116 nm. Tolerance 1.05 µm (1.5 %); design target 0.26 µm.

| Source | Size on side (µm) | % | Basis / control |
|---|---|---|---|
| **Identity: opening measured instead of full metal** | 2-10 | 3-15 | G3 nested-edge test. Fatal if missed. Size [G] until test 6.2 |
| **Edge convention on the buried step** (E_step vs bloom peak vs foot) | 0.3-1.0 if wrong | 0.4-1.4 | Largest residual risk [G]. Settled by test 6.4(a) |
| Pixel scale (readout, nonlinearity over 600 px) | ≤ 0.2 | ≤ 0.3 | [G]. Test 6.5 |
| Blur coupling of nested edges | < 0.05 if rim ≥ 4σ | < 0.07 | G5 |
| Dose growth on B (2-3 frames, 15 kV) | ≤ 0.05 | ≤ 0.07 | [G from MEMS P]. Test 6.6 |
| Residual tilt 0.02 rad (G2 limit) | 0.014 | 0.02 | cos(0.02); A⁻¹ correction |
| Residual rotation | ≈ 0 | ≈ 0 | Per-edge lines. A bounding box would cost 1.7 % at 1° |
| Lead contamination | ≈ 0 after strip rejection | — | Step 5 acceptance |
| Random (noise, strip fit) | 0.01 | 0.015 | n ≈ 20 strips per side |
| Drift / charging in a 1.6 s frame | ≤ 0.02 | ≤ 0.03 | No charging on ASIC [P]; G6 |
| **RSS, convention right** | **≈ 0.21** | **≈ 0.3** | q ≈ 0.9 [G, linear q] |
| **RSS, convention off by one bloom width** | 0.6-1.0 | 0.9-1.4 | Inside tolerance but q ≈ 0.55-0.7. Must be settled offline |

## 5. Submit gates and fallbacks

**G3 thresholds are placeholders until the rim survey (test 6.2) is done.** They are then fixed by these formulas from the six dev seeds:
- rim_min = max(4 px, 0.5 × the smallest measured rim width).
- rim_max = 0.2·D.
- Contrast c = (R − B)/(O − B), accepted in [0.5 × min_c, min(0.95, 2 × max_c)].
- Opposite-side rim-width ratio limit = 1.5 × the largest ratio observed.

The values in the table are the starting placeholders [G].

| Gate | Pass condition | On fail |
|---|---|---|
| G1 beam | Transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | Second round. Below 50 % after two rounds, continue with dwell × 4 |
| G2 geometry | tilt, rot, srot readouts within 0.02 rad of intent (read after one frame) | Re-set once. If tilt stays nonzero, A⁻¹ correction plus the G8 rule |
| G3 identity | Map aspect 0.85-1.15. All 4 sides show two nested edges. Rim width in [rim_min, rim_max] (placeholder 0.5 µm and ≥ 4 px). Contrast c in band (placeholder 0.05-0.8). Opposite rim widths within the ratio limit (placeholder 1.5) | Rim retry (below) |
| G4 sampling | Outer square ≥ 5 % from every frame edge. D ≥ 400 px. Per side ≥ 8 accepted strips and ≥ 60 % acceptance | Recentre and retake. If the pad does not fit, hfw × 1.25 |
| G5 sharpness | Outer σ_o ≤ min(0.3 µm, rim width/4). Sharpness significance ≥ 10 on the check frame | L2 on A (step 6), then back to B |
| G6 stability | Saturated pixels < 1 %, none in rim or background strips. `charging` off. Mean brightness B1 vs B2 within 5 %. B1 vs B2 sides within tol/4 = 0.375 %. Per-side line residual ≤ 0.5 px (catches in-frame drift). **The pad-centre shift check after srot is dropped** (section 7) | Third frame at srot 0; take the median of the three |
| G7 precision | SE of the mean side ≤ 0.375 % | Extra frame of B (should practically never trigger) |
| G8 cross-check | x side vs y side within tol/3 = 0.5 %. Parallelism ≤ 0.3°, orthogonality 90 ± 0.5° [G]. **A vs B: informational only** (logged, confidence weight 0) until test 6.6 shows ASIC growth < 0.2 % over 19 frames. After that it becomes binding at 0.5 % | Diagnosis rules below |
| G9 plausibility | 19-243 µm | Treat as an identity failure: re-run the recogniser at 160 µm with the next cutoff |

**Rim retry (G3 fail), at most 25 s:**
1. Switch the detector to BSE at 15 kV (1 write; no gun or focus change expected [G]) and retake B1.
2. If there is still no rim and the schema allows it: set 20 kV ETD, re-read the gun, run a 3-frame focus on A, re-centre (hv shift up to 3 µm [P on photonic]) and retake.
3. If there is still no rim, submit opening side + 2·r_prior, with r_prior from test 6.3. This is low confidence, but the bare opening is certainly wrong.

**G8 diagnosis, x vs y:**
- The longer axis follows the **scan** between B1 and B2: scan anisotropy. Use the fast-axis values only.
- It follows the **sample**: re-read tilt. If tilt is nonzero and cannot be fixed, submit the **longer** side, because projection only shortens.
- Tilt reads 0: drop the side pair with high strip residuals or low acceptance and use the other pair.

**G8 diagnosis, A vs B (only once binding):**
- B is fresh and is preferred.
- If B looks anomalous (G3 marginal), take pad C on the other side of A, once (1 write, 2 s), and use the median of the three.
- While A vs B is informational, any A − B difference is logged as dose-growth evidence and does nothing else.

**Locate failure:**
- 15 kV map has no valid pad: step 2b (start-beam map).
- Still none: retry with cutoff 15 % and relax the aspect limits to 0.7-1.3.
- Still none: go to the best-scoring candidate and mark low confidence.

**Value ladder when the soft deadline (150 s) passes or 2 repairs per gate are used.** At 420 s, submit unconditionally.
1. Gated B value.
2. Ungated B value, fast-axis sides only.
3. A value from step 7.
4. Same algorithm on the 160 µm L1 frames.
5. Opening + 2·r_prior.
6. Map estimate, if D_map is within 50-100 µm.
7. 70.0 µm (median of the sandbox sides).

Confidence is the weighted fraction of gates passed. It never blocks a submit.

## 6. Offline validation

1. **Synthetic unit tests for `fit_edge`** (numpy only). Render pads with:
   - side 60-85 µm, rim 0.5-6 µm, contrast 0.05-0.6;
   - optional bloom per edge, and a lead on a random side, 10-40 % wide;
   - rotation ±3°, blur σ 0.5-5 px, Poisson and Gaussian noise;
   - tilt squash cos(0.42) applied through the view rule.

   Pass criteria:
   - E_step within 0.05 % of truth without bloom and 0.1 % with bloom.
   - The lead is always rejected.
   - A no-rim render fails G3 and never returns the opening as a gated value.
   - The tilted render fails G8 unless A⁻¹ is applied.
   - Single-step mode passes the other challenges' width tests, because the fit is shared.

   The fake instrument has no rim [F], so it is not used here.
2. **Rim survey, required before the G3 thresholds and the default beam are fixed.**
   - In the sandbox on dev seeds 1, 2, 3, 4, 6, 7, after autoFocus and autoStig, at hfw 120 µm.
   - Conditions: 15 kV ETD, 15 kV BSE, 10 kV ETD, 20 kV ETD, and 7.5 kV ETD (the start voltage).
   - Record per seed and condition: rim width, contrast c, rim CNR, outer-edge σ.
   - **Pass for the 15 kV ETD default:** rim CNR ≥ 5 on all 6 seeds. Otherwise the default becomes the condition that passes on 6/6, and if none does, the best one plus the rim retry.
   - Thresholds are then set by the section 5 formulas.
3. **Rim-inset prior.** From the same data, record r = (F − O)/2 and F/O and keep whichever varies less. The fallback counts as useful only if its spread is ≤ 1.5 % of the side; otherwise it is kept but marked very low confidence.
4. **Edge-convention experiment (the deciding test).** On a fresh pad per condition:
   - (a) kV/detector invariance using the survey conditions. Pass: the default convention varies ≤ 0.2 %. A more invariant convention replaces it.
   - (b) Two magnifications, hfw 105 and 140 µm. Pass: ≤ 0.2 %.
   - (c) srot at 0, 45° and 90°. Pass: ≤ 0.2 %.
   - (d) Against the reference fits [P]. These are not independent truth. Pass: within tol/2 = 0.75 % on 6/6.
5. **Scale and repeatability.**
   - Move the stage 20 µm at hfw 120 µm and cross-correlate. The readout pixel must agree within 0.3 %.
   - srot 0 vs 90° sides within 0.2 %.
   - Cycle srot 0 → π/2 → 0 ten times and measure the pad-centre repeatability. This sets whether a position-based G6 check can be reinstated, at 3× the measured repeatability.
6. **Dose test (decides whether G8 A-vs-B becomes binding).** On one pad per seed, take 19 frames at 15 kV with the focus-sweep settings, then 2 measurement frames, and compare against a fresh neighbour. Binding if growth is < 0.2 % on all seeds.
7. **Replay corpus.** On seeds 1, 2, 3, 4, 6, 7, run `apply_challenge_start(inst, 'um-asic-pad')` and the full state machine with submit stubbed, saving every frame and readout. Check:
   - The 15 kV ETD map finds a valid pad on 6/6, also on the 600 µm-wide 15 kV ETD recordings.
   - The 7.5 kV BSE fallback (forced) finds it on 6/6 within 10 writes / 10 s, excluding a gun round.
   - The A→B move lands B inside the margin on 6/6.
   - Writes ≤ 90 and median time ≤ 90 s.
8. **Failure injection on replays:**
   - start beam kept → rim retry;
   - pad cut by the frame edge → recentre;
   - tilt not zeroed → A⁻¹ and G8;
   - 15 kV recogniser forced to fail → step 2b;
   - read timeout mid-focus → retry;
   - transmission below 90 % after the hv switch → gun round.
9. **Go-live gate.**
   - 6/6 dev seeds within 0.75 % of the reference, all gates passing.
   - Tests 2 and 4(a) passed.
   - Median time ≤ 90 s, writes ≤ 90.
   - Then one untouched run each on holdout seeds 5 and 10.
   - Scored run only with team agreement, `--live --i-mean-it` and both prompts.

## 7. Open questions

**Disagreements with the review, kept and justified:**
- **Locate fallback write budget.** I keep 10 writes / 10 s as the nominal reservation: 5 writes measured in the plan, the rest margin. I make the gun round **conditional** on `gunTransmission` < 90 % after returning to 15 kV, instead of always running it.
  - Transmission is a free read that updates at once [P], so an unconditional round wastes about 8 writes and 6 s when the gun survived the hv change.
  - If the round runs, the fallback costs about 13 writes and 16 s. This is still far inside 180 writes and the 150 s soft deadline, so I do not squeeze the gun round to fit 10.
- **G6 position check.** Dropped rather than re-thresholded for the live run, because no srot repeatability measurement exists yet. In-frame drift is still caught by the per-side line residual. It returns only if test 6.5 gives a repeatability figure.
- All other review points are adopted as written.

**Still to settle in the sandbox:**
1. Where the organisers place the metal edge on the buried step (E_step, bloom peak or foot). Test 6.4(a) gives evidence, not truth. This is the dominant risk to q.
2. Is the rim visible on every seed at 15 kV ETD (test 6.2)? Is it cleaner with 15 kV BSE, or visible at 7.5 kV ETD? If 7.5 kV works, the hv change and the fallback asymmetry disappear.
3. Rim width and contrast per seed, which set the G3 thresholds.
4. Does the gun stay aligned across a 7.5 ↔ 15 kV switch? Do aperture and stig-centre meters stay below their limits?
5. Does focus at 15 kV match the wd-based prior? Is the hv image shift on ASIC similar to photonic's (up to 3 µm)?
6. ASIC dose growth at 15 kV (test 6.6), which decides whether G8 A-vs-B is binding.
7. Are all pads within one seed the same size? Sides repeat across seeds (70.0 on seeds 2 and 6, 80.9 on 3 and 7), which hints at a discrete set [G]. This is not used for snapping.
8. Does a multi-control set count as one write? Is `srot=±π/2` within the schema range?
9. Is the `pixel` readout exact? Is there scan nonlinearity over 600 px, or fast/slow anisotropy?
10. Is hv > 15 kV allowed, for rim retry 2?
11. Does the 15 kV mag 100 ETD map keep the pad recogniser working despite the outline glow [P]? The fallback covers it, but 6.7 decides how often it runs.
