# um-mems-pitch: centre-to-centre period of the moving-finger sub-lattice of the comb, in metres

## 1. What is measured

**Evidence tags** (as in the playbook):
- **[P]** measured live in the previous sandbox.
- **[F]** seen on the fake instrument only.
- **[G]** guess, to be settled offline before the scored run.

**Definition.**
- The answer is the distance from one moving finger to the next moving finger, perpendicular to the finger length, in metres.
- In the overlap zone of the comb, moving (M) and fixed (F) fingers alternate: M, F, M, F, …
- One period P holds two fingers and four edges. The edge intervals within one period are [w_M, g_1, w_F, g_2].
- **P = the distance from any edge to the 4th edge after it.** Equivalently, P = c_(k+2) − c_k for finger centres c.

**Why we never need to know which finger is moving.**
- The fixed fingers interleave with the moving ones over the whole comb, so they form a lattice with the same period P.
- "Edge to 4th edge" therefore gives P for any starting edge and any finger type.
- This holds for centred or off-centre fixed fingers and for any finger widths.
- SAM finger typing (20-26 % confused [P]) is not used.
- The half-density band beside the body contains only moving fingers. It gives a direct moving-to-moving estimate, which we use as a cross-check (section 3, step 9).

**Edge convention.**
- Irrelevant to first order. Every estimate subtracts positions of edges of the same type and polarity, so convention offsets and symmetric blur cancel.
- We locate the rim peak E_pk and also log E_out and E_in.
- Measured at the finger tops, top-down at tilt 0.

**Expected range.**
- Varrun's geometry fits on sandbox seeds 4, 3, 2, 6, 7: 13.48, 14.48, 19.96, 15.97, 16.48 µm.
- Our live edge matching on seeds 4, 3, 2: 13.476, 14.487, 19.949 µm [P].
- Moving fingers per comb side: 8-12 [P]. Comb extent along the pitch axis ≈ N·P ≈ 121-198 µm [G, from N and P].
- Finger width 3.1-4.3 µm and narrow gap 1.6-2.6 µm [P]. The wide gap, derived as P − w_M − g_1 − w_F with w_F = w_M [G], is 4.2-10.8 µm.
- Planning range: 13.5-20 µm. Plausibility range: 4-60 µm. Values outside the "surprise" range of 11-24 µm are logged, never blocked.

**Tolerance.**
- 1 % relative: 0.135 µm at 13.5 µm, 0.200 µm at 20 µm.
- Design target is tol/4: 34-50 nm.

## 2. Instrument plan

**Start state:**
- Stage (0.316, −0.250) mm; tilt 0.419; rot 5.822; srot −1.037.
- 8 kV, ETD, mag 790, res 1024x768, gun about 4 %.
- Focus 11.575 mm; wd 11.151 mm.

**Stages 0-3 are the shared MEMS stages, unchanged.**
- Same canonical state, map resolution and levels routine as the other three MEMS challenges.
- This challenge adds no parameters there. It only consumes the map, the shared levels result and the saturation readout.

**Challenge-specific choices** (justified in section 3):
- Measure in a full-comb view, hfw 120-200 µm.
- Coarse focus is done in that view.
- No fine focus, stigmation or fresh-site move unless a gate fails.
- The confirmation frame is taken at the same site, at no write cost.

| # | Step | Settings | Writes | s |
|---|---|---|---|---|
| 0 | **Shared Stage 0.** Read the schema and readouts (`vacuum`, `beam`, `stage.wd`, `wdMin`, `touchAlarm`, `frameTime`); pump or switch the beam on if needed. One set: `tilt=0, rot=0, srot=0, bsX=0, bsY=0, hv=2500, detector=etd, res=512x384, dwell=6e-7, mag=100`. Never touch `wd`. | 2.5 kV ETD | 1 (up to 10 if each control counts [G]) | 5 |
| 1 | **Shared Stage 1.** Gun (`gtX, gtY, gsX, gsY`) by parabola on log transmission, at most 2 rounds. Aperture (`apX, apY`) and stigmator centre (`scX, scY`) by trilateration. Wait one frame before every panel read [P]. Gate G1. | mag 100 | ≤ 22 (17-24 seen [P]) | 25 |
| 2 | **Shared levels routine** (autos are locked). Nothing challenge-specific. | as shared | per shared spec, 1-2 [G] | 3 |
| 3 | **Shared Stage 2 map.** 2 frames at mag 100 (hfw 1.27 mm, 1.24 µm per image pixel, 2.48 µm per native pixel) at the shared stage positions. Read tilt, rot, srot after one frame (gate G2). | 512x384, 6e-7 | 2 | 5 |
| 4 | **Comb recogniser.** Densest patch of parallel lines filling the upper, middle and lower thirds (rejects folded springs [P]); if two combs, take the higher score. Measure the line angle θ_map from the patch's 2-D FFT: line direction = peak-frequency direction + 90°, aimed at ±2° [G]. Measure the comb extent L_map along the pitch direction to about ±5 µm. **No assumption that fingers are horizontal at rot 0.** | compute | 0 | 1 |
| 5 | Move the stage to the comb centre while still at srot 0, using the playbook mapping (1 write). Then one set: `mag = 0.127/hfw_meas`, `srot = s_cal·(θ_map + 90°)` (1 write). hfw_meas = clamp(1.15·L_map, 120, 200) µm, i.e. mag 635-1058, pixel 117-195 nm. s_cal is the srot sign from the offline test (section 6, item 5). | 512x384, 6e-7 | 2 | 4 |
| 6 | **Coarse focus at hfw_meas.** Centre on `stage.wd` = 11.151 mm [G]. 5 frames over ±300 µm, then 3 + 3, vertex from all readings [P]. Sharpness S = odd/even row-split horizontal derivative after decimating to 512x384. Fingers are now vertical: expect S about 42-55 [P]. If the maximum is at the window edge, extend 300 µm toward it (start focus is 424 µm above wd) with 3 frames. | 512x384, 6e-7 | 11-14 | 20 |
| 7 | **Check frame (free).** Residual finger angle ψ; comb extent and centring; overlap band. Corrections, each 1 write: srot fix if \|ψ\| > 3° (rule in section 3, step 2); re-centre if the comb is clipped and a margin is available (rotated stage mapping, sign verified offline); hfw change if fewer than 8 periods are in view. | 512x384 | 0-3 | 3 |
| 8 | **Measure.** Set `res=1024x768, dwell=2e-6` (frame about 1.6 s). Wait 2·frameTime + 0.05 s (stale top rows [P]). Acquire frame A, then frame B with no writes. Read `pixel`, `hfw`, `mag`, `tilt`, `rot`, `srot` after frame A. | 1024x768, 2e-6 | 1 | 6 |
| 9 | Compute (< 1 s, no LLM), apply gates, submit `value` in m. | — | 1 | 1 |

**Nominal totals.**
- 41-48 writes; up to about 57 under per-control counting.
- About 73 s of steps; target submit ≤ 90 s with server latency.
- Practice runs of the old pipeline took 70-73 s [P].
- Expected score at t = 85 s and q ≈ 0.88 (if q is linear [G]): about 740.

**Repairs** (only on a gate failure, at most 2):

| Repair | What | Writes | s |
|---|---|---|---|
| R1 | Fine focus and stigmation | ≈ 12 | 20 |
| R2 | Fresh view: shift along the fingers or switch to the other comb | 1-2 | 8 |
| R3 | Two-tile stitch at hfw 120 µm (section 3, step 7b) | 3 + 3 focus frames | 15 |

- Worst case: about 160 s and about 90 writes.
- Stop refining at 150 s (Tier A soft deadline). Hard submit at 420 s. Never exceed 175 writes before submit.

## 3. Measurement algorithm

### Deviations from the playbook, and why

1. **No mandatory L2 fine focus or astigmatism correction.**
   - Same-type edge differences cancel symmetric blur, so blur only has to keep neighbouring rim lines separable.
   - G5 is therefore σ ≤ min interval / 4, not feature/10.
   - Live pitch runs at locate focus matched the geometry fits within 0.05-0.1 % [P].
   - L2 runs only as repair R1.
2. **No move to a fresh site.**
   - At 2.5 kV, six frames changed finger width by 0.001 µm [P].
   - Even the 15 kV growth (width 3.11 → 3.57 µm) is symmetric about each finger, and symmetric growth cancels in P.
3. **Measurement view = full-comb view (hfw 120-200 µm), not a fixed 120 µm.**
   - *Non-uniformity.* Varrun's seed-3 fit had a worst position misfit of 0.29 µm [P], 2 % of that pitch. If that deviation is real, one displaced finger at the end of a 7-finger local window biases that edge type's slope by 0.29·3/28 = 0.031 µm, which is 0.21 % (see section 4). Fitting all 12 fingers of seed 3 reduces this to 0.29·5.5/143 = 0.011 µm, which is 0.08 %.
   - *Identity check.* A taller field is more likely to show the half-density bands needed by step 9.
   - *Sampling still meets the pitch needs* (worst dev case: seed 3 at the 200 µm cap): pitch ≥ 69 px, finger ≥ 16 px, narrow gap ≥ 8.4 px.
   - *Coarse focus here instead of at 120 µm.* Same procedure, one fewer mag change. Depth of field is larger, so the focus need is milder.
   - *Fallback.* The 120 µm local view, or the two-tile stitch, is used only when the full view fails G4 (section 5). Which of the two is allowed is pre-registered by offline test N1 (section 6).
4. **2.5 kV instead of the 8 kV start.**
   - It avoids pads outshining the comb and dose growth, and is the setting of the proven MEMS runs [P].
   - "Voltage changes the look, not the positions" [P], so the choice cannot bias a period.
   - It is set in Stage 0, before the gun step, so the image shift on an hv change (up to 3 µm [P]) happens before mapping.

### Pipeline (frame A; repeated identically on frame B)

1. **Input.**
   - Float image I (768×1024) at native 1024x768, so no decimation.
   - Saturation must be < 1 %.
2. **Orientation (measured, not assumed).**
   - ψ_0 = angle of the 2-D FFT peak of the check frame, converted to a line angle.
   - If |ψ_0| > 3°: set srot ← srot − s_cal·ψ_0 (1 write).
     - If the next frame shows |ψ| has grown, the sign is wrong: set srot ← srot + 2·s_cal·ψ_0 (1 write).
     - Log both. Gate G2 requires ≤ 3° before measuring.
   - Shear refinement: for φ ∈ [ψ − 1°, ψ + 1°] in 0.05° steps, shift row r by −r·tan φ (sub-pixel linear interpolation) and average the columns.
     - Choose φ that maximises the variance of the high-passed profile (subtract a Gaussian of σ = 3·P_px).
     - Refine with a parabola on the 3 best values.
3. **Band selection along the fingers.**
   - Cut the sheared image into 16-row blocks. For each block, build the profile and count rim peaks per 100 px (rule in step 5).
   - **Overlap band:** the longest run of blocks on the maximum-density plateau (4 edges per P).
   - **Tip bands:** runs at about half that density (2 edges per P). The one adjacent to the body holds only moving fingers; the one adjacent to the anchor holds only fixed fingers.
   - Body and anchor are blocks without a stable count.
   - Trim 1.5 µm from each end of the overlap band. Require ≥ 100 rows.
4. **Profile.**
   - f(x) = per-column median over the overlap-band rows. The median rejects rows touched by the thin arms under the fingers on seeds 3 and 7 [P].
   - Restrict x to the comb extent. Drop edges within 2 % of the frame border. Detrend with a 2nd-order polynomial.
5. **Edges.**
   - Smooth: g = f ∗ G(σ = 1 px). Noise σ_n = 1.4826·MAD(diff f)/√2.
   - Rim peaks: local maxima of g with prominence ≥ max(5σ_n, 0.15·(p95 − p5)) and separation ≥ 5 px.
   - Sub-pixel: fit A·exp(−(x − x0)²/2s²) + b + c·x over ±4 px, seeded by the parabola vertex. Reject if s > 6 px or the fit fails.
   - If rims are absent (< 3.5 peaks per expected period), use extrema of f ∗ G′(σ = 1.5 px) with a 3-point parabola instead. One estimator type per frame, never mixed.
   - Output: edge list e_1 < … < e_n and blur σ (median fitted s).
6. **Motif check.**
   - Intervals I_i = e_(i+1) − e_i. For m = 2…6, R_m = median_i |I_i − I_(i+m)|.
   - Accept the 4-edge motif if R_4 ≤ 1.5 px and R_4 < 0.5·min(R_3, R_5).
   - If R_3 or R_5 wins, an edge is missing or extra (merged narrow gap, spurious line). G3 fails and a repair follows.
7. **Period, estimator 1: comb fit over all fingers in view.**
   - Least-squares fit e_(4k+j) = a_j + k·P_px, with 4 free offsets and one common slope.
   - Also fit each edge type separately, giving P_j.
   - Per-finger residuals are logged; this is the non-uniformity diagnostic.
   - P_edge = common slope. SE = slope standard error inflated by √(χ²/dof). Also record r_rms and the spread max_j |P_j − P_edge|/P_edge.
   - *Non-uniformity guard.* If any single finger's residual exceeds 0.15·P_px, refit without it. Log the change; if it alters P by > 0.1 %, mark low confidence.
   - 7b, *two-tile stitch (repair R3 only).*
     - Two 120 µm frames, offset along x by 70 µm, so ≥ 3 periods overlap.
     - Match the overlap edges between tiles: offset = median of matched-edge differences, which must agree within 0.5 px.
     - Shift tile 2's edges into tile 1's frame and run the comb fit on the merged list.
     - The link uses image data only, so the stage calibration does not enter.
8. **Period, estimator 2: autocorrelation.**
   - Autocorrelation of f (Hann window), searched over lags 0.8-1.2·P_edge.
   - Parabola refinement, then sub-pixel cross-correlation of f with itself shifted.
   - Independent of edge detection, and valid for symmetric and asymmetric gaps alike.
9. **Identity: 2 fingers per P, not 1.** The only path to reporting 2P is mistaking a tip band for the overlap band.
   - **Primary:** the band used has the maximum density, and a half-density band is visible elsewhere in the frame.
   - **Secondary:** two distinct gaps, |g_1 − g_2| > 10 %. On dev seeds the gaps are 2.55 vs about 4.7, 1.63 vs about 4.2 and 2.30 vs about 10.8 µm [P, G].
   - **Tertiary:** if only one density level is in view, shift 40 µm along the fingers (1 write) and recheck.
   - **Last resort:** choose P_edge or P_edge/2 by the value nearest 16.5 µm, and mark low confidence.
   - **Tip-band estimator P_tip** (band ≥ 15 rows): comb fit on its 2 edges per period. Its fingers must sit within 2 px of alternate overlap-band fingers. This is the literal moving-to-moving value.
   - **Sanity:** P_edge / median finger width must lie in 2.5-8. The prior gives 3.4-5.8; 2P mostly falls outside.
10. **Conversion.**
    - P = P_px · pixel · cos φ.
    - `pixel` is read one frame after the last mag change. It is cross-checked against hfw/1024 and 0.127/mag; mismatches above 0.1 % are logged and the readout wins.
    - G2 requires |tilt| ≤ 0.01 rad, so the cosine error is < 5e-5 and no correction is applied.
    - If a residual tilt were forced, the pitch vector would be corrected through the measured view rule [P], as a world vector, not by a scalar 1/cos.
11. **Combine.**
    - P_final = mean of the comb-fit P from frames A and B.
    - Assert 4e-6 < P_final < 6e-5 m. Submit in metres.
12. **Diagnostics** (logged, not gated):
    - P from the left half versus the right half of the frame (scan linearity).
    - Per-finger residuals.
    - E_out, E_pk and E_in; φ; σ; band rows; hfw_meas.

**Averaging.**
- 8-12 periods × 4 edge types = 32-48 edges per frame, each averaged over ≥ 100 rows.
- 2 frames.

## 4. Error budget

Tolerance 1 % (0.135-0.200 µm); design target 0.25 %. "Full" = full-comb view; "local" = the 6-9-period fallback.

| Source | Size (relative) | Basis |
|---|---|---|
| Pixel-scale readout versus true geometry | ≤ 0.2 % after the offline check | [G]. Bounded by the stage-shift and two-mag tests. The geometry fits share the image scale and cannot catch it. |
| Pitch non-uniformity, one finger off by 0.29 µm | Full, 12 fingers: ≤ 0.08 % on its edge types, ≈ 0.04 % combined. Local, 7 fingers: ≤ 0.21 % per type, ≈ 0.11 % combined | Leverage δ·k_max/Σ(k − k̄)² with δ = seed-3 worst misfit [P]. Whether the misfit is physical or a fit artefact is unknown; test N1 settles it. |
| Residual tilt (≤ 0.01 rad) | < 0.005 % | 1 − cos 0.01 |
| Skew after correction (φ to 0.05°) | < 0.001 % | Shear correction plus the cos φ factor |
| Edge localisation (0.2 px ≈ 37 nm per edge at 187 nm px, 40+ edges, 11-period baseline) | ≈ 0.02 % | Comb-fit slope statistics [G] |
| Blur, edge convention, astigmatism, dose growth | < 0.02 % | Cancel in same-type differences; residual only from focus varying across the field [G] |
| Fast-scan nonlinearity | ≤ 0.1 % | [G]. Left/right-half diagnostic plus offline characterisation |
| Drift or charging during the frame | ≤ 0.05 % | Silicon at 2.5 kV showed no charging [P]; drift along the slow scan appears as skew and is corrected |
| **RSS (full view)** | **≈ 0.25 %** | q ≈ 0.88 if q is linear [G] |
| **RSS (local fallback)** | **≈ 0.28 %** | Allowed only if N1 passes |
| Catastrophic: wrong motif (P/2, 2P), wrong band, missed edge | 50-100 % | Not budgeted; prevented by G3, G8 and the step-9 identity rule |

## 5. Submit gates and fallbacks

| Gate | Pass condition | On failure |
|---|---|---|
| G1 beam | Transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | Second round. If still < 50 % after 2 rounds, continue with dwell ×4. |
| G2 geometry | Readouts read after one frame: \|tilt\| ≤ 0.01 rad, \|rot\| ≤ 0.02, srot within 0.02 of target. **Measured** finger angle within 3° of image vertical. | srot correction with the sign test (step 2), at most 2 writes. If tilt cannot reach 0, use the view-rule inverse and mark low confidence. |
| G3 identity | Comb score above threshold; 4-edge motif dominant (R_4 ≤ 1.5 px); step-9 rule passed; P/width in 2.5-8 | R2: shift 40 µm along the fingers, or move to the other comb (1-2 writes). If R_3 or R_5 dominates, apply R1 or R3 first. |
| G4 sampling | ≥ 8 periods in view (whole comb preferred), overlap band ≥ 100 rows, finger ≥ 15 px, min interval ≥ 8 px | Too few periods: re-centre or widen hfw up to 200 µm. Min interval < 8 px at the full view: use R3 if N1 failed; use a single 120 µm local frame if N1 passed. |
| G5 sharpness | Rim fit σ ≤ min interval / 4, prominence ≥ 5σ_n, S significance ≥ 10 | R1: L2 blur-parabola focus, 4 frames over ±60 µm at hfw_meas. Then probe `stigX`, `stigY` at 0 and ±0.15 (parabola on σ², skip a knob with a flat response), then 2 focus frames. |
| G6 stability | Saturation < 1 %; `charging` off; brightness change A to B < 5 %; A-B shift < 1 px; P_A vs P_B within 0.25 % | Take frame C (no write) and use the median of 3. If drift persists, wait 2 s and repeat. |
| G7 precision | SE ≤ 0.25 %; spread of the four P_j ≤ 0.3 %; r_rms ≤ 0.5 px; no single-finger residual > 0.15·P_px left after the guard | Drop one bad edge type if it alone breaks the spread and the other three agree within 0.1 %; otherwise R2. |
| G8 cross-check | \|P_edge − P_acf\| ≤ 0.33 %; P_tip within 0.33 % when a tip band exists | R2 on a fresh view. If it repeats, prefer P_edge when G3 and G7 pass. |
| G9 plausibility | 4-60 µm | Recheck the motif (step 9). Outside 11-24 µm is logged only. |

**Policy.**
- All gates pass → submit at once (expected about 85 s).
- Otherwise repair only the failing gate, at most 2 repairs, before 150 s.
- Then submit by this ladder:
  1. Gated P (mean of A and B).
  2. Best ungated comb fit with the 4-edge motif: most edges, with the whole-comb view preferred.
  3. P_acf, with the step-9 prior choosing between P and P/2.
  4. Coarse P from the map, if resolvable (about ±5 %, almost surely outside tolerance).
  5. 16.5 µm.
- Confidence = weighted fraction of gates passed, calibrated offline. It never blocks a submit.

**Team hedge.**
- A second operator runs only after the failure cause is reproduced and fixed offline.
- The edge convention does not matter here, so there is no alternative-convention hedge.

## 6. Offline validation

1. **Replay corpus.**
   - `apply_challenge_start(inst, "um-mems-pitch")` on dev seeds 1, 2, 3, 4, 6, 7, running the full pipeline and saving every frame and readout.
   - References: Varrun's fits (19.96 / 14.48 / 13.48 / 15.97 / 16.48 µm) and a seed-1 value from the approved seed-1 masks [P].
   - **Pass:** 6 of 6 within 0.5 %; all gates pass; median t ≤ 90 s, max ≤ 150 s; writes ≤ 60.
   - Then one untouched check on holdout seeds 5 and 10, same criterion.
2. **N1: non-uniformity (review item 1; decides the fallback).**
   - On every dev seed, seed 3 first, take the full-comb frame and fit every finger. Compute P_full and the per-finger residuals.
   - Compute P from every contiguous window of 6, 7, 8 and 9 periods.
   - **Physical or noise:** repeat on two frames and at 8 kV. If the residual pattern repeats (correlation > 0.7), the deviations are physical.
   - **Pass for the local fallback:** every window P within 0.25 % of P_full on every seed. If any window fails, the local single-frame fallback is disabled and R3 (stitch) is the only G4 fallback.
   - **R3 check:** stitched P within 0.1 % of P_full on all seeds.
   - **Seed 3 specifically:** report the window that contains the worst-misfit finger.
   - **Full-view check:** P_full within 0.5 % of the reference on all seeds; finger ≥ 15 px and narrow gap ≥ 8 px at the actual hfw_meas.
3. **Gate soundness.** Inject these perturbations into replayed profiles:
   - one edge deleted;
   - a spurious line added;
   - narrow-gap rims merged;
   - a symmetric synthetic comb (g_1 = g_2);
   - a tip-band-only crop;
   - blur σ up to 5 px;
   - skew ±3°;
   - a 0.5-2 % stretch along x;
   - one finger displaced by 0.3 µm.

   **Pass:** every case either stays within 0.5 % of the reference or fails at least one gate. Zero wrong-with-all-gates-passing over ≥ 200 cases.
4. **Scale.**
   - Stage move of 20 µm along image x at hfw 120 and 200 µm, cross-correlated: agreement with `pixel` within 0.3 %.
   - Same comb at hfw 120, 160 and 200 µm: P within 0.2 %.
   - Left versus right half of the frame: within 0.2 %.
5. **Orientation (review item 3).**
   - At rot 0 and srot 0, record the finger angle on all 6 dev seeds. This shows, rather than assumes, whether fingers are horizontal.
   - Set srot = +0.3 rad and measure the image rotation of the comb: this gives s_cal and confirms rotation about the frame centre.
   - Verify the rotated stage-move mapping: centre a feature in 1 move at srot = π/2, within 2 µm.
   - Run the step-2 sign-flip logic with a deliberately wrong s_cal: it must recover within 2 writes.
6. **Beam invariance.** Same site at 2.5 kV ETD, 8 kV ETD and 5 kV BSE: P within 0.2 %.
7. **Instrument behaviour.**
   - Tilt reaches 0 from the start wd with no touch alarm.
   - Ledger count of one multi-control set.
   - Frame freshness after a `res` change.
   - Timeout injection: retries on reads and idempotent sets, never on submit.
8. **Fake instrument.** Regression only [F]. The run-length +19.8 % failure must not recur.

## 7. Open questions

1. **Accuracy of the `pixel` readout.** Is it within 0.2 % of the true geometry? All references share the image scale; the stage-shift test assumes the stage is calibrated [G].
2. **Is the seed-3 misfit (0.29 µm) physical?**
   - It may come from the thin arms under the fingers confusing Varrun's fit. N1 decides this.
   - The full-comb default is chosen so that the answer does not depend on it.
   - Also unknown: whether the scored truth is the design pitch or a local value. Fitting all fingers estimates the design pitch best either way.
3. **Comb extent on scored layouts.** Seed 7 (about 198 µm) exceeds what a 200 µm view holds with margin [G]. Then the outermost fingers drop out and about 10 periods remain. Is that enough under N1?
4. **Finger angle and srot sign** at rot 0 and srot 0 on scored layouts. The measured path covers any angle, but s_cal must be verified (section 6, item 5).
5. **Shared Stages 0-3.** Write count of the shared levels routine, and the exact map frame positions. Owned by the shared stages; this strategy only budgets 1-2 writes for levels [G].
6. **Coarse-focus accuracy at hfw 140-200 µm.** Is it at least as good as the 17-77 µm seen at 120 µm [P]? Is centring the search on `stage.wd` better than on the start focus (one data point) [G]?
7. **Tip bands in view.** Are they visible in a 105-150 µm-tall full-comb field? This decides whether the primary or tertiary identity check is used.
8. **Fast-scan linearity** across 1024 px: better than 0.1 %?
9. **Comb-to-comb consistency.** Is the pitch identical on the left and right combs?
10. **Review points.** No disagreement: all three are adopted.
    - Point 1: full-comb default, N1 test, stitch fallback.
    - Point 2: shared Stages 0-3, map at 512x384 and 6e-7, shared levels routine, my own contrast step removed.
    - Point 3: measured angle as the main path, srot sign verified offline and checked at run time.
