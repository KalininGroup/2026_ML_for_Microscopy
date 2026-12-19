# um-mems-width: top-down width of one comb electrode finger, edge to edge across the finger, in metres

Evidence tags follow the playbook: **[P]** measured live in the previous sandbox logs, **[F]** fake instrument only, **[G]** guess to be checked offline.

Shared code: this challenge and um-mems-gap use one comb module and one acquisition protocol.
- The function is `comb.measure(frames, ro, P0)`.
- It returns, in every edge convention:
  - w_m, the moving-finger width;
  - w_f, the fixed-finger width;
  - g_n, the narrow gap;
  - g_w, the wide gap;
  - P_edges, the period from the edge comb fit;
  - P_ac, the autocorrelation period;
  - the blur σ.
- Width submits w. Gap submits g_n.

## 1. What is measured

**Measurand.** The lateral width of one electrode finger on the MEMS comb.
- Measured perpendicular to the finger axis, top-down at stage tilt 0.
- Measured in the overlap zone, where moving and fixed fingers interleave.
- Taken at least 2 µm from any tip or root.
- Reported in metres.

**Edge definition (primary): deblurred outer edge.** Each finger edge images as a thin bright rim [P].
- The edge is the geometric outer side of that rim, e_out. It comes from the shared blur-explicit edge fit (section 3, step 6), which removes the blur-dependent shift of a raw half-maximum.
- Width = e_out(right) − e_out(left) of the same finger.
- Evidence. The previous raw outer-flank rule reproduced the autos-based widths within 0.3-0.9 % on seeds 2, 3 and 4 [P]:

  | Seed | Raw rule | Autos-based |
  |---|---|---|
  | 4 | 3.107 µm | 3.115-3.129 µm |
  | 3 | 4.306 µm | 4.304-4.315 µm |
  | 2 | 3.441 µm | 3.401-3.414 µm |

  That is repeatability under one rule, not truth.
- The convention stays **[G] until experiment E1 (section 6) settles it**.
- Line centre instead of outer side makes the width about 6 % smaller on seed 4 [P]. That is three tolerances, so the convention is the dominant risk.
- Physical reasoning [G]:
  - Under ETD, the bright rim of a raised edge comes from secondary-electron escape near the edge.
  - Its inner extent grows with kV, while the outer side stays at the geometric edge.
  - "Thin edges at low voltage" [P] is consistent with this.

**Which finger.**
- The module measures every finger in view and keeps moving and fixed types separate (w_m, w_f).
- Whether the two types have equal width is decided offline by test T0 (section 6), before going live:
  - **T0 says equal (expected [G]):** report the median over all fingers. The previous code identified fingers as "the evenly wide intervals", and that worked on seeds 2-4 [P]. Live, |w_m − w_f| ≤ 1 % is then an assignment check (G8e), not a choice.
  - **T0 says unequal:** run the root check (section 3, step 8d) whenever the live types differ by more than 1 %, and report w_m [G]. The other comb challenges refer to moving fingers. Operator 2's pre-registered alternative is w_f.
- The earlier "mean of the two types when they differ by up to 4 %" rule is deleted. It could leave a 2 % error.

**Expected range: 3.1-4.3 µm.**
- seed 4: 3.11 µm [P]
- seed 3: 4.31 µm [P]
- seed 2: 3.44 µm [P]
- seed 1: about 3.3 µm, from the SAM masks [P]

Plausibility window: 0.9-13 µm. Context priors [P]:
- Moving-finger pitch P = 13.5-20.0 µm.
- Narrow gap 1.6-2.6 µm.
- The wide gap can approach the width: on seed 3, g_w ≈ 4.24 µm against w = 4.31 µm.

**Tolerance.** 2 % relative, which is 62 nm at 3.1 µm and 86 nm at 4.3 µm.
- Design target: total error ≤ 0.5 % (16-22 nm). That gives q ≈ 0.88 if q is linear [G].

## 2. Instrument plan

**Start state.** 2.5 kV, ETD, spot 6, res 512x384, mag 840, tilt 0.502, rot 1.164, srot 0.949. Stage at (+0.376, +0.014) mm. wd 11.765 mm, focus 11.237 mm. Beam shift about (−13.6, −10.1) µm.
- hv and detector already match the soimems canonical state (2.5 kV ETD [P]).
- So there is no hv change: no hv image shift and no gun re-check.

**Views.**

| View | hfw | mag | pixel | Finger across |
|---|---|---|---|---|
| align, map | 1.27 mm | 100 | 1.24 µm | 2.5-3.5 px |
| locate, L1 | 120 µm | 1058 | 117 nm | 26-37 px |
| focus site F and measurement sites M1, M2 | H = clamp(2.2·P0, 30, 40) µm | 4233-3175 | 29.3-39.1 nm | 79-147 px (sandbox seeds 88-139 px); rim half-width about 90 nm = 2-3 px |

H gives 2.0-2.2 periods per frame. The narrow gap is ≥ 41 px.

**Sites.** All sites are computed in stage coordinates from the srot = 0 map, so the srot mapping only matters for re-detection. u is the unit vector across the fingers and C is the overlap-zone centre.

| Site | Position | Frame spans (across fingers) |
|---|---|---|
| F (focus) | C − 2.5P0·u | −3.6P to −1.4P |
| M1 | C + 0.5P0·u | −0.6P to +1.6P |
| M2 | M1 + 2P0·u | +1.4P to +3.6P |

- F is 3P from M1, with 0.8P clearance to M1's frame.
- M1 and M2 frames overlap only in a 0.2P strip at their facing edges. That strip is excluded from M2's statistics.
- The comb must span about 7.2P. Sandbox combs have 8-12 moving fingers per side [P].
- If the 120 µm frame shows less than 7.6P of comb, the fallback order for F is:
  1. M1 − 3P on whichever side has room;
  2. else 0.6·H along the finger axis, if the overlap zone is long enough;
  3. else the opposite comb, at equal height because tilt is 0.

**Steps.** Writes are nominal / worst case. The worst case assumes every control in a multi-control set counts as one write [G].

| # | Step | Settings | Frames | Writes | Time |
|---|---|---|---|---|---|
| 0 | Schema; readouts: vacuum, beam, wd, wdMin, frameTime, touchAlarm, pixel | none | 0 | 0/0 | 2 s |
| 1 | Normalise (playbook stage 0) | tilt 0, rot 0, srot 0, bsX 0, bsY 0, mag 100, res 512x384, dwell 6e-7; hv 2500 and etd unchanged; never write wd. Read touchAlarm after one frame | 1 | 1/8 | 3 s |
| 2 | Column align at mag 100 (playbook stage 1) | Gun: ±δ per knob, parabola on log(transmission), second round if < 90 %. Aperture, then stig centre: trilaterate from 3 probes plus the start reading. One-frame wait before every panel read [P] | 0 | 17-25/25 | 20 s |
| 3 | Map | mag 100, **res 1024x768** (shared MEMS recogniser, section 3), dwell 6e-7 (≈0.47 s per frame [G]). Stage at (0, +0.30 mm), then (0, −0.30 mm); stitch in metres | 2 | 3/5 | 5 s |
| 4 | Recognise comb | Shared comb recogniser: densest parallel-line patch filling the upper, middle and lower thirds [P]. Output: finger angle θ in stage axes, overlap-zone extent, coarse P0 from 11-16 px periods | 0 | 0 | 1 s |
| 5 | Approach | stage to C; mag 1058; srot rotates the fingers to image-vertical (sign verified in T4); res 512x384 | 0 | 2/5 | 3 s |
| 6 | L1 coarse focus (shared rule) | Metric S (row-split sharpness [P]). Five frames at wd + (−300, −150, 0, +150, +300) µm = 11.465-12.065 mm. If the peak is at the low end, extend toward the start focus: 11.315, 11.165 mm, then 11.015 mm if still at the end. If at the high end, add 12.215 mm. Then 3 frames at ±50 µm and 3 at ±15 µm around the vertex, vertex from all readings [P]. If S significance < 4 everywhere: leave focus, move 0.5·hfw along the comb, retry once | 11-14 | 11-14/14 | 14 s |
| 7 | Re-detect and plan | res 1024x768, one frame. P0 from autocorrelation across fingers (115-171 px); overlap zone = rows with 4 rims per period; compute F, M1, M2 and H | 1 | 1/1 | 2 s |
| 8 | Go to F | stage F; mag 0.127/H; res 1024x768; dwell 6e-7 | 1 | 2/4 | 2 s |
| 9 | Contrast check at F | If > 0.5 % clipped, rim peak > 90 % of full scale, or floor < 3 %: adjust contrast and brightness once [G step] | 1 | 0-1/2 | 1 s |
| 10 | L2 fine focus at F | Five frames at Δf = −120, −60, 0, +60, +120 µm using S. Then 3 at vertex ±20 µm and 3 at vertex ±6 µm using the fitted edge σ² (median over rims) | 11 | 11/11 | 13 s |
| 11 | Astigmatism at F (one shared step) | Probe stigX ±a and stigY ±a, with a = 0.25 or 0.15 chosen by T6 for both MEMS width and gap. Parabola on σ²; with a = 0.15 the vertex may be extrapolated, clamped to ±0.5 from start. Skip a knob whose σ² changes < 15 %. Refocus: 3 frames at ±6 µm | 7 | 7-9/9 | 9 s |
| 12 | Go to M1, measure | stage M1; **dwell 2e-6** (≈1.57 s per frame [G]); 1 frame; read pixel, tilt, srot, rot after it | 1 | 1-2/3 | 4 s |
| 13 | Go to M2, measure | stage M1 + 2P0·u; 1 frame | 1 | 1/2 | 3 s |
| 14 | Compute, gate, submit | sections 3 and 5 | 0 | 1/1 | 2 s |

**Totals.**
- Nominal: 58-73 writes and about 82 s of engine time.
- With request latency of about 0.3-0.5 s per call [G], that is about **105-115 s**, inside the Tier B target of 120 s.
- The previous comparable run took 101-118 s [P].
- Worst case: about 100 writes.
- One repair loop adds 3-8 writes and 8-20 s.
- Deadlines: soft 200 s, hard 420 s, absolute 540 s.
- Optional refinement stops at 130 writes; never go above 175 before submit.
- Expected score at 110 s with q ≈ 0.8: about 640.

**Dose on M1 and M2.** Dose per area ∝ dwell × pixels / area [G].
- Each L1 frame (120 µm, 512x384, 6e-7) gives about 0.6 % of one measurement frame.
- The 1024x768 re-detect frame gives about 2.6 %.
- So each measured site has received about 0.1 frame-equivalents before its own single frame.
- At 2.5 kV, six full frames moved the width by 0.03 % [P].
- The growth to 3.57 µm was seen at 15 kV [P], and this plan never leaves 2.5 kV.

**Safety.**
- Never write wd. Tilt only decreases, from 0.502 to 0.
- Read touchAlarm after steps 1, 3, 5, 8, 12 and 13.
- HTTP timeout 10 s [G]; 3 retries on reads and idempotent sets, including read timeouts [P].
- Honour Retry-After. `submit` is never retried blindly.

## 3. Measurement algorithm

**Deviations from the playbook, with reasons.**
1. **Map at res 1024x768, shared by all four MEMS challenges.**
   - At mag 100 and 512x384 the native sample is 2.48 µm.
   - The finger lines are P/2 = 6.7-10 µm apart, which is only 2.7-4 samples per cycle, close to Nyquist.
   - At 1024x768 the frame takes about 0.47 s; the cost is under 1 s per run.
   - Decided for all four by test X2. If X2 rejects it, all four map at 512x384 and this plan follows.
2. **L2 focus frames at 1024x768 (shared MEMS protocol).** The σ metric resolves a rim about 90 nm wide. At 512x384 the native samples would be 59-78 nm.
3. **Two fresh measurement sites, 2P apart.** The playbook takes a measurement and a confirmation frame. This plan takes them at different sites, so the confirmation also tests site-to-site consistency and neither site sees two frames.
4. **Sharpness gate G5.**
   - The playbook's σ ≤ feature/10 is replaced by σ ≤ σ_max from E3 on the deblurred fit.
   - Placeholder until E3: σ ≤ 2.0 px [G].
   - The raw half-maximum moves about 0.2-0.3σ per edge outward. At σ = 2.5 px that is about 45 nm, or 1.5 % of a 3.1 µm width. Only the blur-explicit fit makes a σ gate compatible with the 2 % tolerance.
5. **Cross-check G8.**
   - Closure 2w + g_n + g_w = P_edges is an identity for any convention: logged, never gated.
   - The check is P_edges against the autocorrelation period P_ac, which does not use edge positions.
6. **Stig probe amplitude chosen by T6**, shared with um-mems-gap. Live errors were 0.12-0.31 knob units [P], so ±0.15 needs extrapolation.

**Raw frames to one number.** Steps 1-11 run identically on frame M1 and frame M2.
Inputs: frame I (768×1024, float); readouts pixel p (m), tilt, srot, rot.

1. **Saturation.** Count pixels at 0 and at 65535. More than 1 % fails G6.

2. **Skew.**
   - Build 16 column profiles from strips of 48 rows each.
   - Cross-correlate each with the centre strip, with a parabolic sub-pixel peak.
   - A linear fit of shift against row gives θ, to better than 0.05°.
   - Shear every row by −(r − 384)·tan θ, cubic interpolation.
   - Distances along x are multiplied by cos θ.

3. **Row blocks.**
   - Split into 32 blocks of 24 rows. Profile f_b(x) = row mean.
   - Reject a block if its normalised correlation with the median profile is below 0.98, or if its gap-floor level is more than 3 MAD off. This removes tips, roots, dust, and the thin arms on seeds 3 and 7 where they cross the gaps [P].
   - Require ≥ 16 valid blocks.
   - Mean profile f = mean over valid rows. In M2, drop the 0.2P strip that M1 already imaged.

4. **Rims.** Smooth with a Gaussian, s = 1 px. Rims are local maxima with prominence ≥ 30 % of the median rim-to-floor contrast. Expect 4 per period.

5. **Period.**
   - **P_ac:** autocorrelation of f, longest lag near P0 whose harmonics are all present (anti-harmonic rule), parabolic refinement.
   - Assign rims to 4 classes by position modulo P_ac.
   - **P_edges:** least-squares comb fit x_{c,k} = x_c + k·P on the e_out positions from step 6, with P common to all classes.
   - Rims that fit no class within 0.03·P are dropped. Arms running inside gaps are the likely cause [G].

6. **Edges: shared blur-explicit fit.** For every rim, on the mean profile and on each valid block:
   - **Window.** From the centre of the adjacent gap to the centre of the adjacent finger, at least 8 px on each side. Reorient to x′ pointing from gap into finger.
   - **Model A (H-out).** Sharp step at e with an exponential rim decaying into the finger, blurred by a Gaussian σ:
     f(x′) = L + (T − L)·Φ((x′ − e)/σ) + A·exp(σ²/(2λ²) − (x′ − e)/λ)·Φ((x′ − e)/σ − σ/λ)
   - **Model B (H-pk).** Step at e plus a Gaussian line centred on e of intrinsic width r. Observed line width √(r² + σ²), amplitude A·r/√(r² + σ²).
   - **Fit.** `scipy.optimize.least_squares`, method trf.
     - Bounds: σ ∈ [0.3, 6] px, λ and r ∈ [0.3, 20] px, A ≥ 0.
     - Initial values: L = median of the central half of the gap, T = finger-centre median, A = peak − T, e = raw half-maximum, σ = 1 px, λ = r = 2 px.
   - **Recorded per rim:**
     - e_A, e_A + λ (rim centroid), σ_A, λ, residual RMS;
     - e_B, σ_B, residual RMS;
     - raw E_out (half-maximum, outer flank), raw E_pk (parabolic vertex), raw E_in (half between peak and plateau, inner flank).
   - **Defaults.**
     - Primary convention e_out = e_A, unless E1 selects otherwise.
     - If model A's residual is more than 2× the noise RMS, use raw E_out with a blur correction Δ = k·σ, where k is tabulated in E3, and flag the result.
   - Every mean and block profile is written to the trace, so any convention can be recomputed offline without new code.

7. **Intervals.** Between successive rims each period holds four intervals a, b, c, d.

8. **Finger or gap.** Brightness is never used: fingers can image darker than gaps [P].
   - (a) The finger pair is {a, c} or {b, d}, whichever has the smaller relative difference. Accept it if the other pair differs by at least 2× more.
   - (b) Tie-break: in the 120 µm frame a finger interval ends in a U where its two rims join; a gap interval opens out.
   - (c) Second tie-break: the steep rim flank faces the gap [G].
   - (d) Type (root check). Follow each finger to its root in the 120 µm frame.
     - A root body with a periodic hole texture (holes about 7.2 µm [P]) means moving; a solid body means anchor.
     - If no roots are in view: one stage move of 60 µm along the finger axis, 1 frame, then decide.
     - Types alternate, so one decided finger fixes all of them.

9. **Per-finger width.**
   - w_i = (e_right − e_left)·p·cos θ, taken as the median over valid blocks.
   - The mean-profile fit must agree within 0.2 % (G8d).
   - Gaps are computed the same way.

10. **Outliers.** Drop fingers with |w_i − median| > 3·1.4826·MAD. Expect about 4 fingers per frame.

11. **Per-frame result.** w_m, w_f, g_n, g_w, P_edges and P_ac, in every convention.

12. **Combine frames.**
    - If |w(M1) − w(M2)| ≤ 0.5 %, use the mean.
    - Otherwise run the G6 repair, and the fallback uses the frame with smaller σ.

13. **Type rule** (section 1).
    - T0 says equal: value = median over all fingers of both frames.
    - T0 says unequal: if |w_m − w_f| > 1 %, run the root check; value = w_m.

14. **Units and geometry.**
    - value = w_px·p·cos θ, where p is the readout pixel after the frame.
    - Cross-check p against hfw/1024 and 0.127/mag. If they differ by more than 0.1 %, log it and keep the readout.
    - No tilt correction: G2 requires tilt ≤ 0.02 rad, and cos 0.02 = 0.9998.
    - The width lies along the fast-scan axis, so pixel anisotropy along y does not enter.
    - Assert 1e-7 < value < 1e-4 m before submit.

**Statistics.** Each value pools ≥ 16 blocks × 24 rows, about 4 fingers and 2 sites. Random fit noise is ≤ 0.1 % [G, T1], so systematics dominate.

## 4. Error budget

Relative to w ≈ 3.1 µm; tolerance 2 % = 62 nm.

| Source | Size | nm | Basis |
|---|---|---|---|
| Edge convention, if unsettled | **6 %** | 190 | E_pk vs raw E_out on seed 4 [P]. Fatal; must be removed by E1 |
| Residual convention doubt after E1 passes | ≤ 0.7 % | 22 | [G]: spread across kV of the chosen convention |
| Blur residual after the deblurred fit, σ ≤ σ_max | ≤ 0.25 % | 8 | Gate defined from E3 [G]. For comparison, raw half-maximum at σ = 2.5 px is about 1.5 % |
| Edge-model mismatch (model A shape) | ≤ 0.2 % | 6 | [G], T1 and E3 |
| Pixel scale (readout vs true) | ≤ 0.2 % | 6 | [G], stage-shift test T4 |
| Scan nonlinearity across the frame | ≤ 0.2 % | 6 | [G], bounded by G8a, G8b and the M1/M2 agreement |
| Dose (about 1.1 frame-equivalents per site at 2.5 kV) | ≤ 0.05 % | 2 | 0.03 % over 6 frames [P] |
| Sub-pixel fit and noise | ≤ 0.1 % | 3 | [G], T1 |
| Tilt residual ≤ 0.02 rad | 0.02 % | 1 | geometry |
| Skew after shear | < 0.01 % | < 1 | geometry |
| Upsampling | 0 | 0 | native 1024x768 |
| Moving vs fixed type | 0 if T0 says equal (G8e enforces ≤ 1 %); 0 if unequal and the root check succeeds | n/a | T0 |

**Totals.**
- RSS excluding the convention: about 0.44 %.
- Including the post-E1 residual: about **0.83 %**, which is tol/2.4. That gives q ≈ 0.79 if q is linear [G].
- If E1 does not settle the convention, the outcome is two-valued: 0 or about 6 % error. Live gates cannot detect that, which is what the pre-registered hedge in section 5 covers.

## 5. Submit gates and fallbacks

The agent always submits. Gates only decide whether to spend a repair loop.

| Gate | Pass condition | On failure |
|---|---|---|
| G1 beam | transmission ≥ 90 %; wobble ≤ 0.5 px at mag 100; stig shift ≤ 0.3 px | One more align round. If the gun is still < 50 %, measure with dwell 6e-6 |
| G2 geometry | readouts after one frame: tilt ≤ 0.02 rad, rot ≤ 0.02 rad, srot within 0.02 rad of the intended value | Re-set (1 write). Never measure tilted |
| G3 identity | 4 rims per period; finger pair resolved by 8a or a tie-break; P_ac within 2 % of P0; P in 4-60 µm | Measure the fallback site M3 = M1 − 1.2P (between F and M1): 1 move + 1 frame |
| G4 sampling | finger ≥ 40 px; ≥ 1 full motif plus the repeat edge; ≥ 16 valid blocks | Re-set mag to 0.127/H (1 write), re-acquire on a fresh site |
| G5 sharpness | median σ_A ≤ σ_max (E3; placeholder 2.0 px [G]); σ_A ≤ 1.3× the best σ seen at F; model residual ≤ 2× noise | One L2 refine at F (3 frames, ±6 µm), then M3 |
| G6 stability | saturation < 1 %; charging readout off; brightness difference between frames < 5 %; \|w(M1) − w(M2)\| ≤ 0.5 % | Clipping: contrast −10 % at F, then M3. Disagreement: measure M3, take the median of three |
| G7 precision | standard error over blocks and fingers ≤ 0.5 % | Pool both frames; if still failing, add M3 |
| G8 cross-check | (a) \|P_edges − P_ac\|/P ≤ 0.3 %; (b) comb-fit residual RMS ≤ 0.2 % of P; (c) same-type finger spread ≤ 1.5 %; (d) block median vs mean-profile fit ≤ 0.2 %; (e) if T0 says equal, \|w_m − w_f\|/w ≤ 1 %. Closure 2w + g_n + g_w is logged only (identity) | Re-run the assignment with block correlation 0.99 and the class tolerance 0.02·P. If still failing, M3 |
| G9 plausibility | 0.9 µm ≤ w ≤ 13 µm and 0.1 ≤ w/P ≤ 0.4 | Swap the finger and gap pairs and recompute; keep the swap if G8 then passes |

**Policy.**
- All gates pass: submit at once.
- A failure allows at most 2 repair loops, and only while t < 200 s and writes < 130.
- Otherwise submit by this ladder:
  1. Gated value.
  2. Best ungated value from a measurement-hfw frame (smallest σ).
  3. Deblurred-e_out width from the 1024x768 frame at 120 µm (26-37 px per finger; about 1-2 % error [G]).
  4. 3.44 µm, the median of the sandbox widths [G].
- At t ≥ 420 s, submit the best available estimate immediately.
- Confidence (logs only) = weighted fraction of gates passed.

**Run order and team hedge (pre-registered).**
- This challenge is scored **before um-mems-gap**.
- Its server reply (correct, or value out of tolerance) is the only thing passed on. It sets the gap run's convention flag and carries no value or coordinate. Whether that is allowed is [G]; confirm with the organisers.
- Operator 1 submits e_out, or the E1 winner.
- Only after "value out of tolerance", operator 2 runs the same code with the E1 runner-up flag. The default runner-up is model B's e_B, or the rim centroid e_A + λ if E1 ranks it second. If T0 found the types unequal, the alternative is w_f.
- Nothing measured in operator 1's run is given to operator 2.

## 6. Offline validation

All width tests use sandbox replays and recordings on dev seeds 1, 2, 3, 4, 6 and 7. The fake instrument draws fingers about 10 % wider than its own truth [F], so it is used only for plumbing, timing and outage tests.

**T0: type equality (decides the type rule).**
- Check the six geometry files `segmentation/geometry/soimems-{1,2,3,4,6,7}.json` for moving and fixed widths.
- First verify the fitting script had separate width parameters per type. If it forced equal widths, the files cannot answer.
- In that case, run `comb.measure` on the 96 training recordings, split by type (2.5, 8, 15 kV ETD and 5 kV BSE, 240 µm comb views; about 41 nm px, so about 75-105 px per finger).
- Equal means |w_m − w_f| ≤ 0.5 % on all six seeds.

**T1: synthetic profiles (unit tests).**
- Models A and B with known e, rim widths 2-4 px, σ from 0 to 3 px, shot noise, skew up to 1°, g_w ≈ w (the seed-3 case), arms inside gaps, and a crossing arm band.
- Pass:
  - Deblurred e bias ≤ 0.1 % of w over the whole σ range, while raw half-maximum shows the expected 0.2-0.3σ outward shift.
  - Correct model chosen by residual.
  - Finger and gap assignment 100 % correct.
  - Arm blocks rejected.

**E1: edge convention (decisive).**
- Per seed, after the sandbox `autoFocus` and `autoStig`, one frame each on fresh equivalent overlap-zone sites at H = 33 µm:
  - 2.5, 5, 8 and 15 kV ETD;
  - 5 kV BSE.
- Compute every convention from section 3, step 6, and for BSE the deblurred 50 % step.
- Signatures:
  - **H-out:** e_A width constant with kV, centroid and inner positions move inward with kV, BSE agrees with e_A.
  - **H-pk:** e_B width constant, model B fits better, BSE agrees with e_B.
  - **H-wall:** rim width constant in µm across kV; outer = base width, inner = top width.
- Pass: the chosen convention's spread across kV is ≤ 0.5 % on ≥ 5 of 6 seeds, and it agrees with BSE within 1 %.
- If H-wall wins, the team decides top or base before going live, and logs that decision as [G].

**E2: magnification.** H = 20, 33 and 60 µm. The offset between conventions must be constant in µm (physical), not in px (blur).

**E3: defocus (sets σ_max).**
- At the L2 vertex and at ±3, ±6, ±10 and ±15 µm, record deblurred and raw widths against σ.
- σ_max = the largest σ with |Δw_deblurred| ≤ 0.25 %.
- Also tabulate k for the raw-fallback correction Δ = k·σ.

**T4: calibration.**
- Stage shift of 20 µm measured by cross-correlation agrees with the readout pixel within 0.3 %.
- Confirm the pixel-to-stage mapping, sign and angle, at the rotated srot used for re-detection.
- Confirm stage repositioning error < 0.2P for the F → M1 → M2 moves.

**T5: dose.** At 2.5 kV, 10 frames on one site at measurement hfw. Drift must be ≤ 0.05 % per frame.

**T6: stig, shared with um-mems-gap.**
- On every seed, compare a = 0.25 against a = 0.15 with extrapolation, and both against no stig step.
- Pick the amplitude whose vertex is closer to `autoStig` and gives the smaller final σ.
- The step may be dropped for both MEMS challenges only if it changes w by < 0.2 % and σ by < 10 % on all seeds.

**X1: aperture-meter scaling (cross-challenge, affects all 16).**
- After the sandbox autos, offset apX by a known amount and read `apMeta` at mag 100 and mag 1000. Also record whether `wobble` must be on for the meter to be live.
- If the swing scales with mag, the team moves aperture alignment to a higher mag for all 16 challenges. Otherwise mag 100 stays.

**X2: map resolution (all four MEMS).**
- Run the comb recogniser at 512x384 and 1024x768 on mag-100 maps, at 2.5 kV ETD, on all six seeds and from all four MEMS start states.
- Adopt 1024x768 for all four MEMS if it is never worse and either detects more or gives smaller P0 error.

**T7: full dry runs.**
- `apply_challenge_start` with this challenge's start, on 6 dev seeds, through the full state machine.
- Reference: our module with the chosen convention on fresh sites after the sandbox autos.
- Weak independent check: Varrun's geometry fit, about ±0.24 µm.
- Continuity: raw E_out must reproduce 3.44, 4.31 and 3.11 µm [P] within 0.5 % on seeds 2, 3 and 4. The deblurred value is expected to sit (0.4-0.6)·σ below raw.

**Locate check.** The comb is found and M1, M2 land inside the overlap zone on 6 of 6 seeds, verified against the SAM geometry files rather than by eye.

**Go-live criterion.**
- 6 of 6 seeds within 1 % (tol/2) of the reference.
- All gates pass on ≥ 5 of 6.
- Median time ≤ 120 s and maximum ≤ 150 s.
- Writes ≤ 100.
- No touch alarms.
- An outage-injection run (every 7th request fails) still submits before 200 s.
- Then exactly one untouched run each on holdout seeds 5 and 10. Both must meet the same criterion. If either fails, fix and re-validate on dev seeds only.

## 7. Open questions

All eight review points are adopted; there are no disagreements.
- One refinement to point 2: measurement sites 2P apart with frames 2.2P wide overlap in a 0.2P strip. That strip is excluded from M2's statistics.
- If the gap draft placed the 2P offset along the finger axis instead, the two drafts must agree on one geometry before the shared module is frozen.

Remaining questions:
1. **Edge convention (E1):** H-out, H-pk or H-wall. If H-wall, does the organiser mean top or base width? This is the largest single risk.
2. **T0:** do moving and fixed fingers have equal widths on every seed? Did the geometry fits allow them to differ?
3. **X1:** does the aperture wobble meter scale with magnification? Does `wobble` need to be switched on for it to be live? Either answer affects all 16 challenges.
4. **X2:** does a 1024x768 map improve the shared comb recogniser enough to adopt it for all four MEMS challenges?
5. Is a multi-control `set` one write, or one per control? This decides whether the worst case is about 73 or about 100 writes.
6. Is autoFocus within the L1 bracket on soimems for all six seeds? There is one ASIC data point; here the start focus is 528 µm below wd.
7. Sign and angle of the pixel-to-stage mapping at rotated srot. Stage repositioning accuracy for the F → M1 → M2 moves.
8. Thin arms on seeds 3 and 7: do they run parallel inside the gaps (handled in step 5) or cross under the fingers (handled in step 3)?
9. T6 outcome: probe amplitude, or dropping the stig step, for both MEMS challenges.
10. Brightness and contrast units and step response, for the clipping repair in step 9.
11. Real request latency and stage-move time, which fix the 105-115 s estimate.
12. Is q linear between 0.5 and 1? This affects only the expected score.
13. Is passing this run's correct / out-of-tolerance reply to um-mems-gap, and running a pre-registered alternative convention on a second operator, within the rules? Confirm with the organisers.
