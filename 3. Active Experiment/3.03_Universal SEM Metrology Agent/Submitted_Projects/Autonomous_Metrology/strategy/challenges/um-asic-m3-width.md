# um-asic-m3-width: width of one M3 metal track (band N = 3 of the stepped passivation window), in metres

This is the shared **band-N procedure** for um-asic-m1/m2/m3/m4-width, instantiated with N = 3. Rows marked *band-N table* are the only places where the four track challenges differ.

Evidence tags: **[P]** measured live in the previous sandbox logs. **[F]** seen only on the fake instrument. **[G]** guess, to be checked offline.

## 1. What is measured

**Measurand**
- The lateral width of one metal track in the third step from the left of the passivation window.
- The window is a staircase of five equal 48 µm steps: M1, M2, M3, M4, empty. Its chip position was the same on sandbox seeds 1-4, 6 and 7 [P, Varrun's asic fits]. The recogniser never uses that position.
- The width is measured top-down at tilt 0, perpendicular to the track direction, between the two geometric edges of the metal.
- The reported value is the median over all complete tracks in the measurement frame. That tracks in one band share one width is [G]; gate G7 checks it.

**Direction.** M3 tracks run horizontally at zero stage and scan rotation [P]. The width therefore lies along world y, which is the axis that tilt squashes.

**Polarity.** The track is the metal line, not the space between lines. A swap gives a plausible wrong number, so polarity is decided explicitly (§3, step 12).

**Edge convention.** Four candidates are computed and logged for every frame:
- W_step: the material step in a blur-explicit forward model.
- W_pk: the bright-rim peaks.
- W_out: the deblurred outer flank of the rim.
- W_in: the deblurred inner flank of the rim.

The default primary is **W_step** [G]; §3 gives the reason. The final choice comes from the offline invariance test (§6, test 3). On MEMS, line centre against outer side moved the width by about 6 % [P], so this is the largest open risk.

**Expected range**
- No M3 width has ever been measured, live or fake.
- Tracks are "a few pixels wide at challenge zoom" [P, SAM log], i.e. at 86-166 nm/px.
- Thickness differs between layers and seeds [P].
- Working range **0.3-1.5 µm, central guess 0.8 µm, period about 2× width [G]**. §6, test 1 replaces this.

**Tolerance.** 2.5 % relative. Design target: total error ≤ tol/4 = 0.625 %.

| Width | Tolerance | Design target (tol/4) |
|---|---|---|
| 0.3 µm | ±7.5 nm | ±1.9 nm |
| 0.8 µm | ±20 nm | ±5 nm |
| 1.5 µm | ±37.5 nm | ±9.4 nm |

**Band-N table.** Track directions are [P]. Neighbour patterns follow from the step order.

| N | Layer | Tracks at srot 0 | srot for mid rung and measuring | Pattern at 120 µm (left \| centre \| right) | Tolerance |
|---|---|---|---|---|---|
| 1 | M1 | horizontal, many thin | ±π/2 | window edge \| H \| V | 4 % |
| 2 | M2 | vertical | 0 | H \| V \| H | 4 % |
| **3** | **M3** | **horizontal** | **±π/2** | **V \| H \| V** | **2.5 %** |
| 4 | M4 | vertical | 0 | H \| V \| empty | 2 % |

## 2. Instrument plan

**Start state:** 8 kV, ETD, 512x384, mag 1430, tilt 0.577, rot 4.341, srot −1.306, beam shift ≈ (−10.6, −10.0) µm, focus 0.61 mm short of wd.

**Canonical ASIC state: 15 kV, ETD.** At 15 kV the pad rim under the passivation is visible and there is no charging [P]. 5 kV BSE remains an offline A/B (§6, test 4).

**Conventions for the table**
- mag = 0.127/hfw and pixel = hfw/1024. The `pixel` readout always wins.
- Pixel counts assume d = 0.8 µm and p = 1.6 µm [G].
- "Native" means the scan grid when res = 512x384. The 768x1024 image is upsampled there.

| # | Step | View (hfw / mag / pixel) and pixels across the feature | Beam, scan | srot, tilt | Writes | s |
|---|---|---|---|---|---|---|
| 0 | **Normalise.** GET schema. Read vacuum, beam, wd, wdMin, touchAlarm, frameTime. One set: tilt 0, rot 0, srot 0, bsX/bsY 0, hv 15000, ETD, res 512x384, dwell 6e-7, mag 100. Read touchAlarm after the tilt change. | 1.27 mm / 100 / 1.24 µm | 15 kV ETD, 512x384 | 0, 0 | 3 (≤10 if each control is a write) | 5 |
| 1 | **Column align** (playbook §4). Gun: parabola on log transmission, at most 2 rounds (the start is 4 %). Aperture and stig centre: trilateration, with a one-frame wait before every panel read [P]. Gate G1. | same | same | 0, 0 | 22 | 25 |
| 2 | **Brightness/contrast**, one frame. Targets: 1st percentile > 2 % and 99.9th < 98 % of full scale, saturation < 1 %, ±5 steps per write [G]. The window sits at only 24 % of the background-to-pad range [P] and must not be crushed. | same | same | 0, 0 | ≤2 | 3 |
| 3 | **Map.** Frames at stage (0, ±0.3 mm) [G centres]. Window recogniser: large dim block; cutoffs 35, 25, 15 %; thin outlines removed first, because the ETD chip outline won "largest block" before [P]. Pad recogniser. Choose the pad nearest the window. G2b map aspect check. | same; pad 25-33 native px, step 19 native px | same | 0, 0 | 2 | 5 |
| 4 | **L1 coarse focus on the pad.** Move to pad centre, mag 847. Run 5 frames over wd ± 600 µm (300 µm steps), then 3 at vertex ± 100 µm, then 3 at vertex ± 30 µm. Take the vertex from all 11 readings and set it. Precise aspect check G2c on the vertex frame. | 150 µm / 847 / 146 nm (293 nm native); pad 210-275 native px, 15 µm margin top and bottom | same | 0, 0 | 2 + 11 | 14 |
| 5 | **Window frame.** Move to window centre; set mag 423 and res 1024x768. | 300 µm / 423 / 293 nm; window 819 px, step 164 px, track ≈ 2.7 px | 15 kV ETD, 1024x768, 6e-7 (≈0.47 s frame [G]) | 0, 0 | 2 | 3 |
| 6 | **Band identification** (§3, step 1). Choose step 3. Compute site B (band centre) and site A (B + 45 µm in stage Y). | — | — | — | 0 | 1 |
| 7 | **Identity frame at B**, mag 1058. Check V \| H \| V and step edges at ±24 µm. Re-centre x if off by more than 2 µm. First coarse width d_c and period p_c. | 120 µm / 1058 / 117 nm; band 410 px, track ≈ 7 px | same | 0, 0 | 3 | 4 |
| 8 | Move to A (ΔstageY = +45 µm). Set srot = +π/2 (−π/2 if +π/2 is outside the schema range) and mag 4233. | 30 µm / 4233 / 29.3 nm; track ≈ 27 px, period ≈ 55 px, ≈19 periods | same | ±π/2, 0 | 2 | 2 |
| 9 | **Mid focus rung at A.** 5 frames at f_L1 + {−100, −50, 0, +50, +100} µm, then 3 at vertex + {−20, 0, +20} µm. Vertex of log S from all 8 readings; set it. If S significance < 4 in all 5 first frames, add 2 frames at ±200 µm. Width d_m and period p_m from the vertex frame. | same | same | ±π/2, 0 | 8 + 1 (+2) | 9 |
| 10 | **Field rule** (§3, step 3): set mag for hfw = 1024·d_m/48 and dwell 1e-6. | e.g. 17.1 µm / 7430 / 16.7 nm; track 48 px, period 96 px, ≈10.7 periods | 1024x768, 1e-6 (0.8 s) | ±π/2, 0 | 1 | 1 |
| 11 | **L2 fine focus at A** on track-edge blur σ_x². 5 frames at f_mid + {−12, −6, 0, +6, +12} µm, then 2 at vertex ± 3 µm. Set the vertex. Add 2 extension frames if the vertex is at the span edge. Add 1 write if G4 forces a field change. | same | same | same | 7 + 1 (+3) | 9 |
| 12 | **Stigmation, conditional on G5** (σ_x > max(0.1·d, 1.5 px) after L2). Probe stigX and stigY at ±0.15; parabola on σ_x²; set any knob with ≥ 10 % σ² change; 2 focus frames at ±3 µm. | same | same | same | 0 (7) | 0 (8) |
| 13 | Return to B (ΔstageY = −45 µm). Set dwell 2e-6. | same | dwell 2e-6 (1.6 s) | same | 2 | 2 |
| 14 | **Measure.** ETD frames 1 and 2. *Conditional:* BSE witness frame 3 with the offline brightness/contrast preset, only if §6, test 2 did not freeze the polarity rule. | same | ETD (+BSE) | same | 0 (+2) | 4 (+4) |
| 15 | Compute, gate, submit. | — | — | — | 1 | 2 |

**Totals**

| Case | Writes | Time |
|---|---|---|
| Nominal: no stig, no BSE, no extensions | **68** | **≈89 s ideal, ≈120 s with request latency [G]** |
| With stigmation | 75 | ≈97 s ideal / ≈130 s |
| Worst: stig, BSE, mid and L2 extensions, field change | 82 (≈92 if every control in a set counts) | ≈110 s ideal / ≈145 s |

- Tier B: target submit ≤ 120 s, soft deadline 200 s, hard 420 s, absolute 540 s.
- Score factor: 0.79 at 120 s, 0.75 at 145 s.
- Write ceilings: retries allowed up to 130; never above 175 before submit.
- For scale, the lessons' align + locate took 47-98 s live [P].

**Operational rules**
- After any change, wait one frame before trusting readouts, panels or images [P]. The top rows of the first scan after a change can be stale [P].
- HTTP timeout 10 s [G]. Retry idempotent reads and sets 3 times, read timeouts included; the old client did not [P]. Never auto-retry submit.
- **Dose.** Focusing and stigmation happen at A. B only receives the low-dose 120 µm frame before measurement.
  - MEMS fingers grew 3.11 → 3.57 µm over repeated 15 kV frames [P]. Growth on ASIC is untested.
  - Footprints: A covers stage Y B+30 to B+60 µm. The measurement frame covers B ± 8.5 µm.
- **Band length.** About 80 µm of band is needed: B − 10 to A + 15, plus margin.
  - If the map shows a shorter band, put B at band start + 12 µm and A as far along as fits.
  - If the band is shorter than 60 µm, set A = B and rely on G6.
- **Stage moves.** All moves are issued in stage coordinates. A↔B is pure ΔstageY, since at rot 0 the band length runs along stage Y. No pixel-to-stage mapping is ever needed at srot = ±π/2.
- **Safety.** wd is never changed. Tilt only decreases (0.577 → 0). touchAlarm is read after every stage or tilt change.

## 3. Measurement algorithm

### Deviations from the playbook, and why

1. **Primary edge is the model step W_step, not E_out.**
   - E_out sits about 1.18·σ outside the step on each edge.
   - At d = 48 px, a 1 px change in blur moves W_out by 2·1.18/48 ≈ 4.9 %, which exceeds the 2.5 % tolerance.
   - The focus residual differs between runs, so E_out cannot be stable for sub-µm tracks. On MEMS (3-4 µm wide) the same effect was 3-4× smaller relative, which is why E_out looked fine there [P].
   - All candidates are logged deblurred, so §6, test 3 can choose any of them without new code.
2. **A 300 µm whole-window frame.** M3 is an interior band with near-identical neighbours, and a one-band slip is a silent zero. Only a frame showing all five steps allows counting from both ends.
3. **L1 on a bond pad, not on the target.**
   - L1 at 120 µm on M2, M3 and spiral landed 180-780 µm from autoFocus while looking sharp [P]. Aliasing of fine tracks is a [G] explanation.
   - On an ASIC pad, the same L1 recipe landed 17-21 µm from autoFocus [P].
   - Pad edges are large and cannot alias.
   - The view is 150 µm rather than 120 µm so that an 81 µm pad fits in the 112 µm frame height despite 7-9 µm centring error [P].
4. **Three focus rungs (L1 pad, mid 30 µm, L2).**
   - L1 can be off by up to about 110 µm at close-up [P].
   - With the playbook's blur model, 40 µm of defocus is 0.4 µm of blur, half a track. A single ±12 µm L2 span cannot start from L1.
   - The mid rung at 30 µm has 29 nm pixels, so a 0.8 µm track is about 27 px and cannot alias. It spans ±100 µm, then refines to about ±5 µm [G]. This is well inside the L2 span of ±12 µm.
5. **Field rule hfw = 1024·m/48**, where m = d_m, the width estimate from the mid-rung vertex frame. The track is placed at 48 px.
   - The playbook's 12-20·d would give 51-85 px. 48 px keeps 20 % margin over the 40 px gate after a ±5 % error in d_m, and fits about 21·duty periods (≈10 at duty 0.5).
6. **res 1024x768 from step 5 onwards, focus frames included.** L2 fits blur widths on native pixels, and toggling res costs 2-4 writes. The cost is about 0.35 s per frame × 16 frames ≈ 6 s (1.2 % of the score).
7. **Stigmation is conditional.**
   - Only blur across the tracks (σ_x) affects the 1-D width. L2 measures σ_x directly, and astigmatism of any orientation that leaves blur across the tracks shows up as σ_x above the gate.
   - The probe runs only when the gate fails. It is budgeted in the worst case and is expected to trigger often, because start stig errors of 0.1-0.3 visibly smeared pad detail [P].
8. **BSE witness frame only if §6, test 2 fails to freeze an ETD polarity rule.** With a frozen rule the frame buys nothing.

### Step by step

**1. Band identification** (300 µm frame, srot 0, tilt 0)
- Take the column profile of the rows inside the window. Find the 6 strongest vertical step edges with a derivative-of-Gaussian (σ = 2 px), each above 6× noise. Require 5 intervals of 164 ± 16 px (48 µm ± 10 %).
- In each step, compute the structure tensor (3 px Gaussian window) to get coherence c and orientation. Expect H, V, H, V, ∅, where ∅ has the lowest high-pass energy.
- Choose step 3 and confirm it is also step 3 counting from the right.
- If c < 0.3 in a step (tracks unresolved at 293 nm), its orientation is "unknown". Identity then rests on the count plus the ∅ test, and step 2 becomes mandatory.
- B = the midpoint of the step-3 edges in x, at band mid-length in y. Convert to stage coordinates with the srot = 0 formula.

**2. Identity and centring** (120 µm frame at B)
- The step edges must lie at ±205 px (±24 µm). Re-centre x to their midpoint if it is off by more than 2 µm.
- Scale check: the 48 µm step width must read within ±3 %.
- Pattern: the centre strip (±20 µm) must be H with c ≥ 0.5, and both strips at ±(28-44) µm must be V.
- Coarse estimate: y-profile over the central ±15 µm in x, then the estimators below, giving d_c and p_c. These are used only for G8 and ladder rung 5.

**3. Field rule** (after the mid rung)
- d_m and p_m come from the mid-rung vertex frame using steps 5-11.
- Set hfw = clip(1024·d_m/48, 6.4 µm, 40 µm).
- If hfw/p_m < 5.5, set hfw = 5.5·p_m and accept d ≥ 25 px.
- If d_m failed, set hfw = 25 µm and apply the rule again after the first L2 frame.
- Band boundaries are 24 µm from the centre along image y, outside any frame with hfw ≤ 40 µm (half-height ≤ 15 µm) even with 6 µm of centring error.

**4. Frame checks**
- Read srot, tilt and rot after a one-frame wait.
- pixel = readout, cross-checked against hfw/1024 and 0.127/mag. Log a mismatch above 0.1 %.

**5. ROI**
- Take row means and d/dy. Exclude rows within ±2 µm of any horizontal edge above 6× noise.
- Require ≥ 400 contiguous rows; ≥ 300 is accepted with a confidence penalty.

**6. Skew angle**
- Shear row r by (r − 383.5)·tanθ with Fourier sub-pixel shifts.
- Scan θ over ±3° in 0.25° steps, maximising Σ(dP/dx)². Refine with a parabola, then ±0.3° in 0.02° steps. Target 0.05°.

**7. Profile**
- P(x) = mean of the sheared raw rows. No mask, no threshold.
- Noise σ_P = std(P_odd − P_even)/2.
- Subtract a degree-2 polynomial fitted to P smoothed over 2·p.

**8. Period**
- From the FFT, take the longest period whose peak is above 5× the noise floor and whose integer harmonics explain every peak above 20 % of the maximum. This is the anti-harmonic rule; on the grating the strongest peak was the third harmonic [P].
- Refine with a comb fit a_k = a0 + k·p on the fitted rising edges.

**9. Fold.** Compute φ = (x − x0) mod p in 0.25 px bins. The non-integer p gives sub-pixel phase diversity, producing the cell profile c(φ).

**10. Forward model on the fold** (periodic wrap k = −1, 0, 1):
c(φ) = L0 + (L1 − L0)·[Φ((φ−a)/σ) − Φ((φ−b)/σ)] + A·[g(φ−a−δ; s) + g(φ−b+δ; s)], with s = √(s_int² + σ²).
- Fit with `least_squares`, initialised from the DoG extrema. A = 0 is allowed (BSE).
- Outputs: a, b, σ, A, δ, s_int, and CNR = |L1 − L0|/σ_P.
- In L2 the fitted σ of the focus frames is the focus metric σ_x.

**11. Width candidates** for the track interval (px):
- W_step = b − a, or p − (b − a) if the track is the low interval.
- W_pk = distance between the bounding rim peaks.
- W_out and W_in = the rim peaks ∓ 1.1774·s_int. These are deblurred because s_int excludes σ.
- Primary = the offline choice, default W_step.

**12. Polarity**
- The ETD rule is frozen offline (§6, test 2), e.g. "metal = higher plateau at 15 kV ETD" [G].
- If test 2 did not freeze it, BSE frame 3 votes: metal is the higher plateau, since Al has higher Z than oxide [G].
- If the votes disagree, the offline rule wins and confidence is reduced.
- If |duty − 0.5| < 0.006, both readings are within tolerance and polarity is moot.

**13. Per-track widths**
- Refit each track on the unfolded P with L0, L1, σ, A, δ and s fixed from the fold, so only a_k and b_k are free.
- Keep tracks whose edges lie ≥ 3σ + 5 px inside the frame. This gives n tracks.

**14. Convert.** w = W_px · pixel · cosθ / cos(tilt_readout). The width lies along world y, the axis squashed by tilt in the view rule [P]. With residual tilt ≤ 0.02 rad the correction is ≤ 0.02 %.

**15. Aggregate**
- Frame value = median_k w_k. The folded W must agree within 0.3 %.
- SE = 1.4826·MAD/√n. Spread = MAD/median.
- Closure: mean track + mean space = p_comb within 0.3 %.

**16. Final value**
- Mean of ETD frames 1 and 2 if G6 passes; otherwise frame 1 (the less dosed).
- If BSE frame 3 was taken, it is a G8 cross-check after subtracting the offline ETD−BSE offset.

**17. Units.** Assert 1e-8 < value < 1e-5 m.

## 4. Error budget

| Source | Size before mitigation | After mitigation | Basis |
|---|---|---|---|
| Band slip (wrong layer) | binary → 0 | three checks: count from both ends, H/V pattern at 300 and 120 µm, step edges at ±24 µm | [P] slip risk, [G] checks |
| Polarity swap | binary → 0 unless duty ≈ 0.5 | frozen offline rule; BSE vote if not frozen | [G] |
| Edge convention | up to ~6 % (MEMS line centre vs outer side) | ≤ 1 % once chosen by test 3 | [P] / [G] |
| Blur dependence of the edge | E_out: 2.4·σ/d ≈ 5-7 % at σ = 1.5 px, d = 48 px | model step or deblurred flank ≤ 0.5 % | [G], arithmetic |
| Focus residual after L2 (≤ 3 µm ≈ 30 nm blur ≈ 2 px) | affects E_out strongly | W_step insensitive to first order; G5 caps σ | [G] blur model |
| Astigmatism (blur across tracks) | unknown, smeared pad detail [P] | σ_x gate plus conditional probe | [P] / [G] |
| Pixel scale (readout vs true) | unknown | ≤ 0.3 % (stage-shift test) | [G] |
| Residual tilt ≤ 0.02 rad | 0.02 % | /cos(tilt) | [P] view rule |
| Tilt not applied (stays 0.577) | −16 % | caught by G2 readout, G2b (5 %), G2c (1 %) | [P] |
| Skew residual 0.05° | < 0.01 % | — | arithmetic |
| Random edge noise (0.05-0.1 px per edge, 768 rows, n ≥ 5) | 0.1-0.25 % | — | [G] |
| Scan drift or distortion | ≤ 0.2 % [G] | G6 shift < 1 px | no charging on asic [P] |
| Dose growth at 15 kV | MEMS +15 % over many frames [P] | ≤ 0.3 % (fresh site B, 2 frames compared) | [G] |
| Interpolated pixels at 512x384 | ~0.5 px per edge | 0 (measured at 1024x768) | [P] upsampling |
| Real track-to-track variation | unknown | median; G7 spread ≤ 3 % | [G] |

- RSS of the continuous terms after the offline work: √(1² + 0.5² + 0.3² + 0.3² + 0.25² + 0.2²) ≈ **1.3 %** against 2.5 %, so q ≈ 0.74 if q is linear [G].
- If the edge convention is not settled offline the budget is about 6 % and the run fails. §6, test 3 is a go-live blocker.

## 5. Submit gates and fallbacks

**Policy**
- All gates pass → submit.
- A gate fails before the 200 s soft deadline with fewer than 2 retries → repair that gate only.
- Otherwise → submit from the ladder.
- The agent always submits.

| Gate | Pass condition | On failure |
|---|---|---|
| G1 beam | transmission ≥ 90 %; wobble ≤ 0.5 px; stig shift ≤ 0.3 px | One more round. If the gun is still below 50 %, continue with 4× dwell throughout. |
| G2 geometry | readouts \|tilt\| ≤ 0.02, \|rot\| ≤ 0.02, srot within 0.02 rad of target; \|θ\| ≤ 3° | Re-send the set once (1 write). If tilt still reads non-zero, continue and correct by /cos(tilt). If θ > 3°, check rot. |
| G2b map aspect | pad \|1 − h/w\| ≤ 5 % from sub-pixel side fits (pad 25-33 native px; catches unapplied tilt ≥ 0.32 rad, i.e. ≥ 5 % squash) | Treat as tilt not applied: re-send tilt 0, re-map (1 + 2 writes). |
| G2c pad aspect at L1 | \|1 − h/w\| ≤ 1 % [G] on the 150 µm vertex frame (pad 210-275 native px) | Same as G2b. If the readout says tilt 0 and isotropy (§6, test 6) passed, log it and continue. |
| G3a identity, 300 µm | 5 steps of 164 ± 16 px; step 3 counts from both ends; rightmost step empty; H, V, H, V, ∅ where c ≥ 0.3 | Retake at hfw 400 µm (1 write). |
| G3b identity, 120 µm | centre H (c ≥ 0.5); both flanks V; edges at ±24 ± 3 µm | Centre V with H on the left → shift −48 µm in x; H on the right → +48 µm. Retake once (2 writes, 3 s). A second failure proceeds on the G3a count with low confidence. |
| G3c identity, measurement | tracks vertical in the srot = π/2 frames | Return to step 7. |
| G3d polarity | rule frozen offline, or ETD and BSE votes agree, or \|duty − 0.5\| < 0.006 | Use the offline or ETD rule; confidence −0.3. |
| G4 sampling | d ≥ 40 px (≥ 25 px only under the 5.5-period exception); ≥ 5 complete tracks; ROI ≥ 400 rows; period ≥ 20 px | Re-apply the field rule after the first L2 frame (1 write). |
| G5 sharpness | σ_x ≤ max(0.1·d, 1.5 px) and ≤ 0.1·space; CNR ≥ 20; mid-rung S significance ≥ 4 | In order: L2 extension (2 frames); stigmation probe (step 12); full refocus (mid rung + L2) at fresh site A′ = B − 45 µm. |
| G6 stability | saturation < 1 %; `charging` off; brightness change frame 1→2 < 5 %; cross-correlation shift < 1 px; widths of frames 1 and 2 within 0.6 % | Take a frame at fresh site B′ (ΔstageY −45 µm, 1 write) and use the agreeing pair. If frame 2 is wider (growth), use frame 1 only. |
| G7 precision | SE ≤ 0.6 %; spread ≤ 3 % | Bimodal histogram → majority mode, flagged [G]. Otherwise add one frame at B′. |
| G8 cross-check | closure ≤ 0.3 %; fold vs per-track ≤ 0.3 %; d_m (30 µm view) vs fine ≤ 4 %; d_c (120 µm) vs fine ≤ 15 %; ETD vs BSE (offset removed, if taken) ≤ 0.8 % | Closure failure → refit with exactly 2 edges per period. ETD/BSE disagreement → submit ETD unless ETD failed G5 or G6 and BSE passed. |
| G9 plausibility | 0.1-5 µm before dev data; afterwards 0.3-3× the dev-seed M3 range; width < period | Recompute with the next fundamental candidate (harmonic slip). |

**Ladder** (first available wins):
1. Gated ETD value at B.
2. Ungated fine value at B.
3. Fine value from the L2 vertex frame at A (dosed, focused).
4. d_m from the mid-rung vertex frame (29 nm px, about 27 px per track).
5. d_c from the 120 µm frame (about 7 px per track).
6. Median of the dev-seed M3 range.

**Deadlines.** At 420 s, stop and submit from the ladder. Submit is never auto-retried: on a timeout, read the run status first. Confidence is the weighted fraction of gates passed, calibrated offline, and never blocks a submit.

## 6. Offline validation

All tests run in the sandbox with `apply_challenge_start(inst, "um-asic-m3-width")` on dev seeds 1, 2, 3, 4, 6 and 7, saving every frame and readout to a replay corpus. One run per seed images all four bands, so the corpus also serves M1, M2 and M4. The fake instrument is used for code paths only, because its track geometry and tilt model are wrong [F].

1. **Range.** Measure M3 width and period on 6 seeds after sandbox autoFocus and autoStig. This replaces the [G] range, G9 and ladder rung 6.
2. **Polarity rule.** Compare track plateaus with a bond pad (known Al) and with the empty fifth step, at 15 kV ETD and BSE.
   - The rule is frozen, and the BSE witness frame dropped, if it holds on 6/6 seeds with a plateau separation ≥ 5·σ_P.
   - Otherwise the witness frame is enabled and its brightness/contrast preset fixed.
3. **Edge convention (go-live blocker).** On 3 seeds, at fresh sites, compute W_step, W_pk, W_out and W_in under:
   - 2.5, 8 and 15 kV ETD; 5 and 15 kV BSE;
   - hfw at 0.5× and 1× the field rule;
   - focus at 0 and ±15 µm.

   Pick the candidate with the smallest spread across conditions. Voltage changes the look, not the positions, and the rim thins at low kV [P].
   Pass: spread ≤ 1 %, and blur sensitivity ≤ 0.3 % per px of σ.
4. **Detector A/B.** 15 kV ETD against 5 kV BSE: CNR, dose growth (10 frames on one site, drift ≤ 0.3 %) and polarity clarity. Switch the default only on ETD growth or polarity ambiguity.
5. **Recognisers and identity.**
   - Window, pad and G3a/G3b on all 6 maps, plus the 600 µm 15 kV recordings.
   - Inject slips by centring on M2 and on M4. Pass: 6/6 correct, every injected slip flagged with the right shift direction.
6. **Scale and geometry.**
   - Stage-shift test, 20 µm on a pad: agreement with the readout pixel within 0.3 %.
   - Width at srot +π/2 against −π/2, and period along y at srot 0 against along x at π/2: within 0.3 %.
   - An srot change keeps the centre feature within 1 µm.
   - Tilt-check injection: leave tilt at 0.1, 0.3 and 0.577 rad. G2b must catch 0.577, G2c must catch ≥ 0.14 rad, and G2c must not false-alarm at tilt 0 on 6/6 seeds (this sets its threshold).
7. **Focus ladder.**
   - Pad L1 within ±40 µm of autoFocus on 6/6 seeds (17-21 µm on seed 2 [P]).
   - Mid-rung vertex within ±5 µm of autoFocus.
   - L2 σ_x vertex within ±2 µm of the minimum-width-spread focus.
   - Record how often G5 trips from the challenge start state, and how much the stig probe reduces σ_x. If it trips on ≥ 4/6 seeds, make the probe unconditional and re-total the plan.
8. **Full dry runs** on 6 dev seeds with autos locked, from the challenge start state. Pass:
   - value within tol/2 (1.25 %) of the autos-based reference using the chosen convention;
   - all gates pass;
   - median time ≤ 120 s, worst ≤ 200 s;
   - writes ≤ 85.
9. **Fault injection.** Read timeouts, a frozen panel, tilt not applied, a step edge in the ROI, and L1 deliberately 150 µm off (the mid rung must recover via its ±200 µm extension). Each must produce the correct gate response and a submit.
10. **Holdout.** One untouched pass on seeds 5 and 10 after freezing everything. Pass: within tol/2 on both.

## 7. Open questions

- **Organisers' edge convention** for track width: test 3 constrains it but cannot prove it. All candidates are logged, so a second operator can switch.
- **Metal polarity** at 15 kV ETD in the stepped window, and therefore whether the BSE witness frame is needed (test 2).
- **M3 width and period range**, and track uniformity within a band (test 1).
- **Band length**: does A at B + 45 µm fit? The map shows it live.
- **Pad-to-window distance and chip flatness.** The mid-rung span (±100 µm, extendable to ±200 µm) is meant to absorb any focus change between pad and window [G].
- **Blur model** (blur ≈ 0.01 × defocus) behind the mid-rung and L2 spans [G]. Test 7 checks it.
- **Write accounting** for multi-control sets: about +10 writes in the worst case, still under 95.
- **srot range** (is +π/2 allowed?) and the scan-rotation pivot (test 6).
- **Why the old L1 on M2/M3 landed 180-780 µm** from autoFocus [P, unresolved]. Moving L1 to the pad avoids it either way.
- **Gun alignment after the 8 → 15 kV change.** hv is set before the gun; `gunTransmission` is re-read for free.
- **Dose growth** on ASIC metal at 15 kV (test 4).
- **Scored chip layout.** Does it keep the five-step window? It did on all six sandbox seeds [P]; the recogniser does not rely on its position.
- **Team hedge** (a second operator rerunning with the alternative convention): confirm fair use with the organisers.
- **Review points.** All five are adopted. Two readings to confirm against the canonical text:
  - The field rule's m is taken to be the coarse track width from the mid rung, which puts the track at 48 px.
  - The 1 % pad-aspect check G2c on the L1 frame is an addition. G2b on the map uses the requested 5 %, and G2c's 1 % threshold is a guess to be set by test 6.
