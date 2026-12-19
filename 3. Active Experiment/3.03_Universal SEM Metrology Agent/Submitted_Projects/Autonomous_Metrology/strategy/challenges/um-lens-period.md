# um-lens-period: lattice constant (row spacing along a principal axis) of the uniform square pillar test lattice beside the metalens

## 1. What is measured

**Measurand.** The brief asks for the row spacing of the uniform square test lattice, measured along a principal axis.

- For a square lattice this is the lattice constant *a*: the centre-to-centre distance between adjacent pillar rows, measured perpendicular to the rows.
- It is **not** any of these look-alikes:

| Wrong answer | Value | Error |
|---|---|---|
| Diagonal row spacing | *a*/√2 | −29 % |
| Second harmonic | *a*/2 | −50 % |
| Value squashed by residual tilt | *a*·cos 0.45 | −10 % |
| Wrongly "corrected" sub-harmonic basis | √2·*a* or 2*a* | +41 % or +100 % |

- Unit: metres.

**No edge convention is needed.** A period is the spacing of pillar centres, and centres do not depend on where an edge is placed on the rim. At tilt 0 every pillar is projected the same way, so top, bottom and mid-height give the same answer. The largest open risk in the playbook (section 8.4) therefore does not apply here.

**Expected range.**

| Source | Value | Tag |
|---|---|---|
| Seed 2: full practice run / our estimator after the sandbox autos | 0.4497 / 0.4491 µm | [P] |
| Seed 4: same | 0.4684 / 0.4690 µm | [P] |
| Test lattice size | ≈ 59.8 µm square on seeds 1-4, 6, 7 | [P, SAM log entry 22] |
| Plausibility window (G9) | 0.135-1.4 µm (0.3-3×) | |
| "Surprise" flag only, never a block | 0.40-0.53 µm | [G] |

**Tolerance.** ±1.5 % ≈ ±6.9 nm at 0.46 µm (±6.7 nm at 0.45 µm, ±7.0 nm at 0.47 µm). Design target: total error ≤ tol/4 ≈ ±1.7 nm (0.375 %).

## 2. Instrument plan

### 2.1 Shared test-field module (TFM): used unchanged by um-lens-period and um-lens-pillar-diameter

All of TFM is one code path. Its constants live in one `TESTFIELD` block in `config.py`, so the two challenges cannot drift apart. The pillar strategy must be edited to call TFM and to use its numbers instead of its own (see section 7, item 1).

**Beam.** 1.5 kV, ETD, spot 6 (left at its start value), `tilt = rot = srot = 0`, `bsX = bsY = 0`.
- 1.5 kV is the only setting tested that kept test-field brightness flat over 8 frames (38 → 38 %). At the start settings it ran away (61 → 78 %) [P].
- Lens period was measured live at 1.5 kV ETD with a 15 µm view, landing 0.13 % from the autos-based value [P, Langa entries 7 and 9].
- hv is set once, in step 0, so the hv-dependent image shift (up to 3 µm [P]) never happens mid-run.

**Recogniser.** One rule set for both challenges.
- Lens = the largest disc, prior diameter 309-437 µm. Accept ≥ 250 µm.
- Test field = a solid square that passes all of:
  - side 45-75 µm (prior 59.8 µm on all six dev seeds; ±25 % allows for unknown scored seeds);
  - fill ≥ 0.85 of its bounding box;
  - aspect ratio 0.9-1.1;
  - nearest such square to the lens.
- The fill rule rejects the alignment cross, which is not the target [P].
- Brightness cutoffs 35 / 25 / 15 %, thin outlines removed first, and an empty map returns nothing [P].

**Site table.** All sites are computed from the square's measured centre *c* and side *s*, found at the 120 µm view. Offsets are in image coordinates at srot = tilt = rot = 0, so the stage move is Δstage = −(image offset).
- o_x = min(15 µm, s/2 − 12.5 µm)
- o_y = min(11 µm, s/2 − 10.6 µm)

| Site | Position | Use |
|---|---|---|
| S_f | c + (−o_x, −o_y) | sacrificial focus site |
| S_m | c + (+o_x, +o_y) | measurement site |
| S_m2 | c + (+o_x, −o_y) | spare, fresh |
| S_m3 | c + (−o_x, +o_y) | spare, fresh |

- At s = 59.8 µm this gives (±15, ±11) µm.
- A 15 × 11.25 µm frame then has 7.4 µm margin to the x edges and 13.3 µm to the y edges.
- Neighbouring frames are separated by gaps of 15 µm in x and 10.8 µm in y.
- At the lower limit s = 45 µm, margins are still ≥ 5 µm and gaps ≥ 5 µm.
- The pillar task zooms tighter, centred on the same S_m, so its frame stays inside this footprint.
- Each site is used for one purpose only, because close-ups burned a dark mark into this lattice [P].

**Focus ladder.**
- L1 at a 120 µm view on the square's edges.
- L2 at a 15 µm view on S_f, using lattice Fourier-peak power with the stepping ladder of section 3.3.
- The pillar task appends its own stigmation and fine focus at S_f after TFM returns.

**TFM returns:** square geometry, sites, focus vertex, lattice basis (θ, k₁, k₂), a running period estimate, and the astigmatic split Δ.

### 2.2 Pixel counts

| View | hfw | mag | Pixel | Lattice period in px |
|---|---|---|---|---|
| Map | 1.27 mm | 100 | 2.48 µm native at 512 res | the whole field is ≈ 24 px |
| Approach / L1 | 120 µm | 1058 | 117 nm (1024 res) / 234 nm (512 native) | 3.9 / 2.0, so the lattice is unresolved and appears as a grey square |
| L2 focus frames | 15.0 µm | 8467 | 29.3 nm native (512x384) | ≈ 15.7 |
| Measurement frames | 15.0 µm | 8467 | 14.65 nm (1024x768) | ≈ 31.4 |

At the measurement view there are 32 periods across x and 24 along y: about 770 pillars per frame.

### 2.3 Steps

Write counts assume one multi-control `set` counts as one write. The lessons counted the beam settings as one extra write [P]. The worst case, one write per control, adds about 15 writes and still fits.

| # | Step | Settings | Writes | s |
|---|---|---|---|---|
| 0 | Normalise (TFM) | GET schema. Check `vacuum` and `beam`. Read `wd`, `wdMin`, `touchAlarm`, `frameTime`. One set: tilt 0, rot 0, srot 0, bsX/bsY 0, hv 1500, detector etd, res 512x384, dwell 6e-7, mag 100. Wait one frame, then read back tilt/rot/srot (G2) and `touchAlarm`. HTTP timeout 10 s; 3 retries on reads and idempotent sets; never on submit | 1-2 | 5 |
| 1 | Column align (TFM) | Playbook section 4. Gun: ≤ 2 rounds, parabola on log transmission. Aperture and stig centre: trilateration, one-frame wait before every panel read. Gate G1 | 18-24 | 25 |
| 2 | Brightness/contrast (TFM; the playbook is silent here) | Autos are locked. On a fresh frame's histogram, target 1st percentile ≥ 3 %, 99th ≤ 95 %, saturation < 0.5 %, spread (p99 − p1) ≥ 30 % of range. One proportional correction of brightness, then contrast. Response slope comes from the offline calibration [G] | 1-2 | 3 |
| 3 | Map (TFM) | 2 frames at mag 100, at stage (0, +0.3 mm) and (0, −0.3 mm) [G centres], joined in stage metres | 2 | 6 |
| 4 | Recognise (TFM) | Section 2.1 recogniser | 0 | 1 |
| 5 | Approach (TFM) | Stage to the square centre, mag 1058 (hfw 120 µm), res 512x384. Re-detect the square and centre it to ±2 µm | 2 | 5 |
| 6 | L1 coarse focus (TFM) | Row-split sharpness S on the square's vertical edges. 5 frames at focus = `wd` + {−300, −150, 0, +150, +300} µm [G centre]; if the peak is at an end, add 2 frames further out. Then 3 frames at vertex + {−50, 0, +50} µm at res 1024x768. Vertex from all readings [P]. If S significance < 4 everywhere, do not move focus; use the lens edge instead | 8-10 | 15 |
| 7 | Square geometry (TFM) | Re-detect the square in the focused 1024 frame: *c*, *s*, edge angle θ_sq. Compute sites. Gate G3a | 0 | 1 |
| 8 | Go to S_f (TFM) | Stage to S_f, mag 8467, res 512x384, dwell 6e-7. One brightness/contrast check | 1-2 | 3 |
| 9 | L2 lattice focus (TFM, section 3.3) | Find rung, then bracket ±12 / ±25 µm, fit on ≥ 3 readings. Nominal 7 frames, budget 7-9, worst 17 | 5-9 (worst 17) | 20 |
| 10 | Go to S_m | Stage to S_m, res 1024x768, dwell 1e-6 (frame ≈ 0.8 s). If \|θ mod 90°\| > 3°, include srot = −θ in the same set so one lattice axis lies on the fast scan | 1 | 3 |
| 11 | Measure | Wait frameTime + 0.05 s. Acquire frame A, then frame B (reads are free). Read `pixel`, `hfw`, `mag`, `tilt`, `srot`, `charging` after one frame. Compute and run the gates | 0 | 5 |
| 12 | Repair (only if a gate fails) | Section 5: S_m2 / S_m3, srot + 90°, stig probe | 0-8 | 0-25 |
| 13 | Submit | Orchestrator only | 1 | 1 |

### 2.4 Totals

| Case | Writes | Time |
|---|---|---|
| Nominal | ≈ 48 (range 42-57) | ≈ 95 s |
| Worst (L2 needs the full ±125 µm search, plus 2 repairs) | ≤ 80 | ≈ 150 s |
| Budget | 180 | 600 s |

- Nominal time: 5 + 25 + 3 + 6 + 1 + 5 + 15 + 1 + 3 + 20 + 3 + 5 + 1 = 93 s, plus compute and request jitter.
- 95 s is slightly over the Tier A target of 90 s. Most of the time is the align stage at its playbook target.
- Playbook deadlines apply: soft 150 s (stop repairs), hard 420 s, absolute 540 s.
- For comparison, the lessons' runs took 113-154 s, and 20 of their 37 frames went on the close-up focus [P]. Step 9 needs 7-9.

## 3. Measurement algorithm

### 3.0 Deviations from the playbook, and why

1. **L2 metric and ladder.** L2 uses the power of the lattice Fourier peaks with an outward stepping ladder. It does not use row-split S or the edge-blur parabola.
   - The lattice is a 2-D target, and S is blind to horizontal edges [P]. Peak power integrates about 770 pillars, so it ignores noise and horizontal streaks.
   - Under Gaussian blur, log(peak power) is quadratic in defocus [G, follows from the blur model], so a parabola is the right fit.
   - The lattice signal only exists within a narrow window. With blur ≈ 0.01 × defocus [G], the fundamental's modulation transfer is about 0.35 at 25 µm defocus, 0.07 at 40 µm and 0.015 at 50 µm. L1 can leave up to 110 µm [P].
   - So L2 first finds the window by stepping, then brackets the vertex. A fixed ±50 µm grid would usually give one usable reading.
   - The four direction pairs, (1,0), (0,1), (1,1) and (1,−1), give four directional sharpness values per frame for free. This replaces a separate astigmatism probe.
2. **No mandatory stigmation.** A symmetric blur, elliptical or not, changes peak amplitudes but not peak positions, so astigmatism matters only if it kills the signal (G5).
   - Skipping it saves 6-10 writes and 15-25 s, against a 1-2 % score cost. This follows the playbook's trade rule.
3. **2-D estimator instead of forcing orientation with srot.** The lattice basis comes from the 2-D spectrum. srot is used only when |θ| > 3°, folded into the step-10 write.
4. **Dwell 1e-6 instead of 1.5-3e-6.** This limits charging and burn. With about 770 pillars, period precision is not photon-limited (section 4).
5. **Manual brightness/contrast step.** The autos are locked, and switching to 1.5 kV ETD changes the signal level from the BSE start.
6. **Stricter precision gate: 0.2 % instead of tol/4.** The expected statistical error is about 0.02 %, so a value near tol/4 means something is broken.
7. **Sub-harmonic peaks fail identity; they never replace the basis** (section 3.2, step 6).

### 3.1 Pre-processing (each frame, float64, 768 × 1024)

1. Mask saturated pixels (≥ 99.5 % of full scale) and count them for G6.
2. Remove slow shading: subtract the image blurred with a Gaussian of σ = 64 px, then divide by the global standard deviation.
3. **Geometry correction.** If the `tilt` readout *t* ≠ 0, map pixel coordinates r → r′ = R(srot)·diag(1, 1/cos t)·R(−srot)·r. This inverts the measured view rule [P].
   - At srot = 0 it reduces to y′ = y / cos t.
   - At |t| ≤ 0.02 rad the effect is ≤ 0.02 %, but it is always applied.
4. Apply a 2-D Hann window.

### 3.2 Lattice basis (fundamental selection)

1. Take the 2-D FFT, zero-padded to 2048 × 2048, and compute the power spectrum.
2. Mask DC (|k| < 8 cycles per frame) and every frequency outside the plausibility band (periods 0.135-1.4 µm, converted to px with the readout `pixel`).
3. **Peak list.** Keep local maxima with SNR ≥ 6, where SNR = peak power / median power in a ±10 % |k| annulus with the peaks excluded.
4. **Basis rule.**
   - k₁ = the strongest peak among those within 3 % of the smallest-|k| peak.
   - k₂ = the strongest peak with |k₂|/|k₁| ∈ [0.99, 1.01] and ∠(k₁, k₂) = 90° ± 1.5°.
   - Because k₁ comes from the smallest-|k| peak family, this already applies the playbook's "longest period whose family is present".
5. **Diagonal check.** A peak at k₁ + k₂ must exist at |k| = √2·|k₁| ± 2 % and 45° ± 1.5° from k₁. If the shortest pair is at 60°, the field is not the square lattice: G3b fails.
6. **Sub-harmonic probe.** Evaluate SNR at k₁/2, k₂/2, (k₁ + k₂)/2 and (k₁ − k₂)/2 with a lower threshold.
   - Any probe with SNR ≥ 4 means **G3b fails**: the frame is not the simple uniform square lattice. Possible causes are a centred or superstructured pattern, the lens, a burn mark, or a periodic artefact.
   - **The basis is never replaced.**
   - Peaks at (k₁ ± k₂)/2 do not mean the period halves along k₁ and k₂. "Correcting" the basis would turn the answer into √2·*a* (+41 %) or 2*a* (+100 %).
   - In a pillar lattice the fundamental is normally the strongest component. A weak peak below the chosen basis is therefore more likely an artefact than a missed fundamental.
   - Section 5 (R2) handles the failure.
7. **Angle.** θ = atan2(k₁) mod 90°. The basis vector closest to image x is k_x (fast axis); the other is k_y.

### 3.3 L2 focus ladder (TFM, at S_f, 512x384 native, period ≈ 15.7 px)

**Per frame.**
- P_d = summed power in the 3 × 3 bins around each of the four direction pairs.
- The frame has signal if SNR(1,0) ≥ 6 and SNR(0,1) ≥ 6.
- Each frame also runs 3.2 and 3.4 (angle and running period).

**Rung a, find the window.**
1. Take a frame at f_L1, the L1 vertex. If it has signal, f₀ = f_L1.
2. Otherwise step outward in alternating directions: f_L1 + 25, −25, +50, −50, +75, −75, +100, −100, +125, −125 µm. Positive first is an arbitrary choice [G].
3. Stop at the first frame with signal; that focus is f₀.
4. The 25 µm step is below the expected half-window of about 35-45 µm [G], so the window cannot be stepped over. This covers the 110 µm L1 residual seen live [P].

**Rung b, bracket.**
1. Take frames at f₀ − 25, f₀ − 12, f₀ + 12 and f₀ + 25 µm. Skip any point within 5 µm of a frame already taken.
2. For each direction separately, fit a parabola to log P_d against focus. Use only frames with signal, and require ≥ 3 readings.
3. Frames without signal are excluded from the fit but bound where the vertex can be.
4. If a vertex falls outside the sampled range, or the curvature is not negative, add one frame 25 µm beyond the higher end. At most 2 extensions.

**Result.**
- Focus = mean of the four directional vertices f_x, f_y, f_d1, f_d2 (circle of least confusion).
- Record the astigmatic split Δ = max − min of the vertices. Log Δ > 30 µm [G threshold]; act on it only if G5 fails later.

**Frame counts.**

| Case | Frames |
|---|---|
| f_L1 already in the window | 1 + 4 = 5 |
| Typical (1-2 outward steps) | 6-7 |
| Typical with 1-2 extensions (budgeted) | 7-9 |
| Worst (full search plus extensions) | 11 + 4 + 2 = 17 |

**No signal anywhere within ±125 µm** (expected only off-lattice, or at bad contrast):
1. Redo the brightness/contrast check (1 write).
2. Take one frame at hfw 30 µm to confirm the lattice region is in view (1 write).
3. Set focus to f_L1 and proceed. G5 will then decide the ladder rung.

**Running period.** The running period estimate from these frames is ladder rung 3: about 0.1 % precise at 15.7 px per period, available about 65 s into the run.

### 3.4 Period estimate: two independent estimators per axis

**Estimator A: maximum-likelihood frequency.**
- F(k) = Σ_r w(r)·Ĩ(r)·exp(−2πi k·r′), evaluated directly on the windowed image.
- Starting from the FFT peak, maximise |F(k)|² over continuous 2-D k: 3 × 3 evaluations at 0.1-bin spacing, a quadratic surface fit, 2 iterations.
- a_A = 1/|k| in px.

**Estimator B: projection comb fit.**
1. Project every unmasked pixel onto u = r′·k̂, with bins of 0.25 px.
2. Smooth the profile with a Gaussian of σ = a/8.
3. Row centres are profile extrema; use the polarity with the larger mean extremum amplitude.
4. Refine each centre with a 3-point parabola.
5. Drop the first and last rows.
6. Least-squares fit u_n = u₀ + n·a_B. Take SE_B from the residuals.
7. Angle tolerance: smear over 1024 px must stay < a/10 ≈ 3 px, so δθ < 0.17°. Estimator A gives θ to about 0.02°.

**Uniformity tiles.**
- Run estimator A on 12 tiles (4 × 3 of 256 × 256 px, about 8 periods each).
- Per tile, record the period, the angle and P(1,0)/P(2,0).
- The (2,0) term depends on pillar diameter, so it flags varying pillars, as on the lens.

### 3.5 Convert and combine

1. Read `pixel` one frame after the last mag change. Cross-check it against `hfw`/1024 and 0.127/`mag`; log any mismatch above 0.1 %, and the readout wins.
2. For each frame (A, B) and each axis: a = a_A·pixel. a_B is kept for G8(i).
3. a_x = mean over frames A and B; a_y likewise.
4. **Answer.**
   - If |a_x − a_y|/a ≤ 0.5 % (tol/3), submit (a_x + a_y)/2.
   - Otherwise submit a_x, the fast axis with the least drift, and run R4 if time allows.
5. Check units: 1e-8 < value < 1e-3 m. Submit in metres, e.g. `4.597e-07`.

## 4. Error budget

| Source | Estimated size | Basis |
|---|---|---|
| Statistical, comb fit (32 rows, row-centre noise ≈ 0.3 px) | 0.3·√(12/(32³ − 32))/31.4 ≈ 0.02 % | computed |
| Estimator bias (Hann window + continuous ML peak) | ≤ 0.05 % | [F/G], checked offline on synthetic lattices |
| Pixel-scale calibration (readout vs world units) | ≤ 0.3 % | [G]. Fake within 0.03 % [F]; live values self-consistent across zooms [P]; stage-shift test (section 6) |
| Focus-dependent magnification | ≤ 0.1 % | [G]. Earlier lattice values agreed across focus settings [P] |
| Slow-axis drift / charging slide within a frame | ≤ 0.13 % on y (1 px / 768 rows); x ≈ 0 | G6 shift < 1 px; 1.5 kV flat [P] |
| Residual tilt ≤ 0.02 rad, after correction | ≤ 0.02 % | geometry |
| Angle / skew error ≤ 0.05° | ≈ 1e-6 | geometry |
| **RSS of continuous terms** | **≈ 0.35 %** | vs tol 1.5 %; tol/4 = 0.375 % |
| Tilt not zeroed (start 0.452 rad) | −10 % on y | gross: caught by G2 |
| Diagonal picked | −29 % | gross: 3.2 diagonal check, G3b |
| Harmonic picked | −50 % | gross: smallest-\|k\| basis, G9 |
| Sub-harmonic basis "correction" | +41 % / +100 % | removed by design: 3.2 step 6 fails G3b instead |
| Wrong field (lens, cross, edge of square) | unknown | gross: G3a, G3b tiles |
| Focus not reached (no signal) | none on the value if peaks remain; else a fallback rung | G5, 3.3 no-signal path |

The continuous budget is dominated by the unverified pixel scale. If q is linear in error [G], expected q ≈ 0.88-0.95. At about 95 s (decay 0.83) that gives roughly 730-790 points.

## 5. Submit gates and fallbacks

| Gate | Pass condition (this challenge) | On fail |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | second round; if the gun is < 50 % after 2 rounds, continue with dwell ×4 on focus frames |
| G2 geometry | readouts after one frame: \|tilt\| ≤ 0.02 rad; rot and srot within 0.02 rad of intended | re-set (1 write) and re-read; never measure the y axis with tilt uncorrected |
| G3a identity, 120 µm | TFM recogniser passes; beside a disc ≥ 250 µm; S_m frame ≥ 5 µm inside every edge | R1 |
| G3b identity, 15 µm | basis at 90° ± 1.5°; \|k₁\|/\|k₂\| = 1 ± 1 %; diagonal peak present; no sub-harmonic probe ≥ SNR 4; ≥ 11 of 12 tiles with period within 0.5 % of global, angle within 0.3°, and P(1,0)/P(2,0) within ×2 of the median | R2 |
| G4 sampling | period ≥ 20 px (expect 31); ≥ 15 periods per axis (expect 32 / 24) | period < 20 px: re-zoom to hfw = 30·a (1 write) |
| G5 sharpness | SNR of the (1,0) and (0,1) peaks ≥ 30 in the measurement frame | R3 |
| G6 stability | saturation < 1 %; `charging` off; mean brightness change A→B < 5 %; phase-correlation shift A→B < 1 px; a(A) vs a(B) within 0.2 % | dwell 6e-7, fresh S_m2 (1 write), repeat once |
| G7 precision | SE_B ≤ 0.2 % on the submitted axis | treat as G5 |
| G8 cross-check | (i) a_A vs a_B within 0.2 % per axis; (ii) a_x vs a_y within 0.5 % | (i) treat as G3b; (ii) R4 |
| G9 plausibility | 0.135-1.4 µm; outside 0.40-0.53 µm only flags | outside 0.135-1.4 µm: re-run 3.2; if still outside, keep the value |

**Repairs.** At most 2 repairs, and only while t < 150 s.

- **R1, no square at 120 µm.**
  1. Zoom out to 300 µm and re-recognise.
  2. Then try BSE (still 1.5 kV).
  3. Then go to the best-scoring square candidate and mark low confidence.
- **R2, G3b fails** (not uniform, wrong basis geometry, or sub-harmonic peaks).
  1. Move to S_m3 (1 write) and repeat step 11.
  2. If G3b passes there, use that site.
  3. If the second site fails the same way, verify the position with one frame at hfw 30 µm (1 write).
  4. If that confirms the square interior, submit the a_x from the basis k₁, k₂ as ladder rung 2 with low confidence. Never submit a replaced basis.
- **R3, weak peaks.**
  1. If Δ > 30 µm or one direction pair is weak, run a stig probe at S_f. Probe `stigX`, then `stigY`, at {−0.15, 0, +0.15} relative to the current value. Fit a parabola on log P for the weak direction and skip a knob with a flat response.
  2. Refocus with the rung-b bracket at ±12 µm (4-6 writes, about 15 s).
  3. If the peaks are still weak, measure at hfw 20 µm on a fresh site.
- **R4, x and y disagree.**
  1. On S_m2, set srot += 90° (1 write) and take 2 frames.
  2. If the two fast-axis values agree within 0.5 %, submit their mean.
  3. Otherwise submit the original a_x.

**Always submit.** Gates only choose the rung of this ladder:
1. Gated value from 3.5.
2. Ungated measurement-frame value (fast axis).
3. Running value from the L2 focus frames.
4. Sandbox prior 0.459 µm. This is about 2 % from both known seeds, so a near-certain miss: last resort only.

At the hard deadline of 420 s, submit the best available rung immediately.

## 6. Offline validation

**Synthetic, no instrument.**
- Disc lattices with periods 0.40-0.53 µm, rotated 0-45°, with each of:
  - Gaussian blur up to σ = a/2, and elliptical blur;
  - shot noise at dwell 6e-7;
  - slow-axis drift of 0-2 px;
  - a brightness ramp;
  - saturation patches.
- Adversarial cases:
  - weak fundamental with a strong 2nd harmonic;
  - diagonal-dominant spectra;
  - a centred-square pattern with weak (k₁ ± k₂)/2 peaks;
  - weak along-axis half-frequency peaks (a burn-mark stripe);
  - a half-lattice / half-chirped "lens" frame;
  - a cross in view;
  - a hexagonal lattice.
- **Pass:**
  - Period within 0.05 % in focus and within 0.1 % at σ = a/3.
  - Every diagonal case is corrected or rejected.
  - Every sub-harmonic case **fails G3b and leaves the basis unchanged**.
  - Every lens, cross and hex frame fails G3b.
  - The y-squash correction is exact to 0.01 % for t ≤ 0.6 rad.
- **Focus ladder on synthetic defocus stacks:**
  - L1 offsets 0-50 µm: converges within ±10 µm in ≤ 9 frames.
  - L1 offsets up to 125 µm: converges in ≤ 17 frames.

**Sandbox replay corpus.**
- Built from `apply_challenge_start(inst, "um-lens-period")` on dev seeds 1, 2, 3, 4, 6, 7, saving every frame and readout.
- Seeds 5 and 10 stay untouched until the final check.
- The same corpus also serves um-lens-pillar-diameter, because TFM is shared. One test file, `test_testfield.py`, covers recogniser, sites and ladder for both.

**Signal-window measurement** (sets the 25 µm step).
- At S_f on 3 seeds, after the sandbox autoFocus, take frames at defocus 0, ±10, ±20 … ±80 µm.
- Record SNR(1,0) and SNR(0,1) for each.
- **Pass:** SNR ≥ 6 holds over a half-window ≥ 30 µm. If not, reduce the step to 15 µm and re-budget frames.

**References.** None of these is ground truth.
1. **Autos-based value.** autoFocus and autoStig on a fresh site, then our estimator at hfw 15, 30 and 60 µm and at srot 0 / 90°.
2. **Stage-shift scale test.**
   - At hfw 15 µm, centre the lattice corner, which is non-periodic and so has no phase ambiguity.
   - Move the stage by 5.000 µm in x and in y, and measure the image shift by phase correlation.
   - pixel_stage = 5 µm / shift. It must agree with `pixel` within 0.2 %.
3. **Self-consistency.** The period at three mags and at focus offsets of ±20 µm agrees within 0.1 %.
4. **Lessons values.** Reproduce seed 2 (0.4491-0.4497 µm) and seed 4 (0.4684-0.4690 µm) within 0.2 % [P].

**Fault injection.**
- One dropped request: the retry must cost < 20 s.
- A stale first frame.
- Start tilt left at 0.452 rad: G2 must fire and the correction must be exact.
- L1 left 110 µm off: the rung-a search must recover.

**Go-live criterion.**
- 6 of 6 dev seeds within tol/4 (0.375 %) of the autos-based reference.
- All gates pass on all 6.
- Stage-shift test within 0.2 % on ≥ 3 seeds.
- t ≤ 120 s on ≥ 5 of 6, and writes ≤ 70 on all.
- Then one untouched run on holdout seeds 5 and 10 against the same criterion.
- Then team agreement, `--live --i-mean-it` and both prompts.
- There is no edge-convention alternative to pre-register for a second operator. A second run only follows an offline diagnosis of the first.

## 7. Open questions

Items 1-3 are decisions taken in response to the review. Items 4-14 are [G] until a sandbox experiment settles them.

1. **Cross-draft dependency.** TFM fixes these numbers:
   - recogniser: side 45-75 µm, fill ≥ 0.85, aspect 0.9-1.1;
   - sites: (±15, ±11) µm from the side-scaled formulas, replacing my earlier (±15, ±15), which had zero x margin at s = 45 µm;
   - ladder: L1 at 120 µm, then the L2 stepping ladder.

   The pillar strategy currently uses 50-70 µm and its own ladder, and must be edited to call TFM. Its own stigmation and fine focus come after TFM, at S_f.

2. **The pillar draft's 30 µm mid rung is not adopted in TFM.**
   - The lattice signal window is set by blur against period (0.46 µm), not by hfw, so a lattice rung at 30 µm has the same ±35-45 µm window as at 15 µm.
   - Low-pass filtering the square's envelope edge at 30 µm gives only about 9 % change in edge width per 30 µm of defocus, so it cannot bracket the vertex better.
   - The rung would cost a mag change and 3-4 frames to save at most 2-3 outward steps.
   - Revisit if the signal-window measurement (section 6) shows a half-window below 20 µm. In that case a coarse-feature rung becomes worthwhile.

3. **Sub-harmonic handling** follows the review: G3b fails and the basis is never replaced. Whether real artefacts, such as burn marks or scan interference, produce such peaks at 1.5 kV is unknown.

4. **Lattice orientation at rot = 0** and the sign convention of the srot fold-in in step 10.

5. **Pillar contrast at 1.5 kV ETD, dwell 1e-6, 15 µm view.** Is SNR(1,0) ≥ 30 reached? Langa's runs used 1.5 kV but did not record dwell. At 2.5 kV in an 8 µm view, pillars were "hard to see" [P].

6. **Burn at 1.5 kV.** Does it occur? Is a 15 µm separation from S_f enough, and is the 120 µm L1 dose harmless?

7. **Blur model and the L2 signal half-window** (assumed 35-45 µm). Whether `wd` is a good L1 centre rests on a single asic data point [P].

8. **Brightness/contrast response** after switching to ETD at 1.5 kV.

9. **Write accounting.** Is a multi-control `set` one write in the ledger?

10. **Scale against focus.** Does the true scale change with `focus`? Is `mag` quantised?

11. **Gun alignment.** Does the alignment done at 1.5 kV hold for the whole run? hv never changes afterwards, so this is low risk.

12. **Lens period.** Does the lens share the test lattice period? Even if it does, G3a/G3b are still required.

13. **Organiser truth.** Is it the nominal design period, in stage world units? The stage-shift test assumes so.

14. **Linearity of q.** This affects only the expected-score estimate (about 730-790 points at about 95 s).
