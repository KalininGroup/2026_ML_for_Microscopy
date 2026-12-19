# um-pic-grating-pitch: centre-to-centre period of adjacent grating-coupler teeth, in metres (±1 %)

Evidence tags follow the playbook:
- **[P]** measured live in the previous sandbox logs.
- **[F]** seen only on the fake instrument.
- **[G]** a guess, to be checked offline before the scored run.

**Shared with um-pic-grating-duty.** This challenge and um-pic-grating-duty run the same code path, with identical parameters in `config.py`. Only the last formula differs: duty additionally divides a tooth width, taken from the same edges on the same frames, by this pitch. The shared parts are:

| Shared function | Defined in |
|---|---|
| `locate.recognise.grating` (wedge recogniser) | §2 step 5 |
| `measure.grating.select_sites` (focus site and measurement site) | §3 step 0 |
| `align.focus.ladder` (L1 → L2a 40 µm mid rung → L2b, per-harmonic fit) | §2 steps 7, 10, 11 and §3 step 0 |
| `measure.rowalign.band_phase` (per-band phase de-skew and curvature) | §3 step 4 |
| `measure.periodic.harmonic_select` (anti-harmonic rule and fold test) | §3 step 3 |
| `measure.periodic.comb_fit`, `fourier_fit` (P1 and P2) | §3 steps 6-7 |

A change to any of these needs the offline tests of both challenges (§6).

## 1. What is measured

**Measurand.** The centre-to-centre distance between adjacent raised (unetched) teeth of the photonic grating coupler. It is measured perpendicular to the teeth and reported in metres.

- For a uniform grating this is the spatial period of the tooth pattern.
- The period does not depend on which edge or rim position is used, provided one convention is applied to every tooth. **No edge convention is needed.**
- Every possible error is therefore one of three things: scale, geometry, or choosing the wrong harmonic.
- The tooth-centre spacing (E_rise + E_fall)/2, the rising-edge spacing and the falling-edge spacing must all agree. This is cross-check G8b.
- If the teeth are arcs (a focusing coupler), the pitch is the radial spacing. It is measured where the teeth are perpendicular to x (§3 step 4).

**Expected range.**
- Seed 2 gave 0.8693 µm and seed 4 gave 1.0279 µm [P]. Both are self-consistent across zooms and agree with autos-based repeats to 0.01-0.14 %. There is no independent truth.
- Both values are repeat units, chosen by the "longest spacing whose overtone family is visible" rule [P].
- Working prior: 0.8-1.1 µm [G, two seeds].
- Plausibility window: 0.26-3.1 µm (0.3-3× the sandbox range, playbook G9).
- p/3 on seed 2 (0.29 µm) lies inside that window. **G9 cannot catch the third-harmonic trap.** §3 step 3 must.

**Tolerance in metres.**
- 1 % is 8.7-10.3 nm (seeds 2 and 4), or 8-11 nm over the prior range.
- At the 14.65 nm measurement pixel this is 0.6-0.7 px per period, or about 9-10 px summed over the ~15 periods in view.
- Design target: total error ≤ 0.25 % (≈ 2.5 nm).

**Interpretation guesses [G].**
- The grating is uniform. Chirp or apodisation is detected in §3 step 9.
- The organisers' truth is the design pitch in world (stage) metres.

## 2. Instrument plan

**Run-wide settings.**

- **hv 1.5 kV with the ETD**, set in Stage 0 and never changed.
  - 1.5 kV is the only setting where grating brightness stayed flat over 8 frames (32 → 32 %). 2.5 kV drifted 42 → 55 %, and the start settings saturated the view fully [P].
  - The previous pitch results were measured at 1.5 kV [P].
  - An hv change shifts photonic images by 1.2-3 µm [P] and would force a re-centre and refocus.
  - 2.5 kV ETD was sharp with no charging at a 20 µm view [P]. It is used only as the G6 fallback.
- **Geometry.** Tilt 0, rot 0, bsX = bsY = 0 for the whole run.
  - srot is set per step (table below). The teeth are vertical in every frame where the period is measured.
- **Stage moves** are computed from frames taken at srot 0, in stage coordinates. They are therefore valid whatever srot is set in the same write.
- **Safety.** `wd` is never touched. `touchAlarm` is read after every stage or tilt change.
- **Requests.**
  - HTTP timeout about 10 s [G].
  - Retry reads and idempotent sets up to 3 times, including read timeouts.
  - Never auto-retry `submit`. On a timeout, read the run status first.

**Pixel sizes** (pixel = hfw/1024; the readout `pixel` wins, see §3 step 8):

| hfw | mag | pixel (1024 res) | period in px (0.87-1.03 µm) | periods across the frame |
|---|---|---|---|---|
| 1.27 mm | 100 | 1.24 µm | <1 | — |
| 120 µm | 1058 | 117 nm (234 nm native at 512x384) | 7.4-8.8 (3.7-4.4 native) | 115-140 if the grating is that long |
| **15 µm** | **8467** | **14.65 nm** (29.3 nm native at 512x384) | **59-70** (30-35 native) | **14.6-17.3** |
| 8 µm (tie-break only) | 15875 | 7.8 nm | 111-132 | 7-8 |

**Step table.** About 1 s per write-plus-frame cycle is assumed [G]. In the lessons, align plus locate took 47-98 s including server stalls [P].

| # | Step | hfw / mag | res, dwell | srot | Writes | s | cum s |
|---|---|---|---|---|---|---|---|
| 0 | Read the schema (control names, enums, mag limits). Read `vacuum`, `beam`, `wd`, `wdMin`, `frameTime`, `touchAlarm`. Pump or switch the beam on if needed. | — | — | — | 0 | 2 | 2 |
| 1 | Normalise in one set: tilt 0, rot 0, srot 0, bs 0, hv 1500, etd, res 512x384, dwell 1.5e-6, mag 100. Wait one frame, then read the geometry readouts (G2) and `touchAlarm`. | 1.27 mm | 512x384, 1.5e-6 | 0 | 1-2 | 4 | 6 |
| 2 | Gun (gtX, gtY, gsX, gsY): probe ±δ, fit a parabola to log(`gunTransmission`), jump to the vertex. Two rounds, because the start is 4 %. | 100 | same | 0 | ≤ 10 | 8 | 14 |
| 3 | Aperture (apX, apY), then stigmator centre (scX, scY): 3 probes plus the start reading, trilaterate, set, verify. Wait one frame before every panel read (frozen meter [P]). | 100 | same | 0 | ≤ 12 | 12 | 26 |
| 4 | Histogram brightness/contrast (the autos are locked). Targets: median 30-55 %, 99.9th percentile ≤ 92 %, 1st percentile ≥ 3 % [G gains]. | 100 | same | 0 | ≤ 2 | 2 | 28 |
| 5 | **Map**: 2 frames at stage **(0, −0.3 mm) and (0, +0.3 mm)** (the shared positions), joined into a stage map in metres. Recogniser `grating` (details below). | 100 | same | 0 | 2 | 3 | 31 |
| 6 | Move to the wide end of the wedge, zoom to 120 µm, set srot_L1 = θ_w + π/2 so the wedge axis is vertical and its long taper edges are vertical, which the sharpness score S can see [P: S needs vertical edges]. All in one set. | 120 µm / 1058 | 512x384, 6e-7 | θ_w+π/2 | 1 | 2 | 33 |
| 7 | **L1 coarse focus**: 5 frames at wd + {−300, −150, 0, +150, +300} µm, then 3 + 3 frames around the vertex. The vertex is fitted from all readings, because charge drift pulled a last-round-only fit 465 µm off [P]. If the peak sits at the end of the range: 2 more frames at ±450 µm. If S significance < 4 everywhere, keep the start focus (rule from [P]). | 120 µm | 512x384, 6e-7 | θ_w+π/2 | 11-13 | 13 | 46 |
| 8 | One set: srot 0, res 1024x768, dwell 1.5e-6. Then 1 detection frame. It gives the wedge outline and axis θ_w (refined), the toothed mask (band energy at 7-9 px), the tooth orientation θ_t, and the coarse period p_120 from a 2-D FFT plus the anti-harmonic rule. p_120 is ladder rung 5. | 120 µm | 1024x768, 1.5e-6 | 0 | 1 | 3 | 49 |
| 9 | One set: stage to the **focus site** (§3 step 0), srot = θ_t (period along +x), mag 8467, res 512x384, dwell 6e-7. | 15 µm / 8467 | 512x384, 6e-7 | θ_t | 1-2 | 2 | 51 |
| 10 | **L2a, the 40 µm mid rung.** Frames at z1, z1 − 40 and z1 + 40 µm, where z1 is the L1 vertex. Walk 40 µm toward rising ln P1 until the best frame has both neighbours measured (at most 3 extra frames, so ±160 µm is covered). If no frame shows P1 at SNR ≥ 3, add ±80 and ±120 µm. Gives z_a. | 15 µm | same | θ_t | 3-7 | 4-8 | 57 |
| 11 | **L2b fine**: frames at z_a + {−20, −10, +10, +20} µm. Joint per-harmonic fit (§3 step 0) gives z0. Set focus z0. One brightness touch-up if ≥ 1 % of pixels saturate. | 15 µm | same | θ_t | 5 | 6 | 63 |
| 12 | Residual orientation from the last L2b frame (per-band phase, §3 step 4). If it exceeds 1°, re-set srot. | 15 µm | — | θ_t | 0-1 | 1 | 64 |
| 13 | One set: stage to the **measurement site**, res 1024x768, dwell 1.5e-6 (frame about 1.2 s). | 15 µm | 1024x768, 1.5e-6 | θ_t | 1 | 3 | 67 |
| 14 | Frame A, then frame B. Each is read after `frameTime + 0.05`, with no write in between. | 15 µm | same | θ_t | 0 | 3 | 70 |
| 15 | Gates, harmonic doubt check, fallback ladder, unit assertion, `submit(value=p)`. | — | — | — | 1 | 2 | 72 |
| (T) | Conditional **8 µm tie-break** (§5): 1 set, 1 frame, then return to step 15. | 8 µm / 15875 | 1024x768, 1.5e-6 | θ_t | 1 | 4 | +4 |

**Grating recogniser** (step 5):
- Looks for the wide end of a long wedge.
- Brightness cutoffs 35, 25, then 15 %, because pads outshine the grating [P].
- Thin outlines are removed first; enough smoothing that noise does not merge into objects.
- An empty map returns nothing.

**Totals.**
- About 55 writes typical and 63 at most (plan ≤ 90). Optional repair stops at 130 writes; never more than 175 before submit.
- About 72 s ideal and about 90 s with latency. At 90 s the time factor is exp(−0.18) = 0.84.
- The previous runs took 123-130 s [P].
- Tier A deadlines: target ≤ 90 s, soft 150 s (stop refining), hard 420 s (submit best estimate), absolute 540 s.

**Deviations from the playbook, and why.**
1. **No stigmation by default.**
   - At best focus, astigmatism blurs the image but does not change its scale, so it cannot bias a period [G, standard optics; checked by T6].
   - It was a large share of the old 20-frame refocus [P].
   - It runs only when G5 fails: 4 probes plus 2 focus frames.
2. **L2 metric is per-harmonic log power, not edge σ².**
   - With a Gaussian MTF, ln P_n = c0_n − 4π²n²f1²k²(z − z0)²/... is exactly quadratic in defocus for every harmonic n.
   - The sum of harmonics is not quadratic, so each harmonic is fitted separately with a shared z0.
3. **The dose rule is conditional.**
   - Pitch needs no edge convention, and 1.5 kV showed no brightness drift [P].
   - If no fresh toothed site exists, the focus site is used for measuring, as the previous runs did [P].
4. **No frame at a second magnification.**
   - It cannot catch the main scale risk, which is focus- or WD-dependent scale.
   - It is re-enabled through a config flag only if T2 shows a magnification-dependent scale error that cannot be calibrated out (§6 T2).
5. **Map dwell 1.5e-6 instead of 6e-7**, because the 1.5 kV signal is weaker. Costs about 0.2 s per frame [G].

## 3. Measurement algorithm

All steps are numpy and take under 300 ms per frame.

- **Focus frames** (512x384) are decimated 2× in both axes before any metric, because the 768x1024 image is upsampled [G].
- **Measurement frames** are native 1024x768. Their rows are independent, which the noise estimates below rely on.

**0. Site selection and focus ladder** (shared: `select_sites`, `focus.ladder`).

*Measurement site*
- The centroid of the toothed mask at the wide end, chosen so that ≥ 80 % of the 15 µm field width is toothed.

*Focus site*
- Offset 12 µm along the tooth direction if the toothed region is ≥ 24 µm tall in that direction (two non-overlapping 11.25 µm-tall fields).
- Otherwise, offset 15 µm along x toward the narrow end, if that position is still toothed.
- Otherwise, the measurement site itself (accepted at 1.5 kV).

*Harmonic powers in L2 frames*
- f1 = 1/p_120, in cycles per native px at 15 µm.
- P_n is the Hann-windowed 2-D power summed over the annulus |f| ∈ [0.92, 1.08]·n·f1, minus the mean power of the two adjacent annuli of the same width.
- SNR_n = P_n / (background power in the annulus).

*Why 40 µm and 10-20 µm steps* [G, from blur ≈ 0.01 × defocus, σ_blur ≈ 0.01·Δz/2.355]:
- ln(P1 attenuation) ≈ −7.9e-4·Δz² for p ≈ 0.95 µm. Relative to focus that is −1.3 at 40 µm, −2.8 at 60 µm and −5.1 at 80 µm.
- So the fundamental stays measurable over about ±65 µm. 40 µm steps put 3-4 frames inside that window wherever z0 lies.
- The third harmonic falls 9× faster, with a window of about ±22 µm. 10 µm steps put 4-5 frames inside it.
- A 60 µm grid with ±120 µm would usually leave only 1-2 frames with signal. That is why it was replaced.

*L2a fit*
- Use frames with SNR_1 ≥ 3.
- With ≥ 3 such frames: fit ln P1 = c0 − c2(z − z_a)² by weighted least squares, weights w = min(SNR_1, 30).
- With fewer, take the best frame as z_a.

*L2b joint fit*
- For each n ∈ {1, 2, 3}, use every L2a and L2b frame with SNR_n ≥ 3.
- Fit ln P_n = c0_n − c2_n(z − z0)², with its own c0_n and c2_n and a shared z0. This is weighted nonlinear least squares on z0, linear inside.
- A harmonic with fewer than 3 usable frames is dropped. Duty 0.5 removes P2, and this is fine.
- **Accept** if c2_n > 0 for every used n and z0 lies inside the sampled span.
- **Otherwise** use the vertex of S (row-split horizontal derivative; the teeth are vertical [P]). If S also fails, use the frame with the largest P_1 + P_3·(c2_1/c2_3).

**1. Background.**
- Before step 3: subtract a 2-D Gaussian blur with σ = 200 px.
- After step 3: subtract a running mean along x with window p_c. An exact-period box filter keeps the slow background and removes the periodic content.

**2. Toothed mask.**
- Split the frame into 16 row bands of 48 rows.
- In each band, take the short-time Fourier magnitude along x (window 256, hop 32) for periods 15-200 px.
- Keep columns with ≥ 30 % of the band's maximum energy. Keep the largest contiguous run common to ≥ 12 bands.

**3. Period and the anti-harmonic rule** (shared: `harmonic_select`).

*Spectrum (diagnostic only; it no longer decides)*
- Per band: average the masked rows, apply a Hann window, zero-pad to 16384, take |FFT|². Sum the 16 bands incoherently.
- Floor = running median over ±5 % of frequency. f_s = the strongest peak with period 0.26-3.1 µm.
- The spectral opinion p_spec is the largest f ∈ {f_s/m} that is present with SNR ≥ 4 and of which every peak with SNR ≥ 8 is a multiple (±1 %).
- If the fundamental is weak, p_spec falls back to 1/f_s. **p_spec is used only to raise doubt (D1 below), never to choose the period.**

*Candidates*
- L_m = m/f_s for m = 1…6, each refined to the local maximum of R within ±5 %.
- R(L) is the normalised autocorrelation of the de-skewed profile (step 5) over the toothed span.
- This covers a true period whose strongest component is any harmonic up to the 6th.

*Noise*
- Build 4 interleaved sub-profiles from rows mod 4 (the odd/even row split, generalised so the standard error comes from 4 samples instead of 2).
- For any statistic X, σ_X = std(X_1..X_4)/2, floored at 0.003 [G floor] for R-based statistics.

*Gain test (decides the period)*
- G(L_m, L_d) = R(L_m) − R(L_d).
- A candidate L_m is **supported** if G(L_m, L_d) > 3σ_G for every proper divisor d of m.
- m = 1 is always supported.
- **p_c = the longest supported candidate.**

*Why "every proper divisor"*
- A true period p also repeats at 2p. Without the divisor condition, "longest" would return 2p.
- With it, 2p is rejected because R(2p) − R(p) ≈ 0.

*Worked example: 3rd harmonic strongest, f_s = 3/p, fundamental below SNR 4*

| Candidate | Comparison | Result |
|---|---|---|
| L_3 = p | R(p) ≈ 1 vs R(p/3) = (P3 + P6 − ½ΣP_others)/ΣP ≈ 0.955 at 97 % third-harmonic power | gain ≈ 0.045 ≫ 3σ_G (expected σ_G ≈ 0.001-0.003 with 768 averaged rows [G]); supported |
| L_2 = 2p/3 | R(2p/3) = R(p/3) | not supported |
| L_4 = 4p/3 | R(4p/3) = R(p/3) | not supported |
| L_5 = 5p/3 | R(5p/3) = R(p/3) | not supported |
| L_6 = 2p | R(2p) − R(p) ≈ 0 | not supported |

Result: p_c = p.

*Fold test, always run*
- Fold the profile at q = 2·p_c and at q = 3·p_c (1 px phase bins). Split each folded cell into its k sub-cells of length p_c.
- D_k = RMS over phase of (sub-cell − mean of sub-cells), normalised by the profile RMS.
- Noise twin: compute the same D on the signal-free difference profile (g_odd − g_even)/2, giving D_k⁰.
- **Flag** if D_k > 3·D_k⁰ + 0.01 [G floor]. This means p_c is shorter than the true repeat.

*Plateau check, always run*
- Smooth the folded p_c cell with σ = p_c/16.
- Plateaux are intervals of ≥ p_c/8 where |slope| < 10 % of the maximum slope. Split them into two levels by k-means (k = 2).
- Count the high plateaux per cell.

*Doubt triggers.* Any one of these sends the run to the 8 µm tie-break (§5), when time allows:
- D1: p_spec ≠ p_c (beyond 2 %).
- D2: any gain in the support decision lies between 2σ_G and 4σ_G (marginal).
- D3: a fold-test flag at 2p_c or 3p_c.
- D4: the plateau check does not give exactly one high plateau per cell, **including two similar plateaux per cell**. This is only flagged, never halved automatically.
- D5: p_c outside 0.6-1.5 µm.
- D6: frames A and B choose different m.

**4. Orientation, skew and curvature** (shared: `rowalign.band_phase`).
- In each of the 16 bands, demodulate the background-removed row average at 1/p_c: φ_b = arg Σ_x g(x)·e^{−2πix/p_c} over the toothed span.
- Unwrap across bands. Tooth shift per band is ≤ 48·tan 3° = 2.5 px, far below p/2 ≈ 30 px, so unwrapping is safe.
- Δx_b = φ_b·p_c/2π. Fit Δx(y) = a + b·y + c·y².
- **Straight teeth:** sagitta |c|·384² < 0.5 px. Skew α = atan b.
- **Arcs:** sagitta ≥ 0.5 px. Local angle ψ(y) = atan(b + 2cy). For R = 50 µm the sagitta is about 22 px, so this is unambiguous.
- c must agree between frames A and B within 10 %, otherwise it is drift (G6).

**5. Profile.**
- Shift each row by −Δx(y) with cubic sub-pixel interpolation. Average the masked rows into a 1024-sample profile g(x).
- For arcs, also keep the 16 band profiles.
- Never threshold. Otsu-type edges gave width +10-15 % [F].

**6. Estimator P1: comb fit on edges (primary).**
- Derivative-of-Gaussian with σ_d = max(1.5 px, p_px/40). Keep extrema with |d| ≥ 0.4·max|d|. Refine each by a 3-point parabola, giving the steepest-slope position. Classify each as rising or falling.
- Major edges: the outer flank pair per tooth, identified on the folded p_c cell.
- Per edge type: k_i = round((x_i − x0)/p_c). Least squares x_i = x0 + k_i·p. Reject |residual| > 0.1·p and refit twice. This gives p_R and p_F with their standard errors.
- P1_px = inverse-variance mean of p_R and p_F. The tooth-centre comb must agree.
- **Straight teeth:** P1 is taken on the sheared average and corrected once, p ← p·cos α.
- **Arcs:** fit per band, then p_b ← p_b·cos ψ_b (the horizontal spacing of concentric arcs at angle ψ is p/cos ψ). Take the median over bands.
- Logged per edge for um-pic-grating-duty: E_out, E_pk, E_in and the blur σ.

**7. Estimator P2: Fourier-series least squares (cross-check).**
- Model: g(x) = B0 + B1·x + B2·x² + Σ_{n=1}^{6} [a_n cos(2πnx/p) + b_n sin(2πnx/p)].
- Linear least squares inside. Golden-section search on p over [0.97, 1.03]·p_c, to 1e-6 relative.
- Arcs: fit per band, apply the same cos ψ_b correction, take the median.
- P2 uses every pixel and no edge detection.

**8. Scale and geometry.**
- pixel_x = the readout `pixel`, read one frame after the last mag change.
- Cross-check against hfw/1024 and 0.127/mag. A mismatch above 0.1 % is logged; the readout wins.
- If T2 produced a per-magnification correction factor, it is applied here from `config.py`.
- Only the x scale is used. The period lies along the fast scan axis (1.5 ms per line), so drift cannot stretch a period. It only shears rows, which step 4 removes.
- p [m] = P1_px · pixel_x, with the cos α or cos ψ_b correction already applied.
- Tilt: |τ| ≤ 0.02 rad by G2, so the squash is ≤ 0.02 % and is bounded, not corrected. Above 0.02 rad, re-set tilt to 0. At the start tilt of 0.443 rad the squash would be 9.6 %.

**9. Chirp check.**
- Fit P2 on the left and right halves of the toothed span, and add a quadratic term to the comb: x_k = x0 + kp + qk².
- **Uniform:** the halves agree within 0.3 % and q is not significant at 3σ.
- **Otherwise:** shift the stage 5 µm along x and refit.
  - A pattern that moves with the specimen is chirp. Report the local period at the site centre and flag it [G interpretation].
  - A pattern fixed to the frame is scan nonlinearity (see T2).

**10. Aggregate.**
- Submitted value = mean of P1 over frames A and B, with the harmonic m chosen jointly.
- Unit assertion: 1e-8 < p < 1e-3 m.

## 4. Error budget

Tolerance is 1 %. Design target is ≤ 0.25 %. Values are 1σ unless marked.

| Source | Size | Basis | Control |
|---|---|---|---|
| Statistical edge noise (15 periods × 2 edge types, 768 rows) | ≤ 0.03 % | σ_p ≈ σ_e·√12/N^1.5 with σ_e ≤ 0.3 px, N ≈ 15 | G7 |
| Sub-pixel refinement bias (tooth phase varies relative to the pixel grid) | ≤ 0.02 % | averages over about 15 phases [G] | G8a |
| Readout pixel vs world scale | ≤ 0.1 % if T2 passes [G] | geometry defined by hfw = 0.127/mag (docs) | T2 |
| **Scale tied to focus or WD that the readout ignores** | **up to 4-5 %** (start focus 0.49 mm from wd) | [G] real-SEM behaviour | **T2 at three focus values; no live frame catches this** |
| Magnification-dependent scale | 0 if T2 passes | [G] | T2; frame C only if needed |
| Scan nonlinearity across the frame | ≤ 0.1 % [G] | unknown in the simulator | T2 at 3 frame positions; chirp check |
| Residual stage tilt ≤ 0.02 rad | ≤ 0.02 % worst case | cos 0.02 | G2 |
| Residual skew after de-skew | < 0.001 % | — | step 4 |
| Arc cos ψ_b correction | ≤ 0.02 % [G] | c fitted over 16 bands | arcs only |
| Drift within a line or between rows | ≤ 0.05 % | 1.5 ms per line; nonlinear drift shows as a change in c or in shift between A and B | G6 |
| Charging distortion | ~0 | flat at 1.5 kV over 8 frames [P] | G6 |
| Chirp or apodisation ambiguity | 0 if uniform [G] | — | step 9 |
| **Harmonic misidentification** | **−67 %, −50 % or +100 % (catastrophic)** | 3rd harmonic strongest [P] | divisor gain test + fold test + plateau check + 8 µm tie-break; P(miss) < 0.5 % [G, measured in T1 including the weak-fundamental case] |

**Root-sum-square** of the non-catastrophic terms ≈ 0.16 % (0.16 of the tolerance).
- If q is linear [G], q ≈ 0.92, and the expected score at 90 s is about 770.
- Two risks can breach the tolerance: the harmonic choice and focus-dependent scale. Both are settled offline, not by live averaging.

## 5. Submit gates and fallbacks

**Policy.**
- All gates pass → submit.
- A gate fails, t < 150 s and fewer than 2 retries → repair that gate only, then re-measure.
- Otherwise → submit by the ladder. The agent always submits.

| Gate | Pass condition | On failure (if time allows) |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | One more round. If transmission stays < 50 %: 4× dwell |
| G2 geometry | tilt and rot ≤ 0.02 rad; srot within ±0.02 rad of the intended value; bs = 0 (read one frame after setting) | Re-set (1 write) and re-read |
| G3 identity | Toothed region at the wedge's wide end; teeth within 10° of perpendicular to the wedge axis; **no doubt trigger D1-D6** | 8 µm tie-break. If the region is not the grating: next recogniser candidate (next brightness cutoff), then the other detector |
| G4 sampling | period ≥ 20 px (expected 59-70); ≥ 8 periods in the span (expected 14-17); span ≥ 60 % of the frame width | Re-centre on the toothed centroid (1 write). If the grating is shorter than 15 µm: hfw = 1.2 × grating length, keeping ≥ 20 px per period |
| G5 sharpness | SNR_1 ≥ 20 and SNR_2 or SNR_3 ≥ 5 in frame A; edge blur σ ≤ p/10 (about 6 px) | Extend L2a by 2 frames at the next 40 µm steps, then redo L2b. Then the stig probe (4 frames + 2 focus frames). Then measure at hfw 40 µm (about 23 px per period, about 40 periods) |
| G6 stability | saturation < 1 %; `charging` readout off; A→B brightness change < 5 %; A→B shift < 1 px (fundamental phase Δφ < 0.1 rad, toothed-span ends exclude a whole-period jump); c agrees within 10 %; \|p_A − p_B\|/p ≤ 0.25 % | Fresh toothed site, dwell 6e-7 with 2 frames averaged. If charging persists: 2.5 kV ETD [P], then re-centre and refocus, because the image moves [P] |
| G7 precision | standard error of P1 ≤ 0.25 % (expected about 0.03 %) | Frame D at the same site; median of three |
| G8 cross-check | (a) \|P1 − P2\| ≤ 0.33 %; (b) \|p_R − p_F\| ≤ 0.2 % [G] | (a) If the edges are sparse or noisy, use P2. (b) Re-inspect the edge grouping on the fold |
| G9 plausibility | 0.26-3.1 µm (hard). Outside 0.6-1.5 µm raises D5 and forces the tie-break | Tie-break |

**8 µm tie-break** (doubt triggers D1-D6), 1 write plus 1 frame, about 4 s:
- Settings: mag 15875, pixel 7.8 nm, period 110-132 px. A focus error of ±15 µm gives about 0.15 µm of blur, which still resolves the tooth motif [G].
- For each candidate period in {p_c/3, p_c/2, p_c, 2p_c, 3p_c} that lies within 0.26-3.1 µm, fold the de-skewed profile and run the plateau check (§3 step 3).
- **The winner is the candidate with exactly one high plateau per cell and a fold test at 2× and 3× that is not significant.**
- If no candidate or more than one qualifies:
  - keep p_c from the gain test;
  - if that does not resolve it, take the candidate closest in log to the prior 0.95 µm [G];
  - log `harmonic_doubt`.
- Never halve or triple the value without this frame.

**Fallback ladder.** Each rung logs which gates failed; the harmonic rule applies at every rung.
1. Gated P1, mean of frames A and B.
2. P1 with G3 and G4 passing but G5-G8 failing.
3. P2 from frame A or B.
4. P1 or P2 from the best L2b frame (15 µm at 512x384, 30-35 native px per period). This needs no extra write.
5. P2 from the step-8 frame at 120 µm (7-9 px per period, more than 100 periods if the teeth modulate). Precision about 0.3 % [G].
6. Prior median 0.95 µm [G, two seeds]. Almost certainly a miss, but strictly better than not answering.

**Time and write triggers.**
- t > 150 s: no new repairs, except a pending tie-break if t < 200 s. A harmonic error is total, so 4 s is always worth spending.
- t ≥ 420 s: submit the current rung.
- Writes ≥ 130: no optional repair.

**Team hedge.**
- There is no edge convention to switch here.
- A second operator runs this challenge only after the failure cause (scale or harmonic) has been reproduced and fixed offline.
- Never use values or coordinates from a scored run.

## 6. Offline validation

Dev seeds 1-4, 6, 7 plus synthetic renders. Holdout seeds 5 and 10 are used once, at the end. "Reference" means the stage-referenced pitch from T2.

**T1. Estimator truth on synthetic gratings** (exact truth; it replaces the fake scenes [F]).
- Render 2000 frames covering:
  - p 0.7-1.3 µm, at pixels of 14.65, 23.4 and 7.8 nm;
  - duty 0.3-0.7, including 0.5 and 1/3;
  - SE rims; blur σ 0-0.15p; Poisson noise at the photon level measured on sandbox 1.5 kV frames;
  - skew ±3°; arcs with R 20-200 µm; grating ends inside the frame;
  - brightness gradients; row jitter ±0.5 px; 2 % chirp in 10 % of cases.
- Named regression cases, each required to pass in 100 % of its 50 renders:
  - **R1:** third harmonic at 97 % of power, fundamental SNR 1-4. Must return p, not p/3.
  - **R2:** rims that make two similar bright lines per period. Must raise D4 and resolve in the tie-break; never halve.
  - **R3:** 6th harmonic strongest. Must return p.
  - **R4:** pure sinusoid. Must not return 2p.
  - **R5:** duty 0.5 with P2 absent.
- Overall pass criteria:
  - correct harmonic in 100 % of cases (with the tie-break simulated at 7.8 nm);
  - |error| < 0.05 % in 99 % of non-chirped cases;
  - chirp detected in ≥ 95 % of chirped cases;
  - arcs classified correctly in 100 % of cases;
  - the doubt trigger fires in ≤ 10 % of clean cases (its time cost).

**T2. Stage-referenced scale and pitch** (the stand-in for ground truth at 1 %; it also decides frame C).
- *Stage accuracy.*
  - Pads and wedge corners, moves of 20, 50 and 200 µm in ±x and ±y.
  - Image shift measured by cross-correlation at hfw 120, 40, 24, 15 and 8 µm; at the left, centre and right of the frame; at focus z0 and z0 ± 300 µm.
  - Pass: stage, readout `pixel` and image agree within 0.1 % everywhere.
  - If scale depends on magnification but is stable across seeds and sessions: store per-mag factors in `config.py` (§3 step 8).
  - If it is unstable: enable the frame-C flag (hfw 24 µm, 1 write, 3 s, cross-check within 0.33 %).
  - If scale depends on focus: the strategy must be revised before going live.
- *Grating.*
  - At hfw 15 µm, step the stage 5 µm along the period over the toothed span L (≥ 20 µm).
  - Unwrap the fundamental phase at a fixed image location. The image pitch is used only to fix the integer tooth count per step (10 % accuracy suffices).
  - p_stage = L/(N + Δφ/2π).
  - Pass: |p_image − p_stage| ≤ 0.3 % on all 6 dev seeds.

**T3. Invariance at one site.**
- Conditions: hfw 8, 15, 24, 40 µm; srot θ_t and θ_t + 90°; 1.5 and 2.5 kV; focus z0 ± 30 µm; 6 consecutive frames.
- Pass: all within 0.2 % of their mean, with no monotone trend.

**T4. Full replay runs** from `apply_challenge_start(inst, "um-pic-grating-pitch")` on 6 dev seeds, every frame and readout saved.
- Go-live on 6 of 6 seeds:
  - within 0.5 % of T2 (target 0.25 %);
  - all gates pass;
  - median ≤ 90 s and maximum ≤ 150 s;
  - writes ≤ 75;
  - no touch alarms.
- Then one untouched run each on seeds 5 and 10.
- The same corpus must also pass the um-pic-grating-duty tests, because the code is shared.

**T5. Focus ladder.**
- Starting from L1 residuals of 0, 60, 120 and 160 µm, L2a must bracket the peak and L2b must land within 10 µm of a dense sweep (25 frames over ±150 µm) and within 20 µm of `autoFocus`.
- Check that each ln P_n is quadratic: residuals ≤ 0.3 in ln over the window used [G].

**T6. Astigmatism does not bias pitch.**
- Stig offsets of ±0.3 on each axis against the autos.
- Pass: |Δp| ≤ 0.05 %. Otherwise stigmation becomes mandatory (+8 s).

**T7. Robustness.**
- Every 7th call fails or times out: the run completes, never double-submits, and stays under 150 s.
- A noise-only map returns "not found" and the fallback path runs.

**T8. Arc and uniformity survey.** Curvature c and local period at the narrow end, middle and wide end of each dev coupler.

## 7. Open questions

**Review points.** All six review points are adopted. Three implementation choices need to be stated so they are not mistaken for disagreements:

- **Anti-harmonic rule.** It uses the reviewer's "longest lag whose gain exceeds 3× noise", with one added condition: the gain must hold against **every proper divisor**. Without it, "longest" picks 2p or 3p, because a true period also repeats at its multiples (regression case R4).
- **Noise estimate.** It uses rows mod 4 rather than only odd/even. This is the same split, with 4 samples instead of 2, so one lucky near-zero difference cannot shrink σ. The 0.003 floor [G] guards the same failure.
- **"40 µm mid rung".** Here it means 40 µm focus steps at the 15 µm view, between L1's 150 µm steps and L2b's 10 µm steps. The blur tolerance depends on the period, not on hfw, and the fundamental is resolved at 15 µm.
  - If the duty draft defines the rung as a 40 µm field of view instead, the shared `focus.ladder` must be reconciled before coding.
  - Keep whichever passes T5 with fewer frames.

**Sandbox experiments still needed.**
1. **Does image scale follow focus or `wd`, and does `pixel` track it?** This is the largest unbounded risk (4-5 %). T2 at three focus values.
2. **Is scale magnification-dependent?** T2. This decides whether the frame-C flag is ever enabled.
3. **Straight teeth or arcs, and is the pitch uniform?** T8.
4. **Stage accuracy for 5-200 µm moves**, which T2 depends on.
5. **Is a multi-control `set` one write?** Steps 1, 6, 8, 9 and 13 assume yes [G].
6. **srot sign convention, and does rotation keep the field centre fixed?** This matters for step 6 (srot_L1 = θ_w + π/2) and step 9.
7. **Gun and column behaviour at 1.5 kV**, and the minimum hv the schema allows.
8. **Charging over the about 10 L2 frames at a 15 µm view at 1.5 kV** (tested only over 8 frames [P]).
9. **Toothed extent per seed.** Does a separate focus site exist, and does 15 µm hold ≥ 8 periods?
10. **Brightness and contrast gains at 1.5 kV ETD.**
11. **Live write-plus-frame cycle time**, to re-cost the 90 s plan.
12. **Is the blur model (0.01 × defocus) right?** It sets the 40 µm and 10 µm step sizes; measured in T5.
13. **Is q linear in relative error?** This affects only the value of small improvements.
