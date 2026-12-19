# um-pic-grating-duty: duty cycle of the grating coupler, raised (unetched) tooth width divided by tooth pitch (dimensionless)

## 1. What is measured

**Definition.**
- d = w / p, a dimensionless ratio.
  - w is the width of one raised, unetched tooth, measured perpendicular to the teeth.
  - p is the centre-to-centre pitch of adjacent teeth, taken from the same teeth in the same frame, as the measure-fix note asks.
- **Which edges.**
  - The two wall positions that bound the raised interval.
  - A wall position is the location of the height step in the top-down projection. It comes from the shared blur-explicit edge fit (section 3, component C), not from a threshold.
  - For vertical walls this is both the top width and the base width.
  - For sloped walls we report the projected step position, close to mid-height [G]. Whether the walls slope is settled offline (section 7).
- **Why the definition must be strict.**
  - A shift of δ per edge changes d by 2δ/p in absolute terms.
  - On MEMS, line centre versus outer side moved the width by about 6 %, about 90 nm per edge [P].
  - On this grating (p ≈ 0.93 µm) that shift would move d by about 0.19 absolute, which is **about 39 % relative at d = 0.5**.
- **Polarity.**
  - Swapping tooth and groove reports 1 − d, with relative error |1 − 2d|/d. That error is 50 % at d = 0.4 and 22 % at d = 0.45.
  - A swap stays within 3 % only for 0.493 < d < 0.508.
  - Polarity must be proven within the run (section 3, step 6), not assumed from brightness: MEMS fingers were sometimes darker than gaps [P].
- **Uniformity.**
  - The brief speaks of "the" duty cycle, so we assume a uniform, non-apodized grating [G].
  - Uniformity is tested in every run (gate G3b).
- **Expected range.**
  - Pitch 0.87-1.03 µm on sandbox seeds 2 and 4 [P].
  - No duty was ever measured. The fake errors (+31 / −44 / −33 %) contain no truth [F].
  - Prior 0.35-0.65 [G], from typical grating-coupler designs.
  - Plausibility window 0.2-0.8 until the dev seeds give a measured range.
- **Tolerance.**
  - ±3 % relative, i.e. ±0.015 absolute at d = 0.5.
  - In metres almost all of it falls on w: ±0.03·w, i.e. ±9 to ±20 nm for w = 0.30-0.67 µm. At w = 0.45 µm that is about ±13 nm on the width, about ±7 nm per edge.
  - At our measurement pixel of about 10 nm, the whole tolerance is about 1.3 px on the width.
  - The pitch contributes almost nothing: it was self-consistent to 0.01-0.14 % on this grating [P].

## 2. Instrument plan

**Tier B:** target submit ≤ 120 s, soft deadline 200 s, hard deadline 420 s.
- Planned writes about 66 (up to 76 with stigmation and brightness/contrast corrections), against the playbook's planning figure of 90.
- Optional refinement stops at 130 writes. Never pass 175 writes before submit.

**Shared with um-pic-grating-pitch.** Steps 2-8 are one shared routine, `grating_approach(inst, hfw_m)` (section 3, component A). It uses the per-harmonic blur metric (component B).
- Both challenges run identical code. Only `hfw_m` differs: 11·p₀ here, the pitch challenge's own choice there.
- The pitch challenge stops after its measurement frames and skips steps 11-12.

**Deviations from the playbook, with reasons.**
- **hfw_m ≈ 11·p (9.6-11.3 µm) instead of the 15 µm proved for the pitch.**
  - At 15 µm a 0.45 µm tooth is 31 px, below the 40 px minimum.
  - At 11·p the period is about 93 px, a d = 0.5 tooth is about 46 px, and about 11 periods are in view.
- **A mandatory 40 µm middle rung.**
  - L1 left up to 110 µm of defocus at close-up, and the grating was invisible at that defocus [P].
  - The blur parabola at about 10 µm cannot start straight from L1.
  - The playbook allows this rung only as an extra. Here it is always run, and it is now the shared version.
- **Focus site offset ≥ 1.1 × field height**, so the measurement frame receives no focus dose (rule in step 7).
- **A third frame at srot + π.** It cancels scan-direction (fast-scan lag) bias on the edge positions [G].
- **A polarity frame P** at measurement magnification on the taper-side end of the grating, taken last. The interval continuous with the unetched taper is the raised one, read in the same frame and contrast.

**Fixed settings for the whole run.**
- hv 1.5 kV, ETD detector. This was the only setting with flat brightness over 8 frames on the grating, and locate found the grating at 1.5 kV [P].
- tilt 0, rot 0.
- Beam shift 0. The start shift is about 12 µm per axis.

| # | Step | View (hfw / mag / pixel) | res, dwell | srot | Writes | s |
|---|---|---|---|---|---|---|
| 0 | Read the schema; read vacuum, beam, wd, wdMin, frameTime. One set: tilt 0, rot 0, srot 0, bsX = bsY = 0, hv 1500, ETD, res 512x384, dwell 6e-7, mag 100. | 1.27 mm / 100 / 1.24 µm | 512x384, 0.6 µs | 0 | 2 | 5 |
| 1 | Column: gun (parabola on log transmission, up to 2 rounds; the start is 4 %), then aperture and stig-centre trilateration. Wait one frame before every panel read [P]. Gate G1. | – | – | 0 | ≤ 25 | 20 |
| 2 | **A**: map from 2 frames at mag 100; grating recogniser = wide end of a long wedge, cutoffs 35 / 25 / 15 % [P]. | 1.27 mm | 512x384 | 0 | 2 | 6 |
| 3 | **A**: move to the wide end; mag 1058; set srot = s₁ so the wedge axis is horizontal and the teeth are vertical (visible to S). Histogram check; one brightness/contrast correction if needed. | 120 µm / 1058 / 117 nm | 512x384, 0.6 µs | s₁ | 2 (+1) | 3 |
| 4 | **A**: L1 focus. S sweep of 5 frames over ±300 µm about `wd` (or start focus ±600 µm), then 3 + 3; vertex from all readings [P]. | 120 µm | 512x384, 0.6 µs | s₁ | 11 | 12 |
| 5 | **A, 40 µm rung**: re-detect and centre the grating; mag 3175. Read: coarse pitch p₀ (row FFT, anti-harmonic rule); teeth angle to 0.1°; tooth length L_t; grating length along its axis L_a; direction of the taper; slab-to-first-groove boundary x_b (largest plateau-to-grating transition on the taper side). Set srot = s₂ so the teeth are exactly vertical. | 40 µm / 3175 / 39 nm | 512x384, 0.6 µs | s₂ | 3 (+1) | 3 |
| 6 | **A**: intermediate focus. S sweep ±150 µm (5 + 3 frames) on teeth and outline; metric B (K ≤ 5) logged as a tie-break. | 40 µm | 512x384, 0.6 µs | s₂ | 8 | 9 |
| 7 | **A, site selection** (rule below). Measurement site S_m = grating centre, or the axis-offset site. Move to the focus site S_f; set mag = 0.127 / hfw_m with hfw_m = 11·p₀ (mag ≈ 11 200-13 200). | 9.6-11.3 µm / about 9.4-11 nm | 512x384, 0.6 µs | s₂ | 1-2 | 2 |
| 8 | **A + B**: L2 blur parabola. 4 frames at focus offsets −16, −5, +5, +16 µm; metric M; set the vertex; 1 verification frame. Add one frame at ±30 µm if the vertex falls outside the range. | hfw_m | 512x384, 0.6 µs | s₂ | 5 | 6 |
| 9 | Only if the fitted σ > 0.05·p after step 8: stigX and stigY at ±0.15 each, a parabola on M per knob (skip a flat knob), then 2 refocus frames. | hfw_m | 512x384, 0.6 µs | s₂ | 0 or 7 | 0 or 8 |
| 10 | Move to S_m; one set: res 1024x768, dwell 2e-6 (frame about 1.6 s). Wait frameTime + 0.05 and discard the first partial frame [P]. Acquire M1, M2. Histogram check. | hfw_m | 1024x768, 2 µs | s₂ | 1-2 | 6 |
| 11 | srot = s₂ + π; acquire M3. | hfw_m | 1024x768, 2 µs | s₂ + π | 1 | 3 |
| 12 | Polarity frame P. Move along the grating axis so the slab boundary x_b sits 30 % of the frame width from the taper-side frame edge, at the S_m position along the teeth. Acquire P (same res, dwell, srot as M3). Taken last, so its dose cannot affect M1-M3. | hfw_m | 1024x768, 2 µs | s₂ + π | 1 | 3 |
| 13 | Compute, run the gates, submit. | – | – | – | 1 | 2 |

**Site rule for step 7** (FH = field height = 0.75·hfw_m = 7.2-8.5 µm). Try the options in order:
1. **Along the teeth.**
   - Condition: L_t ≥ 2.2·FH, i.e. the measurement frame, a 1.1·FH offset and the focus frame all fit, with 5 % margins.
   - S_m sits on the axis centreline. S_f = S_m + 1.1·FH along the teeth, towards the longer side.
2. **Along the grating axis.**
   - Condition: L_a ≥ 2.2·hfw_m.
   - S_f = S_m + 1.1·hfw_m towards the outer end, away from the taper, so neither S_f nor S_m overlaps P.
   - S_m is shifted back towards the taper so both frames lie on teeth with a 5 % margin.
3. **Smaller measurement field.** hfw_m = 9·p₀ (period 114 px, 9 periods, still ≥ 8), then re-check options 1 and 2.
4. **Last resort: focus in place.**
   - The focus frames are 512x384 at 0.6 µs, so each delivers about 0.075 of a measurement frame's dose per area (pixel count × dwell) [G for the simulator]. Steps 8-9 together give about 0.4-0.9 frame-equivalents.
   - Flag `predosed`. G6 then requires M1 ≈ M2, and M1 is used if they differ.

Overlap between the frames is checked in stage coordinates. The site geometry is logged.

**Totals.**

| Case | Writes | Nominal time |
|---|---|---|
| Without stig and without brightness/contrast corrections | 66 | about 80 s |
| With stig | 73 | about 88 s |
| With up to 3 brightness/contrast corrections | up to 76 | – |

- With network overhead the expected time is 100-125 s, a decay factor of about 0.79.
- The worst live run of the nearest relative, grating pitch, took 154 s [P].
- That leaves at least 75 s for one gate repair before the soft deadline.

**Stage moves at srot ≠ 0** [G, sign to verify offline]:
- ΔStage = −pixel·R(−srot)·(u − 512, v − 384), valid at tilt 0 and rot 0, using the current srot (including s₂ + π).
- S_m, S_f and P are computed once, in stage coordinates, from the step 5 frame. Every later move is a pure stage move.

**Safety and freshness.**
- Never change wd. Read `touchAlarm` after every stage move.
- HTTP timeout about 10 s [G]. Retry reads and idempotent sets 3 times, including read timeouts [P].
- Never auto-retry submit.

## 3. Measurement algorithm

**The OPM specialisation.**
- Orientation: teeth vertical, so the profile runs along x, the fast scan axis.
- Profile: row-aligned mean, folded into one unit cell.
- Period: comb fit.
- Edges: the shared blur-explicit fit.
- Formula: d = (e₂ − e₁)/p.

Pixel scale, skew, local tooth tilt and any residual uniform squash multiply w and p equally and cancel. Only the edge positions and the polarity matter.

### Shared components (used by both grating challenges; component C by all width challenges)

**A. `grating_approach(inst, hfw_m)`.** Plan steps 2-8 exactly as tabled, including the 40 µm rung and the site rule.
- Returns: S_m, the focus state, p₀, s₂, x_b, L_t, L_a, and the taper direction.

**B. `harmonic_blur_metric(frame, p)`.** The focus metric for L2 and gate G5.
1. Row-align the frame (step 3 below, simplified to a linear shift).
2. Take the FFT amplitudes A_k of the mean profile at k·f₀.
3. Compute M = Σ_{k=2..K} w_k·ln(A_k/A₁)/(k² − 1).
   - K is the highest harmonic above 3× the noise floor and below 0.8 of Nyquist.
   - w_k is proportional to the amplitude SNR.
4. Under Gaussian blur, M = const − 2π²σ²/p², and σ² is quadratic in defocus. Fit M(f) = a − b(f − f₀)² and take f₀.

- It needs no threshold and uses the strong third harmonic [P].
- Expected sensitivity [G]: a 16 µm defocus gives a blur FWHM of about 0.16 µm, i.e. σ ≈ 0.07 µm. That attenuates A₃ to about 0.35 of its in-focus value, which is easily measured.
- The fitted σ is also returned for gate G5.

**C. `blur_explicit_edge_fit(F, interval, rim_family)`.** Fits a periodic folded profile F(u):

F(u) = B + G_σ ⊛ [ D·T_[e₁,e₂](u) + A₁·r(u − e₁) + A₂·r(e₂ − u) ]

- T is the top-hat over the hypothesised raised interval.
- σ is a free parameter, so the fitted wall positions do not move with blur by construction.
- Rim families:
  - `none`: a pure step, BSE-like.
  - `gauss`: a symmetric Gaussian rim of width λ centred on the wall.
  - `exp`: r(t) = exp(−t/λ) for t ≥ 0, decaying into the raised side. This was the draft's model; it is now one option inside the shared fit.
- Free parameters: B, D, A₁, A₂, λ, σ, e₁, e₂. Separate A₁ and A₂ absorb detector-side asymmetry.
- Solver: `scipy.optimize.least_squares`, initialised from the derivative-of-Gaussian extrema.
- Outputs:
  - e₁, e₂, σ and the reduced χ².
  - The playbook's E_out / E_pk / E_in, derived from the fitted model for reporting and for operator 2.
- The rim family (and, if needed, E_out / E_pk / E_in instead of the model walls) is frozen per specimen and kV by the convention battery (section 6) before going live.

### Pipeline on M1, M2, M3 (each 1024x768) and P

**Step 1: Preprocess.**
- Convert to float and count saturated pixels.
- Remove the slow background:
  - Median-filter with a window of 1.2·p along x, which erases the grating.
  - Fit a 2nd-order 2-D polynomial to the result and divide by it, so charging gradients do not bias plateau levels.
- For P, mask the slab region (columns on the taper side of x_b − 1 px) before filtering, then process the slab separately.

**Step 2: Coarse period.**
- Mean over all rows, then autocorrelation and FFT.
- Anti-harmonic rule [P: the third harmonic dominates]: choose the smallest fundamental f₀ such that the 3 strongest peaks all lie at k·f₀ (k ≤ 6) within 1 bin.
- The period must lie in 0.5-1.5 µm and within 5 % of p₀.

**Step 3: Row alignment** (handles skew and curved focusing-grating teeth).
- Split the rows into 24 bands of 32 rows and average each band to b_k(x).
- Phase of the fundamental: φ_k = arg Σₓ b_k(x)·e^(−2πix/p). Shift s_k = −φ_k·p/2π, unwrapped across bands.
- Fit s(y) = a + b·y + c·y², weighted by the fundamental amplitude.
  - The c term absorbs arc-shaped teeth. At R = 30 µm the sagitta over a 7.5 µm frame height is 0.23 µm, a quarter period [G that the teeth are arcs].
  - The residual RMS must be ≤ 0.15 px (gate G4).
- Shift each row by −s(y) with Fourier sub-pixel shifting.

**Step 4: Pitch and fold.**
- On the aligned mean profile, find edge candidates as derivative-of-Gaussian extrema (σ_d = 1 px).
- Least-squares comb fit x_n = x₀ + n·p separately for the two edge families; p is the mean of the two.
- Cross-check against the FFT peak refined by a parabola, within 0.3 % (gate G8).
- Fold every aligned pixel: u = ((x − x₀) mod p)/p.
  - 400 bins (about 0.23 px per bin), median per bin, giving F(u) and its per-bin standard error.
  - About 11 periods × 768 rows, i.e. about 8 400 samples per period.
- Keep one profile per period for the per-tooth statistics.

**Step 5: Edge fit under both polarity hypotheses.**
- Run component C on F with T on interval A (H_A) and on interval B (H_B).
- d_model = e₂ − e₁ for each hypothesis; note that d_B ≈ 1 − d_A.
- Δχ² = χ²(H_B) − χ²(H_A) feeds cue C2. It is informative only if the frozen rim family is asymmetric (`exp`).

**Step 6: Polarity.** Decide which interval is raised. The primary cues come from frame P, then the result is transferred to M.
- **P1, plateau continuity (same frame, same contrast).**
  - In P, take the median normalised level L_slab of the slab region, excluding 3σ next to x_b.
  - Fold P's teeth region (columns beyond x_b + 1 period) into F_P and take the two interval plateau levels L_A^P and L_B^P (central 40-60 % of each interval, away from the rims).
  - Raised = the interval nearer L_slab.
  - Conclusive if |L_A^P − L_B^P| ≥ 5 SE and the nearer gap is less than half the farther gap.
- **P2, boundary edge template.**
  - The slab-to-first-groove edge at x_b is a known down-step, with the raised side towards the taper.
  - Fit component C (half-period window around x_b, averaged along y) and extract its rim signature.
  - Correlate that signature with the two edge families in F_P, in the same orientation and mirrored.
  - The family matching the template in the same orientation consists of down-steps with the raised side on the taper side. That fixes which interval is raised.
  - Conclusive if the correlation difference exceeds 3 SE (bootstrap over row bands).
- **C2, rim asymmetry in M.** Δχ² from step 5 (or the antisymmetric skew of the two rims of one interval). Conclusive if it exceeds 3 SE. Secondary only.
- **R, offline rule.** The polarity relation at 1.5 kV ETD (signs of P1, P2 and C2), calibrated against tilt parallax on 6 dev seeds. Used only if it held 6/6.
- **Transfer P → M3** (same srot, res, dwell, mag).
  - Compare F_M3 with F_P under the two mappings (P's raised interval → A or → B), each aligned on edge positions.
  - Choose the higher correlation. Conclusive if the Fisher-z difference exceeds 3 SE.
  - Only near d ≈ 0.5 with equal plateau levels can this be ambiguous, and there a swap costs at most |1 − 2d|/d.
  - M1 and M2 (srot s₂) take their polarity from the mirrored F_M3 (u → −u) by the same correlation. All three must agree (G8).
- **Decision.**
  - P1 and P2 conclusive and agreeing, and the transfer conclusive → accept.
  - Exactly one of P1 / P2 conclusive and agreeing with C2 or R → accept.
  - Otherwise G3c fails: repair (section 5), then decide by R, else C2, else P1, else the brighter plateau. Confidence low.
- **Bonus cross-check.** d_P from the teeth of P, using component C with the same polarity, enters G8 only if G3b shows uniformity. Teeth next to the taper may differ.

**Step 7: Per-tooth statistics and uniformity.**
- Fit each per-period profile with σ, λ and the A₁/A₂ ratio fixed from the folded fit, giving d_n.
- Median, and SE = 1.4826·MAD/√N with N ≥ 8.
- Regress d_n on n. If |slope|·N > 0.015·d the grating is non-uniform:
  - flag it;
  - report the median of the teeth nearest the middle of the grating length, which is known from step 5 [G].

**Step 8: Combine.**
- d_0 = mean(d_model(M1), d_model(M2)); d_π = d_model(M3); d = (d_0 + d_π)/2.
- If G8 fails, use the median of the three. If `predosed`, use M1 and M3 only.
- Pitch in metres = p_px·pixel, with pixel read one frame after the last mag change and cross-checked against hfw/1024. The pitch is logged and plausibility-gated only.
- Submit `value = d`, a bare float, after asserting 0.05 < d < 0.95.

## 4. Error budget

Relative error in d, for d = 0.5, p = 0.93 µm, pixel 10 nm, w = 465 nm.

| Source | Estimated size | Basis | Against 3 % |
|---|---|---|---|
| Pixel scale, mag, uniform squash, local tilt | 0 (cancels) | ratio from one profile | – |
| Pitch (comb fit) | ≤ 0.05 % | 0.01-0.14 % self-consistency [P] | negligible |
| Noise on folded edges | about 0.05 px per edge → 0.15 % | 8 400 samples per period [G] | small |
| Row-alignment residual (≤ 0.15 px RMS) | ≤ 0.1 % | symmetric broadening, absorbed in σ | small |
| Blur bias, shared fit with the right rim family | ≤ 1 nm per edge → 0.4 % | σ explicit [G] | small |
| Blur bias if plain E_out were used | about 0.3σ ≈ 10 nm per edge → about 4 % | [G] | **fails**; why the shared fit is primary |
| Rim family / convention, after battery selection | ±3 nm per edge → 1.3 % | target of the section 6 battery | main residual |
| Convention, unvalidated | up to 90 nm per edge → 0.19 absolute, about 39 % | MEMS 6 % width shift [P] | catastrophic |
| Scan-direction lag, after srot 0 / π averaging | ≤ 0.3 % | [G] | small |
| Detector-side shading asymmetry | ≤ 0.3 % | separate A₁ / A₂ [G] | small |
| Dose or charging growth between frames | ≤ 0.5 % (gated) | 1.5 kV brightness flat [P]; focus site off the frame; width growth at 1.5 kV untested | gated by G6 |
| Sidewall slope (top versus projected step) | 0 for vertical walls; about 7 % for 85° walls, 200 nm deep | [G] | definition risk, section 7 |
| Polarity swap (P cues fail or transfer fails) | 0, or \|1 − 2d\|/d (50 % at d = 0.4) | – | catastrophic; sections 3.6 and 5 |
| Apodization / non-uniform duty | unknown | [G] | flagged by G3b |

- **RSS of the non-catastrophic terms:** √(0.15² + 0.1² + 0.4² + 1.3² + 0.3² + 0.3² + 0.5²) ≈ 1.5 %, giving q ≈ 0.75 if q is linear in error [G].
- **Success hinges on three items: polarity, rim family/convention, and wall definition.** All three are validated offline. Polarity is also decided in-run by the same-frame taper cue.

## 5. Submit gates and fallbacks

The agent always submits. Gates only decide whether to spend time repairing (only while t < 200 s, at most 2 repairs).

| Gate | Pass condition | Repair if it fails |
|---|---|---|
| G1 beam | transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px | second align round; if the gun stays below 50 %, continue at dwell 4 µs |
| G2 geometry | tilt and rot read 0 ± 0.02 rad; srot equals the intended value ± 0.02 rad (read after one frame) | re-set (1 write) |
| G3a identity | periodic, f₀ period 0.5-1.5 µm and within 5 % of p₀; located at the wedge wide end | back to 40 µm and re-detect (3 writes, 6 s) |
| G3b uniformity | \|slope\|·N ≤ 0.015·d | no repair; use the central teeth; confidence lowered; d_P excluded from G8 |
| G3c polarity | per the step 6 decision: P1 + P2 conclusive and agreeing, transfer conclusive | (1) boundary missing or off-centre in P: re-locate x_b in P, re-centre and retake P (1 write, 3 s). (2) Still inconclusive: decide by R, then C2, then P1. Confidence lowered. |
| G4 sampling | period ≥ 80 px; min(w, p − w) ≥ 40 px (≥ 30 px accepted with a flag); ≥ 8 periods; row-fit residual ≤ 0.15 px; P contains ≥ 20 % slab and ≥ 5 periods | if min(w, p − w) < 40 px and periods > 10: zoom to hfw = 25·min(w, p − w), keeping ≥ 8 periods (1 write + 2 frames, 5 s) |
| G5 sharpness | σ_fit ≤ 0.1·min(w, p − w) (about 4 px); S significance ≥ 10; reduced χ² ≤ 3 | another metric-B parabola round at ±8 µm on S_f, plus stig if not yet done (5-12 writes, 6-14 s); re-measure on a fresh site at ≥ 1.1 FH from every dosed frame |
| G6 stability | saturation < 1 %; `charging` readout off; mean change M1 → M2 < 5 %; x₀ shift M1 → M2 < 1 px; d(M1) and d(M2) within 0.75 % (tol/4) | fresh site ≥ 1.1 FH away, dwell 1 µs, 3 frames (3 writes, 8 s); if the drift is monotonic, use the earliest frame |
| G7 precision | SE of d_n ≤ 0.75 % of d | 2 extra frames at s₂ (0-1 writes, 4 s) |
| G8 cross-check | d_0 and d_π within 1 % (tol/3); comb pitch vs FFT within 0.3 %; same polarity on M1-M3; d_P within 1.5 % when uniform | another s₂ / s₂ + π pair on a fresh site (3 writes, 8 s); if it fails again, use the median of all frames |
| G9 plausibility | 0.2 ≤ d ≤ 0.8 (narrow to the dev range ± 0.1); pitch 0.6-1.4 µm | if the pitch fails: redo step 2 with the next harmonic family. If d fails and 1 − d is in range: re-check polarity; flip only if P1 or P2 supports the flip |

**Fallback ladder**, in order:
1. The gated value.
2. The ungated fine value: median of M1-M3, with the best-supported polarity.
3. The dev-seed duty value, only if the dev seeds show the duty constant across seeds within 1 % (fairness [G], section 7).
4. The coarse value from the 40 µm frame: a fold over about 40 periods at 39 nm pixels, with the polarity from the slab in the same frame. Expected error 3-8 % [G].
5. 0.5. This is a prior, not a measurement. It is correct only if the true duty lies in 0.485 < d < 0.515. It is used only when no measured value of any kind exists. Its one merit is that it does not depend on polarity.

**Deadlines and confidence.**
- At the hard deadline of 420 s, submit the best rung reached.
- The write counter never passes 175 before submit.
- Confidence = weighted fraction of gates passed, with G3c and G5 weighted most. It is logged for calibration and never blocks a submit.

## 6. Offline validation

**Synthetic unit tests** (our own generator; the fake grating model is unverified [F]).

The generator covers:
- d ∈ [0.3, 0.7] and p ∈ [0.8, 1.1] µm;
- all three rim families, λ 0-80 nm, A₁ ≠ A₂;
- σ 0-0.1·p and Poisson noise at 1.5 kV-like SNR;
- skew ±3° and curvature R ≥ 20 µm;
- background gradients;
- a slab plus boundary region for P frames.

Pass criteria:
- Component C recovers d within 0.2 % across the grid when fitted with the generating family.
- The anti-harmonic rule never picks p/3.
- On synthetic P frames, P1, P2 and the transfer give the right polarity at ≥ 99 % for |1 − 2d| > 0.015.
- In a simulated focus sweep, the metric-B vertex lies within 2 µm of the true focus.

**Shared-component tests.**
- `grating_approach` and `harmonic_blur_metric` are one test suite, run for both grating challenges at their own hfw_m.
- Any change must pass both challenges' replay criteria.

**Sandbox replay corpus, dev seeds 1, 2, 3, 4, 6, 7** (never seeds divisible by 5).
- Run `apply_challenge_start`, then the full pipeline, saving every frame and readout.
- Log the site geometry: L_t and L_a against 2.2·FH and 2.2·hfw_m, and which site option was used.
- At the measurement site, after the sandbox autoFocus and autoStig, run a battery of about 10 min per seed:
  1. **kV and detector:** 1.5 and 2.5 kV ETD, and 5 kV BSE (no charging at a 20 µm view [P]). Re-centre after every hv change, since the image shifts by up to 3 µm [P].
  2. **Defocus:** focus offsets 0, ±5, ±10 µm.
  3. **Magnification:** hfw 8, 10, 15 µm.
  4. **Scan direction:** srot s and s + π.
  5. **Tilt-parallax polarity truth.**
     - Set rot so the teeth are horizontal at srot 0, then tilt to 0.3 rad (below the start tilt).
     - Re-find the grating: the view slides by about 84.5 µm·sin(tilt) [P].
     - On the taper (known raised), note on which side its wall band appears.
     - Teeth whose wall bands sit on the same side are raised.
     - This is the truth for P1, P2, C2, the P → M transfer and rule R.
  6. **Uniformity:** per-tooth d along the whole grating at a 15 µm view.
- **Rim family and convention selection.**
  - For each candidate (component C with `none`, `gauss`, `exp`; and E_out, E_pk, E_in), compute the pooled spread of d over batteries 1-4.
  - Choose the smallest spread. It must be ≤ 1 % (tol/3) and agree with the 5 kV BSE `none`-family value within 1.5 %.
  - The runner-up becomes operator 2's pre-registered alternative. If polarity proved the weaker link, operator 2's alternative is instead the polarity from R.
- **Reference per seed:** the median of the selected convention over the battery. This is autos-based, not ground truth.
- **Go-live criterion:**
  - 6/6 dev seeds: full-pipeline d within 1.5 % (tol/2) of the reference;
  - the in-run polarity decision (P1 + P2 + transfer) correct 6/6 against tilt parallax, with P1 and P2 each conclusive on at least 5/6;
  - all gates pass on at least 5/6 seeds;
  - median time ≤ 120 s, maximum ≤ 200 s;
  - then one untouched check on holdout seeds 5 and 10 with the same criterion, and no tuning afterwards.
- **Drop M3** if |d_0 − d_π| < 0.2 % on 6/6 seeds. P is then taken at s₂, which saves 1 write and about 3 s.
- **Also record:**
  - whether d is identical across seeds (G9 and fallback rung 3);
  - the ledger count of a multi-control set;
  - srot + π centring behaviour;
  - whether stigmation changes σ by more than 10 %.

## 7. Open questions

1. **Taper versus tooth level.** Is the unetched taper/slab at the same height and with the same rendered contrast as the raised teeth in the simulator? Is the first transition always slab → groove? P1 and P2 rest on this; battery 5 settles it.
2. **Polarity rendering.** How are raised and etched intervals rendered at 1.5 kV ETD (plateaus, rim asymmetry, shadow dips), and is this consistent across seeds? This decides whether C2 and R are usable at all.
3. **Wall definition.** Are the walls vertical? If they slope, does the organisers' duty use the top width? Test with tilt wall bands and by comparing BSE with ETD.
4. **Rim family and convention.** Which one is invariant to kV, blur and magnification on this grating? The MEMS result (E_out matching the autos) does not transfer, because it shares the same bias.
5. **Grating geometry.** Is the grating apodized? Are the teeth arcs? Are L_t and L_a large enough on dev seeds for site options 1 or 2, or does the run often fall to option 3 or 4?
6. **Dose at the measurement view.** Width or contrast growth at a 10 µm view, 1.5 kV and 2 µs dwell. The previous brightness test did not state its field of view [P].
7. **Resolution at 1.5 kV.** Is the in-focus σ ≤ 0.1 × the tooth width (about 45 nm)? Or is 2.5 kV ETD, sharp at a 20 µm view [P], the better trade? A change would apply to the shared approach and must also pass the pitch challenge.
8. **Instrument behaviour.**
   - Does gun alignment done at 1.5 kV hold?
   - Does srot + π keep the field centred?
   - Does a combined stage + mag set count as one write?
   - Does brightness/contrast need correction per view?
9. **Range and fairness of priors.** What is the actual dev-seed duty range? Is using it as fallback rung 3 acceptable under the rules [G]? Confirm with the organisers.
10. **Review points.** None is disputed; all five are applied:
    - shared approach and metric (sections 2, 3A, 3B);
    - focus offset ≥ 1.1 FH with a tooth-length check (site rule);
    - same-frame taper polarity frame P (step 6, validated by battery 5);
    - corrected 39 % and 50 % figures and the reworded rung 5;
    - the exponential rim as a family inside the shared fit (component C).
