# um-mems-gap: the narrower of the two sidewall-to-sidewall gaps beside a moving comb finger, in metres

Evidence tags follow the playbook. **[P]** means measured live in the previous sandbox logs. **[F]** means seen only on the fake instrument. **[G]** means a guess that must be checked offline before the scored run.

**Shared module.** This challenge and um-mems-width run one module, `comb_protocol`, with identical parameters:
- the same instrument steps;
- the same L1 rule, dwell values, stigmator probes and site choice;
- the same edge fit.

Only the final selector, the plausibility window and the tolerance-derived gate numbers differ. These are listed in §2. The protocol defined here is the shared one. Any change to it is made in both challenges together.

## 1. What is measured

**Measurand.** The comb fingers interdigitate in the order moving, fixed, moving, fixed. The um-mems-pitch brief says "skip the fixed finger between them", which confirms the alternation. One period P therefore contains four intervals:

`w_m (moving finger) · g_a (gap) · w_f (fixed finger) · g_b (gap)`

Every gap in the interdigitated region lies between one moving and one fixed finger, so the two gaps beside any moving finger are exactly g_a and g_b.

**value = min(g_a, g_b)**

- Each gap is the horizontal distance between the facing sidewalls of two adjacent fingers.
- It is measured at the top surface of the device layer.
- It is measured only on rows where the fingers overlap.
- It is reported in metres.

Consequences:
- No moving-versus-fixed classifier is needed. The previous SAM model confused the two types 20-26 % of the time [P]. The agent only has to tell finger intervals from gap intervals.
- Excluded:
  - tip-to-body gaps;
  - the gap outside the outermost finger of a comb;
  - open area beyond the finger tips.

**Edge convention: the dominant risk.** At 2.5 kV ETD every finger edge shows a thin bright rim [P]. The blur-explicit fit in §3 recovers the deblurred geometry of each rim:
- outer boundary `a` (facing the gap);
- width `r`;
- amplitude.

From these we define three deblurred positions:
- **E_out\*** = a, the gap-facing boundary of the rim.
- **E_pk\*** = a − r/2, the rim centre.
- **E_in\*** = a − r, the finger-facing boundary of the rim.

Default live convention: **E_out\***, i.e. gap = a_right − a_left [G].
- The previous live code and Varrun's geometry fits both used the "brightness jump between dark surroundings and the bright rim" [P]. They share the same bias, so this does not prove the convention.
- Physical argument [G]: the rim is beam spill-over at the top edge. It thins at low kV ("thin edges at low voltage" [P]) and grows inward as kV rises. The gap-facing boundary is therefore the kV-invariant one.
- Alternative reading [G]: the rim is a sloped sidewall seen from above. Then E_out\* is the bottom edge (minimum clearance) and E_in\* is the top edge. The tilt test in §6 separates the two readings.
- Pre-registered alternative: **E_pk\***. On seed 4 it gives a gap about 0.19 µm (+7.4 %) larger than E_out. This follows from "line centre instead of outer side makes width about 6 % smaller" [P].
- All three conventions, for both gaps and both fingers, are logged in every run.

**Expected range** (all values with the E_out rule):

| Seed | Narrow gap | Pitch | Finger width | Wide gap (derived, equal widths assumed [G]) |
|---|---|---|---|---|
| 4 | 2.554 µm [P] | 13.476 µm [P] | 3.107 µm [P] | 4.7 µm |
| 3 | 1.631 µm [P] | 14.487 µm [P] | 4.306 µm [P] | 4.2 µm |
| 2 | 2.297 µm [P] | 19.949 µm [P] | 3.441 µm [P] | 10.8 µm |

- The wide-to-narrow ratio is 1.8-4.7.
- The plausibility window in G9 is 0.5-7.7 µm, i.e. 0.3-3× the observed range.

**Tolerance.** ±3 % relative:
- 49 nm at 1.63 µm;
- 69 nm at 2.30 µm;
- 77 nm at 2.55 µm.

The playbook's tol/4 design target is 12-19 nm. This strategy does not expect to reach it on narrow gaps; see §2 and §4.

## 2. Instrument plan

**Start state.**
- 4 kV, BSE, mag 750 (hfw 169 µm), res 1024x768.
- tilt 0.544, rot 0.963, srot 0.991.
- Stage at (+419, −62) µm; beam shift (+8.5, −8.6) µm.
- focus 8.870 mm against wd 9.514 mm, i.e. the start focus is 644 µm below wd.

**Why switch to 2.5 kV ETD.**
- With BSE the pads outshine the comb, and locate missed the comb [P].
- At 2.5 kV the rims are thin, fingers did not grow over 6 frames [P], and soimems never charged [P].

**Fixed rules.**
- Never write `wd`.
- Read `touchAlarm` after every stage, tilt or rot change.
- Wait `frameTime + 0.05 s` and take one fresh frame before trusting any image or panel meter [P].
- HTTP timeout about 10 s [G]. Retry reads and idempotent sets 3 times, including read timeouts [P].
- `submit` is never auto-retried.

### Shared comb protocol (identical for um-mems-width)

| Parameter | Value |
|---|---|
| Imaging | 2.5 kV, ETD, spot unchanged from start (6) unless §6 shows spot 5 is needed |
| Focus frames (L1, L2) | dwell 6e-7. L1 at res 512x384, L2 at res 1024x768 |
| Survey frame | 120 µm hfw, 1024x768, dwell 1e-6 |
| Measurement frames | hfw H = clamp(2.2·P0, 30, 40) µm, 1024x768, dwell 2e-6, one frame per site |
| L1 rule | Centre on `wd`, 150 µm steps, extend toward the start focus (step 6) |
| L2 rule | Blur-parabola on the fitted σ at site F: 5 + 3 frames, then ±8 µm |
| Stigmator | Probe stigX, then stigY, at current ±0.15. Third probe at ±0.30 only if the vertex lies outside ±0.15. Vertex clipped to ±0.30. Skip a knob whose σ² response is flat (< 10 %) |
| Sites | S1 = a narrow gap near the comb centre in the overlap rows. S2 = S1 + 2P. F = S1 − 3P, else S1 + 5P, else a point ≥ 0.75·H + 5 µm along the fingers |
| Edge fit | Blur-explicit forward model (§3.C7), deblurred E_out\*, E_pk\*, E_in\* |

**Selector differences.**
- Gap selects min(g_a, g_b). Width selects the finger width.
- Plausibility window and gate numbers: 3 % tolerance here, 2 % for width.

### Step table

| # | Step | mag (hfw) / pixel | hv, det | res, dwell | srot / tilt / rot | Writes | s |
|---|---|---|---|---|---|---|---|
| 0 | Read schema, vacuum, beam, wd, wdMin, frameTime. One set: tilt 0, rot 0, srot 0, bsX 0, bsY 0, hv 2500, etd, res, dwell, mag 100 | 100 (1.27 mm) / 1.24 µm | 2.5 kV ETD | 512x384, 6e-7 | 0 / 0 / 0 | 1 (≤ 9 if each control is a write [G]) | 5 |
| 1 | Gun: gtX, gtY, gsX, gsY. Probe ±δ, parabola on log(transmission), ≤ 2 rounds [P] | same | | | | ~10 | 10 |
| 2 | Aperture (apMeta) and stig centre (scMeta): 3 probes plus the start reading, trilaterate, verify. One-frame wait before every meter read [P]. Gate G1 | same | | | | ~10 | 12 |
| 3 | Contrast and brightness: secant steps on frame percentiles until p1 ≥ 2 %, p99 ≤ 90 % of 65535, < 1 % saturated | same | | | | 2-4 | 3 |
| 4 | Map: frames at stage (0, ±0.3 mm) [G]. Comb recogniser (§3.A) | same | | | | 2 | 4 |
| 5 | Move to comb centre. Set mag, and srot = finger angle + π/2 so the fingers are vertical | 1058 (120 µm) / 117 nm | | | srot ≈ π/2 | 1-3 | 3 |
| 6 | L1 coarse focus (rule below), row-split sharpness S, vertex from all readings [P] | same | | 512x384, 6e-7 | | 9-15 | 10-16 |
| 7 | Survey frame: P0, classification C1, overlap rows, comb extent, choose sites S1, S2, F | same | | 1024x768, 1e-6 | | 1 | 3 |
| 8 | Move to F; set hfw H | H = 30-40 µm → 29-39 nm | | 1024x768, 6e-7 | | 1-3 | 2 |
| 9 | L2 focus, stigmator, refocus. Measures the sensitivity for G5 | H | | 1024x768, 6e-7 | | 15 (≤ 19) | 15-19 |
| 10 | Move to S1. Acquire **M1** | H | | 1024x768, 2e-6 | | 1-2 | 3 |
| 11 | Move +2P to S2. Acquire **M2** | H | | | | 1 | 3 |
| 12 | Fit, gates, submit | | | | | 1 | 2 |
| | **Total** | | | | | **~56-75** | **~78 s + latency ≈ 100-115 s** |

**Step 6: L1 rule (shared).** One data point favours wd: on asic seed 2, wd 9.047 mm against autoFocus 8.96 mm [P].
1. Take 3 frames at wd + {−150, 0, +150} µm. Each step adds about 1.5 µm of blur [G], about 13 px at 117 nm. The 3 µm fingers stay detectable.
2. If the maximum is at an end, step 150 µm beyond that end. Repeat while S increases.
3. If S significance is < 4 at all three frames, extend toward the start focus first. Here that is downward, to wd − 300, −450, −600, −750 µm, and so on.
4. Extension cap: max(|wd − focus| + 300, 600) µm from wd. Here that is 944 µm, so at most 6 extension frames.
5. Once the peak is bracketed, take 3 frames at vertex + {−50, 0, +50} µm, then 3 at ±15 µm.
6. The vertex is a parabola fit through all readings within ±200 µm of the best one.
7. If S significance is < 4 everywhere up to the cap, do not move focus. Shift 60 µm along the comb and retry once.

**Step 9: L2 detail.**
- Focus: 5 frames at f1 + {−60, −30, 0, +30, +60} µm.
  - Fit the fitted blur σ² = σ0² + k²(f − f0)².
  - If the vertex lies outside ±45 µm, add 2 frames on that side.
  - Then take 3 frames at f0 + {−8, 0, +8} µm.
  - δf, the vertex uncertainty, comes from the fit covariance.
- Stigmator: shared probe rule on σ². Then a 3-frame refocus at ±8 µm.
- Sensitivity, kept for G5: the deblurred E_out gap from each L2 frame gives
  s = max(|g(f0 ± 30) − g(f0)|) / 30 µm, in nm per µm.
- Cross-check: if the S peak and the σ vertex differ by more than 10 µm, take 3 more frames around the S peak and use the joint vertex.

**Sampling at H.**

| H | Pixel | Narrow gap | Finger | Narrow gaps per frame | Overlap rows |
|---|---|---|---|---|---|
| 30 µm (P ≈ 13.5) | 29.3 nm | 1.63 µm → 56 px; 2.55 µm → 87 px | 3.1 µm → 106 px | 2 | up to 768 |
| 40 µm (P ≈ 20) | 39 nm | 2.30 µm → 59 px | 3.4 µm → 87 px | 2 | up to 768 |

**Clock and writes.**
- One repair costs ≤ 25 s and ≤ 20 writes.
- Soft deadline 200 s: no new repair starts after it.
- Hard deadline 420 s: submit the best estimate.
- Absolute deadline 540 s.
- Optional refinement stops at 130 writes. Never exceed 175 writes before submit.

**Expected value: plan with q ≈ 0.7.**
- §4 gives about 1.6 % total error on a 1.63 µm gap (q ≈ 0.74 if q is linear [G]) and about 1.25 % on 2.55 µm (q ≈ 0.79).
- That assumes the edge convention is settled offline. P(convention right) ≈ 0.7-0.8 [G].
- At about 110 s, the score if correct is 1000 × 0.7 × 0.80 ≈ 560. The expected score is about 400-450.
- For team ranking, this challenge sits **below** mems-pitch, asic-pad, lens-diameter and the ASIC track challenges at 2.5-4 % tolerance. It should not be prioritised on the assumption that it is "Tier B, easy".
- Because convention feedback is off by default (§5), run order across challenges does not affect this score.

## 3. Measurement algorithm

This is the playbook's oriented-profile metrology (OPM), specialised as follows:
- **Orient:** srot makes the fingers vertical, so the gap lies along image x. Tilt and rot are 0.
- **Profile:** de-skewed row average per block of rows.
- **Estimators:** a comb fit for P, and a blur-explicit edge fit.
- **Formula:** gap = separation of the deblurred facing edges; answer = the smaller of the two gap types.

**A. Locate the comb** (map at mag 100).
- Look for the densest patch of parallel lines.
- The lines must fill the upper, middle and lower thirds of the patch, otherwise a folded spring passes [P].
- Try brightness cutoffs of 35, 25 and 15 % in turn [P].
- Strip thin outlines before taking blocks.
- An empty noisy map must return nothing.
- If both combs are found, take the one with the higher line-contrast score.
- The finger angle comes from the structure tensor of the patch.

**B. Survey** (120 µm view, 117 nm pixel). Run steps C1-C6 below over the full overlap.
- Overlap rows are the row blocks with 4 rims per period. Tip rows show only 2.
- Exclude the outermost interval at each end of the comb.
- P0 is the comb fit over at least 6 periods.
- Classification C1 is the pairing rule (C6) over all periods.
- Interval sizes at this pixel: narrow gaps 14-22 px, fingers 27-37 px, wide gaps 36-92 px. That is enough to classify, but too coarse to measure the answer.

**C. Per measurement frame (M1, M2).** Work on the float image. All intensity levels are local.

1. **Overlap rows.**
   - Split the frame into blocks of 48 rows.
   - Keep blocks with exactly 4 rim peaks per P.
   - Require at least 200 kept rows (G4).
2. **Skew.**
   - Find the angle φ in ±3° that maximises the variance of the row-averaged profile: grid step 0.05°, then golden-section refinement.
   - Shift each row by −(y − y_c)·tanφ, with linear interpolation.
3. **Block profiles.**
   - One de-skewed mean profile f_b(x) per block, so 4-16 blocks.
   - No pre-smoothing before the fit; the model carries the blur.
   - Noise level ν = 1.4826·MAD(diff(f_b))/√2.
4. **Rim seeds.**
   - On a σ = 0.7 px smoothed copy, find peaks with prominence ≥ 5ν.
   - Refine each with a 3-point parabola. These seed C5 and C7 only.
5. **Comb fit.**
   - Assign rims to 4 phase families by ((x − x0) mod P)/P, with P seeded from P0 scaled by the ratio of pixel sizes.
   - Joint least squares x = x0_f + k·P: one common P, 4 offsets.
   - Reject rims with residual > 3 px and refit. This removes the thin arms seen on seeds 3 and 7 [P], and debris.
   - Anti-harmonic check: if a fit at P/2 has interval mismatches below 5 %, keep P only if the 4-family residual is at least 30 % lower.
   - P_acf, used for G8: autocorrelation peak of the block-mean profile, refined with a parabola.
6. **Finger versus gap.**
   - Interval type t = family index of its left rim.
   - W_t = median peak-to-peak width of each type.
   - Two hypotheses: H_even says types 0 and 2 are fingers; H_odd says types 1 and 3 are.
   - For each, compute D_f = |W_f1 − W_f2| / mean and D_g = |W_g1 − W_g2| / mean.
   - Choose the hypothesis with D_f < D_g, and require D_g − D_f ≥ 0.2. On the sandbox seeds, D_g ≈ 0.6-1.3 and D_f ≈ 0.
   - Never use brightness to decide: fingers can turn darker than gaps [P].
   - The result must agree with C1. Registration is by S1 having been centred on C1's narrow gap.
   - Tie-breaker [G]: in the survey frame, follow each interval's centre line along y. A finger's line reaches its root block without crossing a rim. A gap's line crosses a block-edge rim.
7. **Blur-explicit edge fit** (shared with um-mems-width).
   - **Window.** For every gap interval, fit from the midpoint of the left finger to the midpoint of the right finger. This covers half a finger, a rim, the gap, a rim and half a finger.
   - **Geometric model M(x)**, piecewise:

     | Segment | Range | Level |
     |---|---|---|
     | Left finger plateau | x < a − r_L | F_L |
     | Left rim | a − r_L ≤ x < a | F_L + A_L |
     | Floor | a ≤ x < b | B0 + B1·(x − x_c) |
     | Right rim | b ≤ x < b + r_R | F_R + A_R |
     | Right finger plateau | x ≥ b + r_R | F_R |

   - **Forward model.** I(x) = M ⊛ Gaussian(σ). This is analytic: a sum of steps Δ_i·Φ((x − x_i)/σ), with breakpoints a − r_L, a, b, b + r_R. The sloped floor is applied as B1·(x − x_c)·[Φ((x − a)/σ) − Φ((x − b)/σ)], an approximation that is adequate for small B1 [G].
   - **Fit.** Bounded Levenberg-Marquardt (`scipy.optimize.least_squares`). Bounds: r ≥ 0, A ≥ 0, σ ∈ [0.3, 15] px.
   - **Initial values.** a and b from the rim peak plus half the half-max width. σ = 1.5 px.
   - **Two passes.**
     1. Free σ in every window. σ_frame = median over all windows and blocks.
     2. Refit with σ fixed at σ_frame. One PSF per frame decouples σ from r.
   - **No rim.** If A < 3ν, set r = 0. All three conventions then collapse to a.
   - **Quality.** Reduced χ² against ν² must be ≤ 3, otherwise the window is flagged.
   - **Deblurred gaps per window:**
     - E_out: g = b − a
     - E_pk: g = (b + r_R/2) − (a − r_L/2)
     - E_in: g = (b + r_R) − (a − r_L)
   - Finger widths are fitted the same way on finger windows, for G8.
   - Under both rim interpretations (glow or sloped sidewall), a is the gap-facing boundary. Only its meaning changes.
8. **Narrow type.** The gap type with the smaller median. Log g_wide / g_narrow.
9. **Aggregate.**
   - For each distinct narrow gap: median over blocks.
   - Answer: mean over distinct narrow gaps. M1 + M2 give 4.
   - SE = max(SD of per-gap values / √n_gaps, 1.4826·MAD over all block values / √n_blocks).
   - Cross-check: one fit of the 768-row mean profile must agree within 0.3 %.
10. **Blur correction** (logged, applied only if offline tests in §6 show it helps).
    - From the L2 series, fit g(σ²) = g0 + c·σ².
    - If |c·σ_M²| > tol/8, report g − c·σ_M² and flag the run.
11. **Convert.** g [m] = g_px · pixel · cos φ.
    - pixel = the readout `pixel`, read one frame after the last mag change.
    - Cross-check against hfw/1024 and 0.127/mag/1024. Log any mismatch above 0.1 %; the readout wins.
    - Tilt is 0, so there is no projection correction. A residual tilt below 0.02 rad gives at most 0.02 %.
12. **Assert** 1e-8 < value < 1e-3 m before submit.

**Deviations from the playbook.**
1. **No finger-type classifier.** G3 means "finger versus gap, comb interior" only. Justified by the alternation argument in §1.
2. **G5 is based on measured sensitivity**, not on σ ≤ feature/10. The playbook's limit allows 163 nm of blur on a 1.63 µm gap, too loose. A fixed σ ≤ 2 px limit may be unreachable at 2.5 kV. G5 instead bounds the focus-induced bias of the deblurred gap with numbers measured in L2. σ in px is logged as a diagnostic.
3. **Closure uses P_acf**, which is free of any edge convention: w_m + w_f + g_n + g_w is compared with P_acf. The playbook's 2w + g1 + g2 = P is an identity when every term comes from the same edges. Equal finger widths are not assumed.
4. **H is clamped to 30-40 µm**, which keeps the narrow gap at 40 px or more.
5. **The confirmation frame is taken at a fresh site 2P away**, not by repeating the same site. This follows the dose rule and adds distinct gaps.
6. **Explicit contrast and brightness step**, because the autos are locked and the start state is tuned for 4 kV BSE.
7. **Convention feedback from um-mems-width is off by default** (§5).

## 4. Error budget

Worst case is a 1.63 µm gap (tol 49 nm). Values for 2.55 µm (tol 77 nm) are in brackets.

| Source | Estimate | % of 1.63 µm | Basis and control |
|---|---|---|---|
| **Edge convention wrong** (E_out vs E_pk) | ≈ 190 nm | 11.6 % (7.4 %) | [P] seed 4. Settled offline (§6). Residual after the tests ≈ 1 % [G] |
| Edge-model mismatch (rim not a top-hat, PSF not Gaussian) | ≤ 10 nm target | 0.6 % | [G]. Synthetic mismatch tests and the kV/mag tests in §6 must show this |
| Focus and astigmatism residual, through the deblurred fit | ≤ tol/8 = 6 nm when gated | 0.4 % | G5 bounds s·δf. Without deblurring, ours vs autos was −0.1 to −1.2 % [P] |
| Pixel scale | ≤ 0.1 % | 0.1 % | Readout plus stage-shift test [G] |
| Skew after correction, residual tilt ≤ 0.02 rad | < 0.03 % | ~0 | cos φ applied; G2 |
| Random edge noise (≥ 200 rows × 4 gaps) | 2-4 nm | 0.2 % | [G] |
| Gap-to-gap variation | 5-10 nm | 0.3-0.6 % | [P] repeat spreads of 9-10 nm |
| Dose growth at 2.5 kV (L1 at 120 µm, 1 frame per site at H) | < 5 nm | < 0.3 % | [P] 3.128 → 3.129 µm over 6 frames |
| Floor shading asymmetry | ≤ 10 nm with the sloped floor term | 0.6 % | [G]. Left-versus-right comb test |
| Thin arms and debris | ≤ 5 nm after rejection | 0.3 % | Comb-fit residual cut, block median. No dust in scored runs |
| Partition error (finger taken as gap) | Catastrophic | — | Prevented by G3, G8 and G9; not budgeted |

**Totals.**
- Root sum excluding the convention: about 20 nm, i.e. 1.2 % (0.8 %).
- Adding a 1 % residual convention uncertainty: about 26 nm, i.e. **1.6 %, q ≈ 0.74**. On 2.55 µm: about 32 nm, **1.25 %, q ≈ 0.79**.
- This misses the playbook's tol/4 target on narrow gaps. The planning number in §2 is therefore q ≈ 0.7.
- The previous live gaps disagreed with the autos-based repeats by up to 1.2 % (2.297 vs 2.326 µm) [P]. That is consistent with this budget, not better.

**The edge convention is the only term that can exceed the tolerance by itself.** Removing it is the purpose of §6.

## 5. Submit gates and fallbacks

Gates are evaluated after M2. Confidence is the weighted fraction of gates passed. It is logged and never blocks a submit.

| Gate | Pass condition | On failure |
|---|---|---|
| G1 beam | transmission ≥ 90 %; wobble ≤ 0.5 px; stig shift ≤ 0.3 px | Second align round. If still below 50 % after 2 rounds, continue with 4× dwell everywhere |
| G2 geometry | tilt and rot within 0.02 rad of 0; srot within 0.02 rad of target; fingers within ±3° of vertical | Re-set once (1 write), re-read after one frame |
| G3 identity | comb recognised; ≥ 4 periods in the survey; D_g − D_f ≥ 0.2; C1 matches the fine classification; interval not at a comb end or a tip | Use the tie-breaker. If still ambiguous, take the hypothesis whose narrow gap is smaller than both finger widths (true on all 3 sandbox seeds [P]) and set confidence low |
| G4 sampling | narrow gap ≥ 40 px; ≥ 200 overlap rows per frame; ≥ 3 distinct narrow gaps over M1 + M2 | Gap < 40 px: H ← H/1.5, re-centre, re-measure (≈ 8 s, 3 writes). Too few rows: move to the centre of the overlap |
| G5 sharpness | (i) S significance ≥ 10; (ii) δf ≤ 8 µm; (iii) s·δf ≤ tol/8 of g (0.375 %); (iv) σ_frame ≤ 0.25·g_n and reduced χ² ≤ 3 in ≥ 80 % of windows; (v) blur correction \|c·σ_M²\| ≤ tol/4 | Repeat L2 once at a new focus site (≈ 15 s, 15 writes), then re-measure at fresh sites. If (iii) still fails: submit with confidence 0.5 and log s for the offline review. The value is still the best available |
| G6 stability | saturation < 1 %; `charging` off; mean brightness of M1 vs M2 within 5 %; narrow gap from M1 vs M2 within 0.75 % | Saturation: contrast step and re-acquire. Disagreement: M3 at S1 + 4P, take the median of 3 |
| G7 precision | SE ≤ 0.75 % of the gap | Add M3 (≈ 3 s, 1 write) |
| G8 cross-check | (i) \|w_m + w_f + g_n + g_w − P_acf\| ≤ 0.5 % of P; (ii) comb-fit P vs P_acf within 0.3 %; (iii) fitted r_L and r_R within 50 % of each other; (iv) fine g_n within 6 % of the survey g_n | (i) or (ii): refit with a 2 px residual cut; if that fails, use closure fallback 3. (iii): log the asymmetry; if t < 150 s, also measure the other comb and average |
| G9 plausibility | 0.5 ≤ g_n ≤ 7.7 µm; g_n < g_w; g_n < P/3 | Partition or harmonic error: rerun C5-C6 with the other hypothesis; accept only if G8(i) then passes |

**Policy.**
- All gates pass: submit immediately.
- Otherwise, if t < 200 s and fewer than 2 repairs have been used: repair only the failing gate, then re-measure at a fresh site.
- Otherwise: walk down the ladder.

**Ladder** (something is always submitted by 420 s):
1. The gated value under the primary convention.
2. The ungated fine value from M1 + M2 (+ M3).
3. Only one gap type resolved:
   - If the wide gap and both fingers are resolved: g_n = P_acf − w_m − w_f − g_w, same convention.
   - If only the narrow gap is resolved: classify with C1 and use its value.
4. The coarse narrow gap from the 120 µm survey, same algorithm. Accuracy about ±2-3 % [G].
5. The sandbox median, 2.30 µm. Almost certainly outside tolerance; it exists only so that an answer is submitted.

**Convention selection.**
- Primary: the winner of the §6 tests. If they tie, E_out\*.
- Fixed before any scored run and recorded in config as `CONVENTION_PRIMARY`.

**Feedback from um-mems-width: `CONVENTION_FEEDBACK = False`** until the organisers confirm in writing that using our own scored reply is allowed. If it is switched on, all of these must hold for operator 1's width reply to switch this challenge to the runner-up convention:
- The width run used the same `comb_protocol` and the same primary convention.
- Its reply was "value out of tolerance".
- It passed **every** gate G1-G9.
- No other explanation exists:
  - no outage, timeout or retry between L2 and submit;
  - G3 margin ≥ 0.25;
  - G5(iii) passed with margin;
  - G8(i) closure ≤ 0.3 %;
  - width within 3 % of its own survey value;
  - submitted before 200 s, so no ladder value was used.

Width tolerance (2 %) is well below the convention offset (6 %), so such a reply discriminates. If any condition fails, keep the primary convention.

**Team hedge.** A second operator re-runs this challenge only if operator 1 failed. They use the pre-registered alternative E_pk\* and no values from operator 1's run.

## 6. Offline validation

**Replay corpus.**
- Dev seeds 1, 2, 3, 4, 6 and 7.
- For each: `apply_challenge_start(inst, "um-mems-gap")`, then the full live state machine without submitting.
- Save every frame, readout and write.
- Holdout seeds 5 and 10 are used once, after the code is frozen.

**References** (none is ground truth):
1. Autos-based repeat: 4 fresh narrow gaps after the sandbox autoFocus and autoStig.
2. Varrun's geometry files for the 6 dev seeds. They check the partition, the alternation, the comb-end exclusion and that min(g_a, g_b) is the narrow gap beside a moving finger. Their gap values (rim-jump rule, about ±0.1 µm) catch only gross errors.

**Synthetic unit tests for the edge fit** (no instrument needed).
- Generate profiles with known a, b, r and plateaus:
  - rim width 0-6 px;
  - σ from 0.5 to 5 px;
  - sloped and asymmetric floors;
  - noise at live ν;
  - bright lines inside gaps.
- In-model test: every convention recovered within 0.05 px, and no trend with σ (slope below 0.01 px per px of σ).
- Model-mismatch tests: Gaussian-shaped rims, exponential rim decay, and a PSF with Lorentzian tails at 20 % weight.
  - The deblurred E_out gap must stay within 10 nm at 30 nm pixels across σ = 1-4 px.
  - Otherwise, refine the rim shape before going live.
- Pairing classifier:
  - correct for g_w/g_n from 1.2 to 6 with ±10 % finger-width mismatch;
  - flags g_w/g_n = 1.05 as ambiguous.

**Live sensitivity test** (seeds 1-4).
- Defocus the L2 series to ±60 µm. The deblurred gap must stay within 0.5 % across it.
- Record s and δf, to set expectations for G5.
- Decide whether the blur correction (C10) reduces the spread. If not, it stays log-only.

**Convention tests** (seeds 1-4, fresh sites per frame, ≥ 3 narrow gaps each).
- **(a) kV invariance:** measure at 2.5, 8 and 15 kV ETD and at 5 kV BSE. The convention with ≤ 1 % spread across kV is the geometric edge. The BSE step has no rim and serves as a rim-free reference.
- **(b) Magnification:** measure at H and H/2. Rim width constant in µm means a physical rim. Since the fit removes blur, a remaining px-scaling indicates model mismatch.
- **(c) Tilt:** using the measured view rule [P], put the width axis on the squashed axis and tilt to 0.3 rad. Under the correct top-edge convention the top width scales as cos θ. A sloped sidewall shows one-sided change.
- **Decision rule:** E_out\* wins unless another convention wins both (a) and (c) by more than 2× its error.

**Instrument tests.**
- Stage-shift scale: a 20 µm move must match cross-correlation within 0.3 %.
- Isotropy: pitch along y at srot 0 against along x at srot π/2, within 0.2 %.
- srot 90° against 270°: gap within 0.5 %.
- Left comb against right comb: within 1 %, otherwise measure both combs live.
- srot keeps the image centre within 1 µm.
- Sign of stage moves under srot = π/2.
- Is a multi-control `set` one write?
- L1: true focus position relative to wd in this start state.
- Fitted σ at 2.5 kV with spot 6 against spot 5.

**Robustness.**
- Fault injection: every 7th call times out, plus one 503.
- Pass if the run still submits before 420 s with ≤ 120 writes.

**Go-live gate.**
- 6/6 dev seeds within 1.5 % (tol/2) of the autos-based reference under the chosen convention.
- Partition and narrow-gap identity correct on 6/6 against Varrun's geometry.
- All gates pass on ≥ 5/6.
- Time ≤ 120 s and ≤ 90 writes on ≥ 5/6.
- Then one untouched pass on holdout seeds 5 and 10.
- um-mems-width must pass its own go-live gate on the same code version.
- The fake instrument tests only the state machine and timeouts. It draws fingers about 10 % wider than its own truth [F].

## 7. Open questions

**Review points.** None is disputed. Three nuances:
- The L1 evidence for wd is one ASIC data point [P]. That is why the rule extends toward the start focus up to 944 µm here, rather than trusting wd alone.
- σ ≤ 2 px remains a logged diagnostic. The live tests will show whether it is reachable at 2.5 kV.
- The planning q ≈ 0.7 includes a guessed 1 % convention residual. If tests (a)-(c) agree to better than 0.5 %, raise it to about 0.78.

**Needs sandbox experiments.**
1. Edge convention: tests (a)-(c). This is the deciding risk.
2. Rim as edge glow or as sloped sidewall. If sloped, "gap" is assumed to mean minimum clearance, E_out\* [G].
3. Whether the top-hat + Gaussian model is adequate, i.e. whether the mismatch is ≤ 10 nm on real profiles.
4. In-focus σ at 2.5 kV with spot 6 against 5, and the typical s·δf, to confirm G5(iii) is usually met.
5. Floor symmetry at 2.5 kV ETD, and whether left and right combs agree.
6. Overlap length against the 200-row requirement. Is the root-continuity tie-breaker visible at 120 µm?
7. Are all narrow gaps on a comb equal? Is the rotor offset between combs?
8. Do the thin arms on seeds 3 and 7 cross the gaps or run inside them?
9. Dose growth over the 120 µm L1 series plus one measurement frame at 2.5 kV.
10. Must `wobble` be on for `apMeta` to update? Are 2 gun rounds enough from 4 % transmission?
11. Is a multi-control set one write? Does srot rotate about the image centre? Sign of stage moves under srot = π/2.
12. Organisers: is using our own um-mems-width reply allowed? Is the cross-operator hedge fair?

**Guesses this strategy relies on.**
- E_out\* as the default convention.
- Model-mismatch bias ≤ 10 nm.
- The blur correction rule.
- q linear in error.
- P(convention right) ≈ 0.7-0.8.
- Blur ≈ 0.01 × defocus.
- Map frame positions (0, ±0.3 mm).
- L1 cap rule.
- Stigmator probes of ±0.15 and ±0.30.
- 10 s HTTP timeout.
- Lowering tilt is safe.
- Root-continuity tie-breaker.
- Survey accuracy of ±2-3 %.
- Equal finger widths, used only for the wide-gap estimate in §1.
