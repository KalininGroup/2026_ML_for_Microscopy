# um-lens-pillar-diameter: top diameter of one pillar in the uniform square test field beside the metalens, in metres

## 1. What is measured

**Feature.** The target is a pillar in the uniform square test lattice next to the metalens.
- On every dev seed the field is about 59.8 µm square [P].
- Lens pillars vary in size, so they are a trap and are rejected.
- The alignment cross is background, not a target [P].

**Quantity.** The diameter of the flat top face of one pillar, imaged top-down at tilt 0.
- In a top-down view the top face and the base are concentric.
- "Top" only matters if the sidewall shows as a band, which happens for a taper or a footing. In that case the top edge is the inner boundary of the band.
- If the sidewall is vertical, there is a single geometric edge. In SE contrast the bright bloom rim lies inside it.
- Which case the simulator renders is unknown [G]. The tilt test in section 6 settles it, and the result becomes the config constant `PILLAR_EDGE`.

**Answer.**
- The field is uniform, so the answer is the median over about 100–360 pillars on two fresh sites.
- The per-pillar spread gate (section 5) makes sure "a single pillar" and "the median" agree.
- Units are metres, for example `2.5e-07`.

**Expected range.**
- Lattice period p = 0.449–0.469 µm, from lens-period runs on seeds 2 and 4 [P]. Pillars cannot touch, so D < p.
- Plausible metalens fill D/p ≈ 0.3–0.75 gives D ≈ 0.14–0.35 µm [G].
- Planning value: D = 0.25 µm [G].
- D/p is measured on dev seeds 1–4, 6 and 7 before going live (section 6).

**Tolerance.**
- 3 % relative: 4.2 nm at D = 0.14 µm, 7.5 nm at 0.25 µm, 10.5 nm at 0.35 µm.
- Design target is total error ≤ tol/4, which is 1.9 nm at 0.25 µm (q ≈ 0.88).

## 2. Instrument plan

**Shared test-field module (review point 1).**
- Locate, centring, site table, focus ladder, lattice FFT/fit and fold all live in one module, `testfield`. This challenge and um-lens-period both import it.
- Per-challenge parameters are only the measurement hfw, hv/detector and the final estimator. um-lens-period measures the lattice vectors; this challenge folds and fits the pillar.
- Shared constants:
  - **Recogniser:** lens = largest disc of 300–450 µm diameter. Test field = uniform square of 50–70 µm side, centre within 1.5 lens diameters of the lens edge. Crosses (two thin bars) and thin outlines are removed first. Brightness cutoffs are 35 / 25 / 15 % [P].
  - **Focus ladder:** L1 at 120 µm on the square's edges, then mid at 30 µm on site S′, then close-up at measurement hfw on site S, with the extension rule.
  - **Site table:** see below.
- I have not seen the lens-period draft's own note 2. If its constants differ when the two drafts are merged, the module wins and both challenges' offline tests are rerun on it.

**Imaging state for the whole run** (set in Stage 0, never changed mid-run, per review point 3):
- tilt 0, rot 0, srot 0, bsX 0, bsY 0, ETD.
- hv = `PILLAR_HV`, chosen offline by the folded-contrast test in section 6 from {1.5, 2.0 if the schema allows it, 2.5} kV.
- Placeholder until the test runs is 2.5 kV [G], because visibility is the binding constraint:
  - Pillars were "hard to see" at 2.5 kV in an 8 µm view, with no charging [P]. 1.5 kV is likely worse.
  - 1.5 kV is the only setting with flat test-field brightness over 8 frames [P]. 2.5 kV rose from 40 to 47 % over 8 frames [P], which the fresh-site rule handles.
- 5 kV shows pillars clearly but charges, and 10 µm close-ups burned a mark [P]. It is not used unless both low-kV options fail offline.
- Keeping hv fixed avoids the up-to-3 µm image shift and refocus that an hv change causes [P], and the gun re-check.
- `spot` stays at its start value of 5 unless the offline test shows a smaller probe helps [G].

**Magnification.** mag = 0.127 / hfw. The `pixel` readout is read one frame after every mag change.

**Sites (shared table)**, stage offsets in µm from the field centre C found in step 6. Half-side of the field is 29.9 µm.

| Site | Offset | View | Used for |
|---|---|---|---|
| S′ (sacrificial, mid) | (−22, −11) | 30 µm view spans x −37…−7: the field's left border lies inside it at column ≈ 240, a strong vertical edge | mid focus |
| S (sacrificial, close) | (−15, −11) | 8 µm view: x −19…−11, y −14…−8 | close-up focus, stigmation |
| A (measure) | (+15, +11) | 8 µm: x 11…19, y 8…14 (lens-period 15 µm view: x 7.5…22.5) | 2 frames |
| B (measure) | (+15, −11) | 8 µm: x 11…19, y −14…−8 | 1 frame |
| R1, R2 (repair) | (−15, +11), (0, ±20) | 8 µm | fresh re-measure |

Neither S nor S′ overlaps A, B or R. All measurement views sit ≥ 7 µm inside the square.

**Choosing the measurement hfw.**
- hfw_m = clamp(32·D_c, hfw_min, 10 µm), which puts D at about 32 px.
- hfw_min = max(4.4 µm, 0.127 / mag_max).
- The full plan needs mag ≤ 28 900 (hfw 4.4 µm). This is only needed for D_c < 0.16 µm.
- Mag 15 900 is enough at the planning value D = 0.25 µm.

**Step table**

| # | Step | Settings | Writes | Time |
|---|---|---|---|---|
| 0 | **Normalise.** Read the schema: control names, the `res` and `detector` enums, the hv range (does it allow 2.0 kV?), and **max mag**. Record `mag_max` and set the sampling path (section 3, step 0). Read vacuum, beam, `wd`, `wdMin`, `touchAlarm`, `frameTime`. One set. Read `touchAlarm` after it. Never touch `wd`. | `tilt 0, rot 0, srot 0, bsX 0, bsY 0, hv PILLAR_HV, detector etd, res 512x384, dwell 6e-7, mag 100` | 1–3 | 5 s |
| 1 | **Column.** Gun parabola on log(transmission). Aperture and stig-centre trilateration, with a one-frame wait before every panel read [P]. Playbook §4, gate G1. | | ≤ 25 | 20 s |
| 2 | **Map.** Two frames, pixel 1.24 µm. Frame centres at (0, ±0.3 mm) [G]. Single pillars are invisible at this scale [P]; the field shows as a solid square. | mag 100, 512x384, 6e-7 | 2 | 6 s |
| 3 | **Recognise** with the shared limits. | analysis | 0 | 1 s |
| 4 | **Approach** the field centre. | mag 1058 (hfw 120 µm, pixel 117 nm) | 1–2 | 3 s |
| 5 | **L1 coarse focus** on the square's vertical edges. Row-split S on frames decimated to native 512 columns. 5 frames over `wd` ± 300 µm, then 3 + 3; vertex from all readings [P]. If the peak lands on a span edge, extend ±300 µm once (2 writes). Then set brightness/contrast so the mean is 35–50 % FS with < 0.5 % saturated. | 120 µm, 512x384, 6e-7 | 11 (+2) + 1–2 | 15 s |
| 6 | **Fine centring.** Fit the four square edges. C = intersection of the mid-lines, good to about 0.5 µm. | analysis | 0 | 1 s |
| 7 | **Mid focus at S′.** Metric is S summed over the border edge (broad capture range) plus the lattice texture (narrow, sharp). 5 frames at z1 ± 120 µm in 60 µm steps, then 3 at ±20 µm around the vertex. Vertex from all 8 readings; expected residual ±5–10 µm. From the best frame, a coarse fold (§3) gives D_c and p. | hfw 30 µm (mag 4233, pixel 29 nm), 512x384, 6e-7 | 2 + 8 | 13 s |
| 8a | **Move to S and set hfw_m.** Check the histogram: rim p99.9 < 0.95 FS, otherwise lower contrast. | hfw_m, 512x384, dwell 1e-6 | 2 + 0–1 | 3 s |
| 8b | **Close-up sweep.** 5 frames at z2 + {−6, −3, 0, +3, +6} µm. Metric per frame (step 8c, §3). | same | 5 | 7 s |
| 8c | **Extension rule (review point 2).** If the metric minimum is on an end frame, or the metric is monotonic over the sweep, take one frame 6 µm beyond the better end and refit. Repeat up to 3 times (reach ±24 µm). Then set focus to the vertex z* and take 1 confirmation frame, which also serves as the stigmation baseline. Still monotonic after 3 extensions → repair F (section 5). | same | 1 + 0–3 | 1.5–6 s |
| 9 | **Stigmation**, only if σ_maj/σ_min > 1.15 or σ_maj > D/12 on the confirmation frame. Probe stigX ±0.15 and stigY ±0.15 (4 frames). Fit a parabola to σx² + σy² per knob; skip a knob whose response changes < 10 %. Set both, clamped to ±0.4 of start. Then 3 focus frames at z* + {−2, 0, +2} µm. | same | ≤ 8 | 10 s |
| 10 | **Measure site A.** Move (1 write), set res and dwell (1 write). Wait `frameTime + 0.05`. Take A1 and A2 (≈ 1.6 s scan each). Read `charging`, `pixel` and the tilt/rot/srot readouts (free). | hfw_m, **1024x768**, dwell 2e-6 | 2 | 6 s |
| 11 | **Measure site B.** Analyse A1 (≈ 2 s CPU) while moving to B. Take B1. Skip B if t > 160 s. | same | 1 | 6 s |
| 12 | **Gates (§5), submit.** | | 1 | 1 s |

**Budget.**
- Writes ≈ 80–92 of 180. Optional repair stops at 130 writes.
- Instrument time ≈ 105–115 s plus request latency. The per-frame overhead of about 1.2–1.5 s per set + wait + read is [G] and must be measured.
- Target submit ≤ 125 s (score factor 0.78), and ≤ 132 s if all three focus extensions run. That is slightly over the Tier B 120 s target. The extensions buy P(correct), and 7 s costs 1.4 % of score.
- Soft deadline 200 s, hard deadline 420 s, absolute deadline 540 s.

**At the measurement site (planning value).**
- Pixel 7.8 nm. D ≈ 32 px, p ≈ 59 px.
- About 220 pillars per 8 × 6 µm frame, about 180 of them complete.
- No frame averaging: the fold does the averaging.

## 3. Measurement algorithm

**Deviations from the playbook, with reasons**
1. **Profile type.** OPM "reduce to 1-D" becomes a 2-D lattice fold (a super-resolved mean pillar) followed by the 2-D case of the shared blur-explicit edge fit.
   - A single 0.25 µm disc has too few edge pixels for nm precision.
   - Folding 180 pillars is the cheap precision the brief invites.
2. **Three focus levels** (120 → 30 → hfw_m µm) instead of two, plus the extension rule.
   - Depth of field is about 1 µm at an 8 µm view [P], and the L1 residual can be ≤ 110 µm [P].
   - Two levels cannot bridge that.
3. **Stigmation for a 2-D target** reads both blur axes from the fitted Σ of the fold, instead of repeating at srot + 90°. This saves about 6 frames [G].
4. **Edge convention.** The playbook default is E_out for raised features. Here "top" is R_t from the model below, pending section 6. E_out, E_pk and E_in are still logged every run.
5. **hv** is fixed in Stage 0 from the offline test. There is no mid-run switch.

**Step 0: sampling path, decided at Stage 0 from `mag_max`.**
- **Full:** mag_max ≥ 28 900. hfw_m as in section 2, gate D ≥ 30 px.
- **Reduced:** mag_max is below that and D_c·1024·mag_max/0.127 ≥ 20 px.
  - Use hfw_m = 0.127/mag_max.
  - Relax G4 to D ≥ 20 px.
  - Add the fresh repair site R1 as a third measurement frame to restore the pillar count.
  - The fold samples the edge at sub-pixel phases and the fit models pixel integration, so the bias stays small [G, verified by the synthetic tests in section 6].
- **Coarse:** D < 20 px even at mag_max. Measure anyway, flag low confidence, and enter the submit ladder at rung 2.

**Per measurement frame** (native 1024x768, no interpolation):

1. **Flatten.** I′ = I / G(I, σ = 2p) · mean(I). Nothing is thresholded.

2. **Lattice from FFT** (shared with lens-period).
   - Hann window, |FFT|.
   - Search the annulus of periods 0.35–0.65 µm. k1 = strongest peak; k2 = strongest peak at 90° ± 10° from k1.
   - Refine each peak by a Gaussian fit to the log of its 3×3 neighbourhood, then invert to a1 and a2.
   - Anti-harmonic rule: if a peak at k/2 has ≥ 20 % of the amplitude, use it.

3. **Pillar centres.**
   - Make a first fold with the FFT lattice to get a template.
   - Normalised cross-correlation against the template.
   - One peak per lattice site, refined by a 2-D parabola.

4. **Lattice fit** (shared).
   - Least squares r_ij = r0 + i·a1 + j·a2 + a row-linear drift term. Report the residual RMS.
   - Fit 2×2 tiles separately to detect drift or charging distortion.
   - The lattice is square [P, um-lens-period brief]. If |a1| and |a2| differ by more than 0.2 %, apply the affine that equalises them while keeping the x scale, and log it.

5. **Select pillars.** Drop any pillar that:
   - lies within 0.6p of the border;
   - has correlation < 0.7 × median (defects, sandbox dust, burn);
   - has a centre residual > 0.1p.

6. **Fold.**
   - Map every pixel within 0.5p of a kept centre to its offset from that centre.
   - Accumulate into 0.25 px bins: mean image P(dx, dy), count map N, variance map.
   - Require ≥ 90 % of bins with N ≥ 10. If not, change mag by +1.3 % (1 write) and retake. The lattice is generically incommensurate with the pixel grid, so this rarely triggers.

7. **Blur-explicit edge fit, 2-D case (review point 5).**
   - This is the same primitive, `edges.fit_blur_explicit`, used by every width, gap and duty challenge. Only the distance function changes:
     - 1-D challenges use d = signed distance along x from edge position e.
     - Here d = R_t − r, with r measured from the pillar centre (x0, y0), which is also fitted.
   - Shared intensity model on the signed distance d (inside positive):
     I(d) = B + A_t·H(d) + A_e·exp(−d/λ)·H(d) + A_s·H(−d)·H(d + w).
     - The A_e term is the SE bloom inside the top edge.
     - The A_s term is the sidewall band of width w = R_b − R_t.
   - Render on a 0.25 px grid. Convolve with a 2-D Gaussian of covariance Σ (σx, σy, ρ). The pixel box (pixel/√12, 2.3 nm at 7.8 nm pixel) is added to Σ.
   - Weighted least squares (`scipy.optimize.least_squares`, weights from the fold variance map). Two variants:
     - **V0:** vertical wall, w = 0.
     - **V1:** free band. Used only if BIC improves by > 10 and w > max(σx, σy).
   - Starts at R_t ∈ {0.25p, 0.35p, 0.45p}; keep the lowest cost.
   - Outputs: R_t, R_b, σ_maj, σ_min, the parameter covariance, and residual RMS / noise.
   - The same σ_maj feeds the focus metric (8c) and gate G5.

8. **Model-free radial edges** (shared definitions, logged every run).
   - Azimuthal average of P in 0.25 px radial bins, then a derivative of Gaussian (σ_d = 1 px).
   - E_in = half level between top plateau and rim peak, on the inner flank.
   - E_pk = rim peak.
   - E_out = half level between rim peak and substrate, on the outer flank.
   - Each is found by linear interpolation at the half level.
   - Repeat in 4 sectors (0°, 45°, 90°, 135°, each ±22.5°) for directional diameters.

9. **Per-pillar values** (spread gate only).
   - Radial profile of each pillar from its own pixels, edge at the configured convention.
   - Correct by the offset between the folded model value and the folded model-free value, giving D_i.

10. **Focus metric (step 8c).**
    - Primary: σ_maj² from step 7, if the fit converged and σ_maj < D/2.
    - Otherwise use −log S, the row-split sharpness on native-decimated rows.
    - Fit σ²(z) = σ0² + c²(z − z*)² for the vertex. The quadratic form follows from blur diameter ∝ |defocus| [G].
    - With the S metric, fit a parabola to log S near its peak.

11. **Convert.**
    - D_px = 2·R_t, or 2·E_conv if `PILLAR_EDGE` selects a model-free edge.
    - D = D_px × `pixel`, using the readout taken after the last mag change. Cross-check against hfw/1024 and 0.127/mag; a mismatch > 0.1 % is logged and the readout wins.
    - Tilt: if |tilt readout| > 0.005 rad, scale the axis across the tilt axis by 1/cos(tilt). The effect is < 0.02 % at ≤ 0.02 rad.
    - srot = 0 and is irrelevant for a circle.

12. **Combine.**
    - D = mean(D_A1, D_B1), plus D_R1 on the reduced path.
    - A2 is used only for the stability and dose gate.
    - Standard error = bootstrap over pillars within each frame, combined with half the site-to-site difference.

13. **Units check.** Assert 5e-8 < D < 4.5e-7 and D/p < 0.95. Submit `value = D` in metres.

**Which number is "top".**
- `PILLAR_EDGE = model_Rt` [G, pending the tilt test].
  - Under V0 this is the geometric edge, outside the inner bloom.
  - Under V1 it is the inner edge of the sidewall band.
- Pre-registered alternative for a second operator: `E_out`, the outer half level, which is the base edge for a tapered pillar. It is logged every run, so switching needs no new code.

## 4. Error budget

Values are for D = 0.25 µm on the full path (pixel 7.8 nm). Tolerance 7.5 nm; design target 1.9 nm (0.75 %).

| Source | Estimate | Basis | Control |
|---|---|---|---|
| Pixel scale (readout) | ≤ 0.2 % [G] | Lens period agreed with autos-based values to 0.13 % across zooms [P] | hfw/mag cross-check; offline stage-shift test |
| Scan anisotropy, drift | ≤ 0.2 % after correction | Square lattice used as an internal standard | Lattice tiles; affine fix |
| Statistics (≈ 180 pillars × 2 sites) | ≤ 0.2 % [G] | ~2 % per-pillar edge noise / √180 | G7 |
| Low folded contrast at the chosen hv | ≤ 0.3 % if fold CNR ≥ 20 [G] | Pillars "hard to see" at 2.5 kV by eye [P]; the fold gains √180 ≈ 13× | Offline hv test (§6); in-run CNR gate |
| Blur bias after the explicit fit | ≤ 0.3 % [G] | A threshold would be biased by ≈ σ²/(2R) = 0.9 nm (0.7 %) at σ = 15 nm; the fit models it | G5: σ ≤ D/10 |
| Astigmatism residual | ≤ 0.3 % [G] | Elliptical Σ fitted directly | G5 ellipse ratio; G8 sectors |
| Focus residual | absorbed in fitted σ | Close-up sweep with extensions reaches ±24 µm around the mid-rung vertex | 8c; G5 |
| Dose growth or charging | ≤ 0.3 % [G] | MEMS grew 15 % at 15 kV but not at 2.5 kV [P]; 1.5 kV metalens flat, 2.5 kV +7 % brightness over 8 frames [P] | ≤ 2 frames per measurement site; G6 |
| Reduced sampling path (D 20–30 px) | +0.2–0.4 % [G] | Pixel box and bin coverage | Synthetic test; third site |
| Tilt residual | < 0.02 % | cos(0.02 rad) | G2 |
| Brightness clipping | 0 if gated, several % otherwise | Clipped rims shift the half levels | Saturation gate |
| **Subtotal without convention** | **≈ 0.7 % RSS (≈ 1.8 nm), q ≈ 0.88 [G]** | | |
| **Edge convention** | **5–12 %, binary** | A 15 nm rim or band moves D by 30 nm; on MEMS, line centre versus outer side differed by 6 % [P] | Section 6 decides `PILLAR_EDGE` before going live. **Dominant risk.** |

## 5. Submit gates and fallbacks

**Gates**, checked on A1 and B1 (and R1 on the reduced path).

| Gate | Pass condition |
|---|---|
| G1 beam | Transmission ≥ 90 %, wobble ≤ 0.5 px, stig shift ≤ 0.3 px |
| G2 geometry | tilt, rot and srot readouts within 0.02 rad of 0, read after one frame |
| G3 identity | Two FFT peaks at 90° ± 1°, \|a1\|/\|a2\| = 1 ± 1 %, p in 0.40–0.55 µm. Lattice present in all 4 tiles. No straight edge > 2 µm in view (border, cross). Robust CV of D_i ≤ 5 %, which rejects lens pillars. |
| G4 sampling | D ≥ 30 px (reduced path ≥ 20 px). ≥ 50 complete pillars per frame and ≥ 100 in total. Fold coverage ≥ 90 % of bins with N ≥ 10. Fold CNR = (plateau − substrate) / bin noise ≥ 20. |
| G5 sharpness | σ_maj ≤ D/10 (3.2 px at 32 px). σ_maj/σ_min ≤ 1.3. Fit residual RMS ≤ 1.5 × noise. |
| G6 stability | Saturated pixels < 1 % (rim p99.9 < 0.95 FS). `charging` readout off. Mean brightness A1 vs A2 within 5 %. Lattice shift between frames < 1 px. D_A1 vs D_A2 within 0.75 %. |
| G7 precision | Standard error of D ≤ 0.75 % |
| G8 cross-check | D_A1 vs D_B1 within 1 %. Sector diameters 0° vs 90° and 45° vs 135° within 1 %. Under V0, model R_t vs the model-free edge of the same convention within 1 %. |
| G9 plausibility | D/p in 0.25–0.9 and within 0.3–3× the dev-seed D range |

**Repairs.** At most 2, and only while t < 200 s and writes < 130. Each repair ends with a re-measure on a new fresh site (R1 or R2, 2–3 writes).

| Failure | Repair |
|---|---|
| **F:** close-up focus still monotonic after 3 extensions | Back to S′ at 30 µm. 5 frames at z ± 30 µm in 15 µm steps with the lattice-texture S. Then redo 8b–8c at S. ≈ 14 writes, 16 s. |
| G5 blur or ellipse, or G8 sector mismatch | At S: stigmation probes plus a 3-frame focus touch-up. ≈ 7 writes, 12 s. |
| G4 fold CNR < 20 (pillars faint at the chosen hv) | **No hv switch** (review point 3). On a fresh site, dwell 4e-6 and 3 frames registered on the lattice and combined before folding. ≈ 3 writes, 10 s. Doubles the CNR by √(2×3) ≈ 2.4. |
| G6 drift or charging | Dwell 1e-6 with 3 registered frames, fresh site |
| G6 dose growth (A2 > A1) | Use B1 only, plus one more fresh site |
| G3 fails | Back to the 30 µm view and re-centre on the square. If no lattice is inside the square, locate fallback: four 120 µm views around the lens perimeter (4 writes) looking for a uniform square with a lattice FFT. |
| G4: D below the path minimum | Reduce hfw_m down to hfw_min (1 write). If already at hfw_min, switch to the reduced or coarse path. |
| Fold coverage fails | Mag +1.3 % |

**Submit ladder.** Something is always submitted.
1. Gated D.
2. Ungated D from the best single fresh frame.
3. Coarse D_c from the 30 µm fold with the blur-explicit fit (expected ±5 % [G]).
4. D = k·p_live, with k = the median D/p over dev seeds and p from any live lattice frame.
5. D = k × 0.459 µm, if no lattice was ever seen.

## 6. Offline validation

**Fake instrument: code paths only.** Its pillars gave −66 to −72 % and ×129 errors [F], and its tilt model is wrong [P].

**Synthetic tests** of `edges.fit_blur_explicit` (2-D case) and the fold, pure numpy.
- Inputs to vary:
  - known R_t and R_b (taper 0–30 nm), bloom, σ 3–35 nm, astigmatic Σ;
  - D at 20, 30 and 45 px;
  - random lattice angle and phase, period/pixel near an integer;
  - row drift, Poisson noise, 5 % defects.
- Pass criteria:
  - |R_t bias| < 0.3 % for σ ≤ D/10 at 30 px, and < 0.5 % at 20 px.
  - V0/V1 chosen correctly in ≥ 95 % of cases.
  - Gates reject σ > D/10, clipping, and a lens-like size gradient.
  - The 1-D case of the same primitive passes the width/gap synthetic suite unchanged.

**hv decision test (review point 3).** Run before anything else that depends on hv, on dev seeds 1–4, 6, 7. For each candidate (1.5, 2.0 if allowed, 2.5 kV ETD), on a fresh site after sandbox autos, at hfw 8 µm, 1024x768, 2 µs:
- Fold CNR.
- D (all conventions).
- D drift over 6 frames.
- `charging` readout.
- Dark-mark check at 30 µm.

Rule:
- Choose the lowest hv with fold CNR ≥ 20, drift < 0.5 %, charging off and no mark, on 6/6 seeds.
- If 1.5 kV passes, its D must also agree with 2.5 kV within 0.5 %, or 2.5 kV is chosen.
- If neither passes, test 3.5 and 5 kV with single-frame measurement and the burn check.
- Optionally also test spot 3 against spot 5 at the winning hv [G].
- The winner is written into `PILLAR_HV`. If it equals lens-period's hv, the module uses one value for both.

**Replay corpus.** `apply_challenge_start(inst, "um-lens-pillar-diameter")` on dev seeds 1–4, 6, 7. Run the full pipeline and save every frame and readout. All image code is re-tested on these replays, including the focus extension rule.
- Also replay with focus deliberately offset by ±10 and ±20 µm before 8b, to show that the extensions recover.

**Autos-based reference.** The same fold code at a fresh site after sandbox `autoFocus`, `autoStig` and `autoStigCentre`. This checks focus and stigmation, not the convention. Require pipeline D within 1.5 % (tol/2) on 6/6 seeds.

**Convention tests** (decide `PILLAR_EDGE`, each on a fresh site).
- (a) kV/detector invariance: 1.5, 2.5 and 5 kV ETD and 5 kV BSE. The geometric edge is the candidate (R_t, E_in, E_pk, E_out) that varies < 1 %. The rim thins at low kV [P].
- (b) Magnification at hfw 6, 8 and 12 µm. A rim constant in nm is physical; one constant in px is blur.
- (c) Tilt at 0.3 and 0.5 rad, srot 0. Fit both contours as ellipses.
  - The top edge is a full ellipse with minor/major = cos(tilt) and a major axis equal to its tilt-0 diameter.
  - The base contour is partly hidden and offset by h·sin(tilt).
  - This identifies which feature is the top and whether a band exists.
- If (a)–(c) disagree, keep `model_Rt` and register `E_out` for the second operator.

**Calibration.**
- Stage-shift test (20 µm move, cross-correlate) against the readout pixel, within 0.3 %.
- |a1| = |a2| at srot 0 and 90°.
- Read `mag_max` from the schema, and check that `pixel` updates one frame after a change at mag ≥ 16 000.
- Record D/p per seed for the fallback constant k.

**Go-live gate.**
- 6/6 dev seeds within tol/2 of the reference, all gates pass, submit time ≤ 150 s, writes ≤ 110.
- um-lens-period also passes on the shared module.
- Then one untouched run on holdout seeds 5 and 10.
- Scored runs need team agreement, `--live --i-mean-it` and both prompts.

## 7. Open questions

1. Is the simulated pillar tapered or vertical, and which radial feature is the top edge? The tilt test settles it. This is the dominant risk.
2. What are the true D and D/p across seeds? Is 0.14–0.35 µm right [G]?
3. Which hv wins the folded-contrast test? Does the schema allow 2.0 kV, and does `spot` change the probe size usefully?
4. What is `mag_max`? The full path needs 28 900. The reduced path is defined but its bias is only synthetic-tested.
5. What is the blur-per-defocus coefficient (0.01 [G])? Is the mid-rung residual really ±5–10 µm, so that ±24 µm extension reach is enough?
6. How do `stigX` and `stigY` map onto the blur-ellipse axes? Only `stigY` was ever corrected live [P].
7. Is centring L1 on `wd` valid? There is one data point [P]. Here start focus − wd = 0.445 mm.
8. What is the per-frame overhead, and is a multi-control `set` one write?
9. How does brightness/contrast respond at the chosen hv, for clipping control?
10. How accurate are 30 µm relative stage moves? Is the field flat enough that focus holds between S, A and B?
11. Is the scored test field also a square beside the lens, free of burn marks? Thresholds come from dev seeds only.
12. **Review points.** All five are accepted.
    - Point 1 depends on the lens-period draft's note 2, which I have not seen. The shared constants above are this draft's proposal and are reconciled at merge.
    - On point 4, the 5 µm floor in the review would give 28.7 px for a 0.14 µm pillar, just under the 30 px gate. I therefore set the floor at 4.4 µm (mag 28 900) and check the schema against that value.
