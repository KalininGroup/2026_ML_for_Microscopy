# Submission slides: bullet points

The rendered deck is `deliverables/Find_It_Measure_It_Slides.pdf` / `.pptx` (6 slides, 16:9), built by
`scripts/05_make_slides.py` from the same content. Preview PNGs are in `deliverables/preview/`.

## 1 · Problem: "Find it, measure it"
- **The gap:** a FusionScope-type instrument puts SE, 4-quadrant BSD, EDS and AFM/FIRE on one stage, but an operator
  still decides by eye where to spend slow, high-resolution measurements.
- **The ambiguity:** a bright or dark BSD region can be relief or composition. High/low-Z boundaries create quadrant
  asymmetry that looks like slope.
- **The registration problem:** channels arrive in different frames and pixel sizes, and stage coordinates can be
  ~10 µm off (brass AFM nominal error: 10.0 µm).
- **The goal:** an agent that registers everything, separates topography from composition with stated uncertainty,
  and proposes the next measurement (where, which modality, what field of view, why).
- **Data:** three samples (Cu-Zn brass, PS/LDPE polymer, Nb3Sn wire), open-format exports only.
- **Visual:** `outputs/figures/brass_1_registered_panel.png`

## 2 · Correlative engine (deterministic, no LLM)
- **Shared coordinates:** JSON sidecars give per-channel world-µm frames. Masked FFT cross-correlation refines them
  (sub-pixel, scale sweep, tile-based σ).
- **Acceptance:** all four gates must pass (z ≥ 6, coarse NCC ≥ 0.12, peak ratio ≥ 1.05, method agreement).
  Otherwise the nominal frame is kept with σ = 10 µm instead of a wrong alignment.
- **Registration results:**
  - Brass AFM→SEM: z = 20.8, σ = 0.10 µm, within 2.4 µm of the provided anchor.
  - Wire EDS→SE: z = 31.8.
  - Wire AFM20→SE: z = 11.3, σ = 0.11 µm, despite a 19 µm stage offset.
- **BSD topography:** quadrant asymmetry → slopes (physics model plus ridge, spatial-block CV) → integrated height.
- **Brass result:** R² = 0.90 vs AFM, RMSE 11.9 nm ≈ the AFM trace/retrace noise (10.9 nm), correct height scale
  (instrument shape-from-shading 0.71).
- **Composition:** BSD sum minus its topography-predictable part, using isotropic and anisotropic quadrant features,
  cross-checked against EDS. Per-pixel attribution: composition / topography / mixed.
- **Leakage audit (brass):** |composition|↔slope correlation is 0.53 overall but 0.19 in the matrix. The pit walls
  carry the rest.
- **Output:** candidate ROIs carrying uncertainty components (registration, coverage, attribution, EDS counting,
  BSD–AFM discrepancy). Priority = interest × uncertainty.
- **Visual:** `outputs/figures/brass_2_bsd_vs_afm_residual.png`

## 3 · Claude agent loop (Anthropic Messages API)
- **Five tools:** list channels → survey composite (image) → BSD-vs-AFM residuals plus uncertainty map → high-res ROI
  crops with spectra (≥ 2) → validated, ranked measurement plan.
- **Closed loop enforced in code:** the plan tool rejects plans until residuals and crops are done. It also checks
  coordinates and fields, the field of view per modality, and that evidence names resolve to real channels (after
  normalisation). It warns when a box hangs off its field.
- **API settings:** Opus 5.5 (Sonnet 5.5 for quick tests); adaptive thinking; strict tool schemas; streaming; prompt
  caching on tools, system prompt and rolling history (> 99.9 % of input tokens cached); server-side refusal fallback.
- **Brass:** targeted the pit, where BSD misreads relief by up to +99 nm, then the BSD-dark pit floor and a +60 nm
  protrusion invisible to BSD and EDS.
- **Polymer:** FIRE where BSD topography fails (broad-field RMSE 4.2× the noise floor) and on particles outside the
  AFM footprint.
- **Nb3Sn:** a full 60 µm AFM re-scan to recalibrate the unregistrable AFM60; EDS inside the registered AFM20; the
  Ta-rich pits.
- **Cost:** $0.52–0.62 per sample on Opus, 6–8 turns, about 2–3 min. The Sonnet 5.5 smoke test ($0.23) found the
  same top targets.
- **Visual:** `outputs/figures/*_3_agent_boxes.png`

## 4 · Task 3: natural-language steering (`--query`)
- **Mechanism:** `--query "<request>"` appends an operator request. The agent must restate it as measurable criteria
  from engine channels, then rank and justify proposals against them. The CLI refuses `--query` with `--blind`.
- **Demo (brass, Opus 5.5, 7 turns, $0.58, 0 validator warnings):** "Find Cu-rich regions with notable surface
  relief and recommend where to measure roughness".
- **Criteria it stated:** Cu-rich means Zn-rich mask ≈ 0 or Zn fraction ≲ 0.34 with Cu z > 0; relief means more
  than 21.7 nm (2× AFM noise).
- **Checked against the EDS phase map (the field is 49 % Zn-rich):**
  - rank 1, the pit: 0.20 Zn-rich;
  - rank 2, the +59.5 nm bump at 6 nm AFM: 0.01;
  - rank 3, a strip deliberately straddling both phases for roughness: 0.45;
  - rank 4, ROI 5 EDS: 0.19.
- **What changed vs the default plan:** the same anomalies, treated differently. ROI 9 went from FIRE to 6 nm AFM
  (rank 3 → 2), the pit-floor EDS was dropped, and a phase-resolved roughness strip was added.
- **Honest limit:** Cu vs Zn Rq is 13.1 vs 9.9 nm, below the 10.9 nm noise floor, so the existing AFM cannot answer
  it.
- **Visual:** `outputs/figures/brass_5_task3_query.png`

## 5 · Quantitative results
- **Topography:** brass R² 0.90 (RMSE 11.9 nm); polymer R² 0.46 (low-Z, weak quadrant contrast); wire has no BSD
  quadrants.
- **Brass composition:** after topography correction, BSD does not see the α/β phases (r = 0.02 with EDS Zn
  fraction). The agent sends FIRE/EDS there instead of BSD.
- **Blind Find It setup (Nb3Sn):** the 20 µm AFM is hidden, and the GT is its registered frame (σ = 0.11 µm).
- **Overlap with the operator's site:** agent mean IoU 0.05 over 2 leak-free runs, against 0.16 for a random box.
  Engine-only 0.01, SE-variance 0.17.
- **Why it misses:** the operator scanned a clean interior bundle (defect enrichment 0.90, 34th percentile). Agent
  and engine consistently choose the anomalous Ta-spot / crack cluster (run-to-run centre spread 2.7 µm).
- **Read honestly:** representative-area intent and anomaly-seeking intent disagree. Defect capture is flat
  (0.10–0.12) in this homogeneous field, so a fair benchmark needs an independently measured target.
- **Disclosure:** the first blind run leaked that an AFM20 exists (no coordinates) through a field note. It is now
  excluded, and leak checks are case-insensitive.
- **Visual:** `outputs/figures/nb3sn_wire_4_blind_find_it.png` plus the README tables.

## 6 · Failure modes and next steps
- **Scan drift and scale:** a translation-plus-scale model can't register the wire AFM60 (1.5–2× feature-scale
  mismatch). It is kept at nominal σ = 10 µm and propagated into every plan. Stage offsets reach 19 µm (AFM20), so
  search windows must stay wide.
- **BSD shadowing:** steep pit walls (≈370 nm, 35° tip) mix shadowing, tip convolution and Z asymmetry. They are
  labelled "mixed", not over-interpreted.
- **Unaligned edges:** BSD-only regions outside the AFM footprint get predicted uncertainty only. Resampled field
  edges have partial coverage.
- **Weak signals:** polymer EDS is unregistrable; stored wire and polymer EDS maps are normalised intensities, not
  counts.
- **Next:** drift and affine registration; a benchmark with an independent defect ground truth; let the agent trigger
  live acquisitions through the instrument API and re-plan on the new data.
