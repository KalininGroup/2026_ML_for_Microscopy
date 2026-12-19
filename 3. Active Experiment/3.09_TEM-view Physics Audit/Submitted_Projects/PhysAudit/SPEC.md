# Scientific Specification — Challenge 3.9: Literature-Grounded TEM-view Physics Audit

- **Challenge ID & Title:** 3.9 — TEM-view Physics Audit (`Advanced-EM/TEM-view-hackathon-2026`, Challenge 4)
- **Pinned Simulator Commit:** `TEMVIEW_COMMIT=54f8bba11a448ea0872020695580ede2923d27b8` (`data/vendor/TEM-view`)
- **Sponsor Tracks Targeted:**
  1. **Overall Jury / TEM-view Impact:** Reproducible physical defects in `TEM-view` (`REPORT_TEMPLATE.md` + `abTEM`/analytical ground truth + verified root-cause fixes) + reusable `physaudit` instrument-validation framework.
  2. **Anthropic:** Autonomous Claude scientific researcher formulating falsifiable hypotheses from literature, driving `TEM-view` via MCP tools, diagnosing anomalies statistically, and writing reproducible proofs.
  3. **Valency MCP:** Literature retrieval is the **causal hypothesis generator** — every audit test requires a Valency-cited equation/scaling law and pre-registered prediction *before* acquiring data (`provenance/provenance.jsonl`).
- **Two-Stage Scientific Integrity Protocol (Strict Anti-Leak):**
  - **Stage A (Discovery & Audit Engine):** Strictly **black-box** with respect to `data/vendor/TEM-view/js/` (and `tools/temview-py` internal sim formulas). Discovery uses ONLY public `temview_kit` APIs (`set`, `set_profile`, `use_preset`, `aberrations`, `acquire`, `analyze`, `abtem_request`, `fit_ctf_image`, `profile`, `profile_fields`, `state`, `info`, `step`), independent `temview_abtem` multislice runs, and peer-reviewed equations from **Valency MCP**.
  - **Stage B (Root-Cause Localization):** Only *after* a black-box finding is statistically confirmed, calibrated for Nyquist/discretization controls, and logged with a standalone reproduction script may Stage B inspect `TEM-view/js/*.js` to draft the optional `## Suggested fix`.
- **Target Instrument Domains & Observables (Physical Units Required):**
  1. **Optics & Coherence:** CTF Thon-ring zeros $k_n$ ($\text{Å}^{-1}$), Scherzer defocus ($nm$), partial temporal envelope damping / focal spread $\Delta$ vs $C_c, \Delta E, \Delta V/V, \Delta I/I$, spatial coherence ($\alpha$).
  2. **Image Contrast & Diffraction:** HAADF intensity scaling vs atomic number $Z^\alpha$, dynamical vs kinematical Bragg spot ratios vs thickness ($nm$) and temperature (Debye-Waller), Friedel symmetry.
  3. **Probe & Ronchigram:** Aberration-corrected vs uncorrected flat-phase angular radius ($mrad$), probe FWHM ($\text{Å}$) vs convergence semi-angle $\alpha$.
  4. **Detectors & Dose:** Shot-noise variance-to-mean / SNR vs $\sqrt{\text{dose}}$ ($e^-/\text{Å}^2$), MTF/DQE behavior, beam damage vs cumulative dose.
  5. **Spectroscopy & Auxiliary Modes:** EELS plural-scattering Poisson ratio $P_n/P_0$ vs $t/\lambda$, EDS peak ratios/FWHM ($eV$), Lorentz/holography/knob-vs-state calibration consistency.
- **Baselines & Ablation (`make eval`):**
  - Compare **Valency-Grounded Hypothesis Planner** vs **Un-grounded / Blind Sweeper** on physical hypothesis validity, false-positive suppression (discretization/convention traps), and reproducible defect yield.
- **Success Criterion & Tolerance:** Every reported finding must include: (1) a minimal standalone `temview_kit` repro script, (2) quantitative comparison vs literature equation and/or converged `abTEM` in exact physical units, (3) Nyquist/grid-resolution sanity check ruling out sampling artifacts, and (4) documented severity/operator impact.
