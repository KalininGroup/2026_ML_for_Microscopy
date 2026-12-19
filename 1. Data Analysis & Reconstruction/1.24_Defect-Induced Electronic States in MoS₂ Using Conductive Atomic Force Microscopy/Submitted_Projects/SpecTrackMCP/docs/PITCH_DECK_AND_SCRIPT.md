# SpectroTrack-MCP — 3-Minute Hackathon Pitch Deck & Script (Challenge 1.24)

**Target Prizes:**
- **Oxford Instruments – Asylum Research (\$4,000):** *Best AFM/SPM Project*
- **Valency (\$1,500):** *Best Use of Valency MCP*
- **Theia Scientific (\$1,000):** *Outstanding Application of AI to Microscopy*

---

## Slide 1 (0:00–0:30) — The Problem & Why Naive cAFM Pipelines Fail
- **Visual:** `outputs/animations/drift_before_after_DS1.gif` (left: raw drifting/striped Asylum `.ibw`; right: aligned/destriped with live defect rings & reliability traffic lights).
- **Script:**
  > "Atomic defects in 2D semiconductors like $\text{MoS}_2$ create localized mid-gap electronic states that govern next-gen nanoelectronics. Mapping them with Conductive AFM requires 80+ bias-sweep scans—but in real Asylum Research `.ibw` data, samples drift, fast-scan tip resistance creates heavy horizontal stripes, exfoliated $\text{MoS}_2$ is atomically flat (~15 pm `ZSensor` noise), and defects vanish completely inside the bandgap. We built **SpectroTrack-MCP**: a zero-prior, end-to-end AI framework that turns raw `.ibw` sweeps into drift-corrected spectroscopy, autonomous digital-twin control, and live literature-cited defect identification."

---

## Slide 2 (0:30–1:10) — Multi-Channel Physics & Real Experimental Results (327 `.ibw` Scans)
- **Visual:** `outputs/real_run/Dataset 1/fig2_defect_discovery_tracking.png` + `outputs/real_run/Dataset 3/fig3_D1_spectroscopy_midgap.png`.
- **Key Numbers to Highlight:**
  - **78× drift improvement** over Current-Only (`0.35 px` vs `27.5 px` RMSE on synthetic GT; `0.03 px` Trace–Retrace accuracy).
  - **Exact 6 / 6 real defect tracks** discovered blindly across all 4 UC Merced datasets (`86 nm` DS1–2 & `10 nm` DS3–4, **0 false positives**), with **0.72 px** DS1↔DS2 cross-sweep alignment (`PSR = 11.52`).
  - **Real physics uncovered:** Topographically flat (`11–15 pm`) defects produce **2.5–3.5 nm electronic depletion halos**, a reproducible **+0.20 V forward/reverse sweep hysteresis shift**, and a sub-nA negative-bias in-gap feature at **−0.30 V to −0.52 V**.
  - **Generalizability:** Zero hardcoded voltages or bandgaps—verified out-of-the-box on a synthetic p-type **$\text{WSe}_2$** transfer benchmark (**1.00 F1**, **15 mV** mid-gap accuracy).

---

## Slide 3 (1:10–1:50) — Official `pycroscopy/DTMicroscope` Digital Twin: Stress Test + 3× Faster Active Agent
- **Visual:** `outputs/digital_twin/fig5_dt_stress_test_dataset1.png` + `outputs/animations/active_agent_sweep_DS3.gif`.
- **Key Numbers to Highlight:**
  - Mounted real `.ibw` data directly into the official **`pycroscopy/DTMicroscope` `AFM_Microscope`** digital twin.
  - **Option A (Stress Test):** Quantified robustness across 8 official `real_tip`, `tip_doubling`, and `real_PID` regimes—`1.00 F1` / `0.989` $I$–$V$ corr under blunt/double tips, identified PI parachuting as the sharp failure boundary, and added an automatic **`PID_FEEDBACK_LAG_WARNING`** detector.
  - **Option B (Autonomous Active Bias-Sweep Agent):** Starting from just 4 blind anchors, our `asinh`-scaled GP-uncertainty agent steers `DTMicroscope` using only **12 of 41 biases (71% scan time saved, ~16 min saved/sweep!)** while achieving **100% mid-gap recall** on BOTH `Dataset 1` and `Dataset 3` and **0.9992 $I$–$V$ / 0.9972 $dI/dV$ correlation** on `Dataset 3`—cutting RMSE nearly **2×** below uniform and random grids.

---

## Slide 4 (1:50–2:35) — Live 6-Tool Valency MCP + Closed-Loop Physics Verification
- **Visual:** `outputs/real_run/fig8_valency_halo_hypothesis_test.png` + `outputs/real_run/valency_mcp/valency_attribution_report.md` + `references.bib`.
- **Script:**
  > "Rather than bolting on a chatbot, we authenticated live via OAuth 2.1 to **Valency MCP (`https://labs.valency.io/mcp`)** and chained **6 live tools**: `semantic_search_papers`, `get_paper_by_id`, `find_similar_papers`, `get_citing_papers`, `export_papers_bibtex`, and `get_keyword_trends`. From our blindly extracted observables alone, Valency MCP autonomously retrieved the exact ambient $\text{MoS}_2$ defect spectroscopy literature (`10.1021/acsomega.6c07020` / `arXiv:2604.23391`) and *Defects, band bending and ionization rings in MoS₂* (`10.1088/1361-648X/ac4f1d`). We then closed the scientific loop by quantitatively testing that paper's 2D band-bending screening prediction directly on our real scans—measuring effective screening lengths $\lambda_{\text{scr}}$ and bias-dependent halo radii $r_{\text{elec}}(V)$!"

---

## Slide 5 (2:35–3:00) — Interactive Demo, Reproducibility & Takeaways
- **Live Demo:** Open `outputs/SpectroTrack_Interactive_Explorer.html` in browser—drag the −2 V ↔ +2 V bias slider, scrub the autonomous `DTMicroscope` agent steps, and click live Valency MCP DOI links.
- **Reproducibility:** Full modular Python package (`src/spectrotrack/`), **5/5 passing `pytest` tests**, 13 documented engineering cycles (`docs/CYCLE_LOG.md`), verbatim Valency audit trail (`valency_audit_trail.json`), and exported `references.bib`.
