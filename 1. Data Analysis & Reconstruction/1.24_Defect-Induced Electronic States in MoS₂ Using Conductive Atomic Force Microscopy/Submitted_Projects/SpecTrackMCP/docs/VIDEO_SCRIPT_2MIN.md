# SpectroTrack-MCP — 2-Minute Hackathon Video Script (Challenge 1.24)

> **Target Length:** ~1:55–2:00 (~295 words at natural 150 wpm speaking pace)  
> **Recording Tip:** Keep `outputs/SpectroTrack_Interactive_Explorer.html` open in your browser plus `outputs/animations/drift_before_after_DS1.gif` and `outputs/real_run/fig8_valency_halo_hypothesis_test.png` ready to switch between tabs cleanly.

---

### [0:00 – 0:20] Hook & Real-World Problem
**Screen Cue:** Show `outputs/animations/drift_before_after_DS1.gif` (raw drifting/striped left vs. aligned/destriped right).  
**Narration (~50 words):**
> "Hi! We tackled Challenge 1.24: automatically finding and characterizing atomic defects in 2D $\text{MoS}_2$ from Conductive AFM bias sweeps. Real Asylum Research `.ibw` scans suffer from thermal drift, heavy horizontal tip-resistance stripes, atomically flat topography, and blind voltage ranges where defects vanish inside the bandgap. We built **SpectroTrack-MCP** to automate the entire scientific workflow with zero prior knowledge."

---

### [0:20 – 0:50] Real-Data Pipeline & Physics Results (327 `.ibw` Scans)
**Screen Cue:** Switch to **Tab 1** of `SpectroTrack_Interactive_Explorer.html`; click **▶ Play Sweep** (or drag the −2 V ↔ +2 V slider) so judges see the live reliability traffic lights and synchronized $I$–$V$ cursor, then flash `outputs/real_run/Dataset 3/fig3_D1_spectroscopy_midgap.png`.  
**Narration (~75 words):**
> "First, our self-adaptive multi-channel pose-graph erases stripe noise and tracks drift smoothly right through blind bandgap voltages—achieving **78× lower drift error** than current-only alignment on synthetic ground truth, and transferring cleanly to p-type $\text{WSe}_2$ with **15 millivolt** mid-gap accuracy. Across all **327 real UC Merced `.ibw` scans**, it blindly discovered all **6 out of 6 defect tracks** with zero false positives, flagged blind voltage windows automatically, and revealed topographically flat defects with 2.5-to-3.5-nanometer depletion halos and a reproducible **+0.20 volt** sweep-hysteresis shift."

---

### [0:50 – 1:25] Official `DTMicroscope` Digital Twin (Stress Test + 80% Faster Active Agent)
**Screen Cue:** Switch to **Tab 2** of `SpectroTrack_Interactive_Explorer.html`; show the slowed-down `active_agent_sweep_DS3.gif` (steps 4 → 12), drag the budget slider to `12 / 41`, and scroll briefly to `fig5_dt_stress_test_dataset1.png`.  
**Narration (~80 words):**
> "Next, we mounted the real `.ibw` data inside the official **`pycroscopy/DTMicroscope`** AFM digital twin. We stress-tested our pipeline across 8 blunt-tip, double-tip, and PI feedback-lag regimes—adding an automatic **`PID_FEEDBACK_LAG_WARNING`** when parachuting corrupts dark defects. Then we built an autonomous GP-uncertainty active bias-sweep agent. Starting from just 4 blind anchor voltages, it chooses only **12 of 41 biases**—saving **71% bias time**, and **80.2% total microscope time** with ROI scanning—while achieving **100% mid-gap recall** on both Dataset 1 and Dataset 3 and **0.999 $I$–$V$ correlation**."

---

### [1:25 – 1:55] Live 6-Tool Valency MCP + Closed-Loop Physics Verification & Wrap-Up
**Screen Cue:** Switch to **Tab 3** of `SpectroTrack_Interactive_Explorer.html`; show `fig8_valency_halo_hypothesis_test.png`, the live Valency MCP attributed defect cards, and the exported `references.bib`.  
**Narration (~85 words):**
> "Finally, we connected live via OAuth 2.1 to **Valency MCP**, chaining **6 live tools**—semantic search, paper enrichment, citation-graph expansion, keyword trends, and automated BibTeX export. From our blind observables alone, Valency MCP autonomously retrieved the exact ambient $\text{MoS}_2$ defect spectroscopy and band-bending papers (`10.1021/acsomega.6c07020` and `10.1088/1361-648X/ac4f1d`). We closed the loop by testing that band-bending model directly on our real scans, confirming 2D screening lengths of 3.8 to 5.6 nanometers and monotonic bias-induced halo contraction. All code, tests, and this interactive explorer are publicly available in our repository. Thank you!"
