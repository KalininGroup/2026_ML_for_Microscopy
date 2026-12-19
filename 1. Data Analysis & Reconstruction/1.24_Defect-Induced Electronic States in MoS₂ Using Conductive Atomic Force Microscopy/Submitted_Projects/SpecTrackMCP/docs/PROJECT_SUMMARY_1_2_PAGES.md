# SpectroTrack-MCP: Physics-Aware AI, Digital-Twin Active Control, and Live Valency MCP Attribution for Defect-Induced Electronic States in MoS₂

**Microscopy Hackathon 3 — Challenge 1.24 (UC Merced)**  
**Code & Artifacts:** `README.md`, `src/spectrotrack/`, `outputs/SpectroTrack_Interactive_Explorer.html`, `outputs/SpectroTrack_MCP_Report.html`

---

## 1. Problem Statement & Real-Data Physical Challenges
Atomic-scale defects in 2D semiconductors such as exfoliated $\text{MoS}_2$ introduce localized in-gap electronic states that govern carrier transport, Schottky barriers, and device reliability. Conductive Atomic Force Microscopy (cAFM) maps these states across bias sweeps (−2.0 V to +2.0 V in 0.1 V steps, 2 repeat scans/bias), but real Asylum Research Cypher `.ibw` datasets (327 scans across Datasets 1–4: 86 × 86 nm² and 10 × 10 nm² paired forward/reverse sweeps) pose five severe obstacles to automated analysis:
1. **Atomically flat topography:** Exfoliated $\text{MoS}_2$ shows `ZSensor` RMS ≈ 15 pm (Trace–Retrace correlation $\rho_{\text{TR}} \approx 0.02$), so naive topography-heavy alignment injects noise jitter.
2. **Vanishing contrast inside the bandgap:** Near 0 V, tunneling current drops into the pA noise floor and defects disappear completely, causing single-channel Current-only alignment to diverge.
3. **Fast-scan horizontal stripes & ±20 nA saturation:** Line-to-line tip-contact-resistance fluctuations create heavy horizontal stripes, while high biases can clip at the `OrcaGain` ±20 nA amplifier rail.
4. **8.6× scale & drift variation:** Wide-field 86 nm scans contain two compact defects, whereas zoomed 10 nm scans contain a single ~5 nm defect filling ~45% of the field of view and drifting near the scan edge.
5. **Scientific attribution gap:** Unsupervised clustering alone cannot identify which physical atomic defect species caused an observed spectroscopic signature or audit tip-induced band bending (TIBB) effects.

---

## 2. Methodology: End-to-End Architecture (`SpectroTrack-MCP`)
We built a zero-prior, material-agnostic Python framework (`src/spectrotrack/`) uniting four integrated pillars:

- **Pillar 1 — Multi-Channel Physics Preprocessing & Self-Adaptive Drift Pose-Graph (`io_ibw.py`, `preprocess.py`, `drift.py`):** Parses native Asylum Research `.ibw` 8-channel waves (`Height`, `Deflection`, `ZSensor`, `Current` × `Trace`/`Retrace`, extracting `SurfaceVoltage` and nm scaling), applies vectorized masked plane/line leveling and horizontal row-destriping, aligns Trace↔Retrace per scan, and solves a Huber-IRLS global pose-graph with cached `rfft2` + 3×3 parabolic subpixel peak fitting. Channel weights adapt automatically to `topo_informativeness` ($\rho_{\text{TR}}$) with blind-span velocity damping, plus electronic-salience cross-sweep registration (DS1↔DS2, DS3↔DS4).
- **Pillar 2 — Blind Multi-Scale Discovery, Uncertainty-Aware GP Spectroscopy & Mid-Gap Detection (`detect_track.py`, `spectroscopy.py`, `midgap.py`, `classify.py`):** Uses sign-consistent repeat-scan coherence (`min(|Z_1|, |Z_2|)`) to eliminate single-scan tip glitches, compressed multi-scale LoG + watershed segmentation (adapting automatically from 86 nm to 10 nm), and explicit per-bias reliability flagging (`RELIABLE`, `WEAK_SIGNAL`, `INDISTINGUISHABLE_BLIND`, `SATURATED_CLIPPED`, `UNRELIABLE_ARTIFACT`). Fits heteroscedastic Gaussian Processes (GPs) to row-matched defect vs. local annular background currents to extract exact analytical $dI/dV \pm \sigma$ and broadened Feenstra normalized conductance. Empirical background band edges $(V_{\text{VBM}}, V_{\text{CBM}})$ are estimated directly from pristine pixels (zero hardcoded bandgaps), enabling dual-polarity sub-nA mid-gap detection and sweep-invariant multimodal clustering in relative gap coordinates $u = (V - V_{\text{VBM}})/(V_{\text{CBM}} - V_{\text{VBM}})$.
- **Pillar 3 — Official `pycroscopy/DTMicroscope` Digital Twin Stress Test & Autonomous Active Bias-Sweep Agent (`dt_twin.py`, `active_sweep.py`):** Mounts real `.ibw` sweeps inside the hackathon's official `AFM_Microscope` twin (`sidpy`/`SciFiReaders`). **(A) Stress Test:** Evaluates robustness across 8 official `real_tip`, `tip_doubling`, and `real_PID` regimes and adds an automated **`PID_FEEDBACK_LAG_WARNING`** detector based on directional Trace–Retrace asymmetry. **(B) Autonomous Active Agent:** Starting from 4 blind anchor biases (`-2, 0, +1, +2 V`), an `asinh`-scaled in-gap GP-uncertainty acquisition function steers `DTMicroscope` with uncertainty-driven early stopping and ROI-restricted scanning.
- **Pillar 4 — Live 6-Tool Valency MCP Literature Attribution & Closed-Loop Physics Verification (`valency_agent.py`, `run_halo_physics_test.py`):** Authenticates via OAuth 2.1 to `https://labs.valency.io/mcp` and chains 6 live tools (`semantic_search_papers`, `get_paper_by_id`, `find_similar_papers`, `get_citing_papers`, `export_papers_bibtex`, `get_keyword_trends`), outputting defect-specific evidence scores, TIBB lever-arm audits, a verbatim audit trail (`valency_audit_trail.json`), and `references.bib`. We then quantitatively test Valency's retrieved band-bending screening prediction directly on the real scans.

---

## 3. Quantitative Results & Scientific Discoveries

| Benchmark / Experiment | Key Quantitative Outcome |
| :--- | :--- |
| **Synthetic Ground Truth ($\text{MoS}_2$, 85 nm)** | **78.0× drift improvement** (`0.353 px` Multi-Channel Pose-Graph vs `27.51 px` Current-Only); `0.033 px` T/R error; **1.00 Precision / 1.00 Recall / 1.00 F1** (0 glitch FPs); **15.0 mV** mid-gap peak error. |
| **Transferability Test ($\text{WSe}_2$, p-type, 20 nm)** | Zero code changes: **60.9× drift improvement** (`0.614 px` vs `37.36 px`), **1.00 F1**, **15.0 mV** mid-gap peak error. |
| **Real Datasets 1–4 (327 `.ibw` scans)** | **Exact 6 / 6 defect tracks** discovered blindly (DS1: 2, DS2: 2, DS3: 1, DS4: 1; 0 FPs); **0.72 px** DS1↔DS2 cross-sweep alignment (`PSR = 11.52`); full 327-scan pipeline runs in **112.5 s** (`5/5 pytest` pass in `18.5 s`). |
| **Real $\text{MoS}_2$ Physics Uncovered** | Topographically flat (`11–15 pm`) defects form **2.5–3.5 nm current-depletion halos**, a reproducible **+0.20 V forward/reverse sweep hysteresis shift** (hysteresis index `1.11` in DS1↔DS2, `0.45` in DS3↔DS4), and a reproducible sub-nA negative-bias anomaly at **−0.30 V to −0.52 V**. |
| **`DTMicroscope` Stress Test (Option A)** | **1.00 F1** & **`0.989` $I$–$V$ corr** across all 5 blunt-tip & double-tip severities; identified `real_PID` parachuting (`F1 = 0.0`) as the sharp failure boundary, now caught automatically by `PID_FEEDBACK_LAG_WARNING`. |
| **`DTMicroscope` Active Agent (Option B)** | At **12 / 41 biases** (**71% bias-only / 80.2% joint ROI+bias time saved** on `Dataset 1`, ~4.4 min vs 22 min full sweep): **100% mid-gap recall** on BOTH `Dataset 1` (`I–V corr 0.980`, `excess dI/dV corr 0.762`) and `Dataset 3` (`I–V corr 0.9989`, `excess dI/dV corr 0.968`, `RMSE = 0.0217 nA` — nearly 2× lower error than uniform/random); auto early-stopping at `K = 11` (DS3) and `K = 12` (DS1). |
| **Live 6-Tool Valency MCP + Halo Test** | 10/10 live queries retrieved 60 papers + 10 citation-graph neighbors + verified `references.bib`, autonomously surfacing *Electronic Spectroscopy of Atomic Defects in $\text{MoS}_2$ under Ambient Conditions* (`10.1021/acsomega.6c07020`) and *Defects, band bending and ionization rings in $\text{MoS}_2$* (`10.1088/1361-648X/ac4f1d`). Closed-loop test on real scans measured 2D screening lengths **$\lambda_{\text{scr}} = 3.76 \pm 0.47\text{ nm}$** (`DS1:D1`) and **$5.63 \pm 0.61\text{ nm}$** (`DS1:D2`) with monotonic bias-induced halo contraction **$dr_{\text{elec}}/dV = -0.25$ to $-0.82\text{ nm/V}$** (`r = -0.868` on `DS3:D1`). |

---

## 4. Limitations, Reproducibility & Deliverables
- **Limitations:** Apparent cAFM bias peaks include tip-induced band bending (lever-arm $\alpha \in [0.3, 0.8]$), so exact intrinsic defect energy calibration requires complementary STS or calibrated tip work-function modeling; severe PI parachuting degrades dark-contrast defects and must be mitigated via feedback tuning when flagged.
- **Reproducibility:** All 14 engineering cycles are logged in `docs/CYCLE_LOG.md`; the code runs end-to-end via `scripts/run_pipeline.py`, `scripts/run_benchmarks.py`, `scripts/run_digital_twin_experiments.py`, and `pytest tests/ -v`. Interactive judge exploration is packaged in the self-contained 5.2 MB browser app `outputs/SpectroTrack_Interactive_Explorer.html`.
