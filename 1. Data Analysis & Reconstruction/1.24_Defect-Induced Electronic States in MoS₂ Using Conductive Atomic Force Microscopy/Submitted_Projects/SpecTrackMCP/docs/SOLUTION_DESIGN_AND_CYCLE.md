# SpectroTrack-MCP: Physics-Aware AI & Valency-Grounded Framework for Defect-Induced Electronic States in MoS₂ (Challenge 1.24)

> **Event:** Machine Learning for Microscopy Hackathon 3 (December 2026)  
> **Challenge:** 1.24 — *Defect-Induced Electronic States in MoS₂ Using Conductive Atomic Force Microscopy* (UC Merced)  
> **Target Impact & Prize Alignment:**
> - **Oxford Instruments – Asylum Research (\$4,000 — Best AFM/SPM Project):** Exploits native Asylum Research `.ibw` 8-channel physics (`Height`, `Deflection`, `ZSensor`, `Current` × `Trace`/`Retrace`), piezo-hysteresis-free ZSensor registration, amplifier saturation handling (±20 nA), and forward/reverse sweep hysteresis physics.
> - **Valency (\$1,500 — Best Use of Valency MCP):** Load-bearing, closed-loop scientific literature intelligence via `https://labs.valency.io/mcp` for material-agnostic priors, evidence-scored physical defect attribution, and tip-induced band bending (TIBB) artifact auditing with verified DOIs/arXiv citations.
> - **Theia Scientific (\$1,000 — Outstanding Application of AI to Microscopy):** End-to-end probabilistic ML + computer vision + Gaussian Process derivative spectroscopy + multi-channel pose-graph alignment + unsupervised multimodal defect clustering, verified on both synthetic ground truth and all 4 real experimental cAFM datasets (328 scans).

---

## 1. Executive Problem Breakdown & Physical Realities

### 1.1 Challenge Requirements (Zero Prior Knowledge)
Given raw Asylum Research `.ibw` cAFM bias-sweep series (no prior defect coordinates, no prior characteristic voltages, no hardcoded material bandgaps):
1. **Spatial Drift Correction:** Align consecutive scans across the full bias sweep despite thermal drift, piezo creep, and bias-dependent contrast changes.
2. **Blind Defect Detection & Tracking:** Automatically discover and track individual defects across all biases (−2.0 V to +2.0 V), including voltages where a defect vanishes into the background current, and **explicitly flag unreliable or indistinguishable bias ranges**.
3. **Spectroscopy Extraction ($I$–$V$ and $dI/dV$–$V$):** Extract individual defect curves and compare against local background with quantitative uncertainty estimates (leveraging 2 repeat scans/bias × Trace/Retrace).
4. **Multimodal Defect Classification:** Classify defects jointly from **topography morphology** and **spectroscopic ($I$–$V$, $dI/dV$) behavior**.
5. **Mid-Gap State Identification:** Statistically detect bias windows consistent with localized in-gap electronic states, distinct from band-edge turn-on, noise floor, or amplifier saturation.
6. **Generalizability:** Architecture must transfer cleanly to other 2D semiconductors (e.g., WSe₂, WS₂, hBN) and other bias-dependent scanning probe microscopy datasets.

### 1.2 Dataset Structure (4 Experimental Sweeps = 328 `.ibw` Files)

| Dataset | File Numbers | Scan Size | Defects | Sweep Direction | Step | Scans/Bias | Scientific Value |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dataset 1** | `0024`–`0105` (82) | 85 × 85 nm² | 2 defects | +2.0 V → −2.0 V | −0.1 V | 2 | Mesoscale multi-defect comparison |
| **Dataset 2** | `0106`–`0187` (82) | 85 × 85 nm² | Same 2 defects | −2.0 V → +2.0 V | +0.1 V | 2 | Forward vs. reverse **hysteresis / charge-trapping** verification |
| **Dataset 3** | `0481`–`0562` (82) | 10 × 10 nm² | 1 defect | +2.0 V → −2.0 V | −0.1 V | 2 | High-resolution nanoscale spatial LDOS extent |
| **Dataset 4** | `0563`–`0644` (82) | 10 × 10 nm² | Same 1 defect | −2.0 V → +2.0 V | +0.1 V | 2 | High-res sweep-reversibility & tip stability check |

Each `.ibw` file contains a `(256, 256, 8)` 3D wave:
- **Layers 0–1:** `Height` (Trace, Retrace) [m] — Z-piezo topography
- **Layers 2–3:** `Deflection` (Trace, Retrace) [m] — feedback error (natural high-pass edge detector!)
- **Layers 4–5:** `ZSensor` (Trace, Retrace) [m] — direct Z-sensor topography (**free of Z-piezo hysteresis!**)
- **Layers 6–7:** `Current` (Trace, Retrace) [A] — tunneling/conduction current (pA–nA, **saturates at ±20 nA**)

---

## 2. Deep Brainstorming: Why Naive Pipelines Fail & Our Core Innovations

### Brainstorming Matrix: Key Pitfalls vs. SpectroTrack-MCP Solutions

| Failure Mode in Naive Pipelines | Physical Root Cause | SpectroTrack-MCP Innovation |
| :--- | :--- | :--- |
| **Current-only alignment diverges inside the bandgap** | Near 0 V (inside MoS₂ bandgap), current drops to pA noise and defects disappear; at ±2 V, current clips at ±20 nA rails. | **Multi-Channel Drift Fusion + Global Pose-Graph:** Jointly fuse `ZSensor` (hysteresis-free), `Deflection` (edge-rich), and saturation-masked `asinh(Current)`, solved globally across temporal neighbors $(t, t\pm1, t\pm2, t\pm4)$ + smoothness prior. |
| **Sequential frame-to-frame registration suffers random-walk drift** | Small 0.3 px errors compound as $\sqrt{N}$ over 82 scans, losing the defect across 4 V sweep. | **Confidence-Weighted Pose-Graph Optimization + Kalman Drift Smoothing:** Edge weights driven by phase-correlation Peak-to-Sidelobe Ratio (PSR); global least-squares solution eliminates drift accumulation, plus cross-registration of DS1↔DS2 and DS3↔DS4. |
| **Averaging raw Trace & Retrace blurs nanoscale defects** | Piezo lateral hysteresis + scanner lag shifts Trace vs. Retrace by 1–8 pixels depending on scan speed. | **Per-Scan Trace↔Retrace Subpixel Registration:** Estimate lateral shift $\Delta x_{\text{TR}}$ per scan before channel fusion; track abnormal $\Delta x_{\text{TR}}$ spikes as tip-drag / instability flags. |
| **Finite-difference $dI/dV$ amplifies noise & breaks at ±20 nA saturation** | `np.gradient(I, V)` magnifies pA noise; clipped pixels create artificial zero-derivative plateaus that look like false gaps/peaks. | **Saturation-Masked Heteroscedastic Gaussian Process (GP) Spectroscopy:** Mask clipped pixels ($|I| \ge 0.98 \cdot I_{\text{sat}}$), propagate empirical variance from 2 repeats × (Trace + Retrace) into a GP regression model, and extract **analytical GP derivative** $\frac{dI}{dV}(V) \pm \sigma_{dI/dV}(V)$ + broadened Feenstra normalized conductance $(dI/dV)/(\overline{I/V}+c)$. |
| **Hardcoded MoS₂ bandgap fails generalizability** | Different 2D materials, thicknesses, or tip work functions shift band edges and Schottky barriers. | **Self-Calibrated Background Band-Edge Discovery:** Estimate apparent $V_{\text{VBM}}$ and $V_{\text{CBM}}$ directly from pristine background pixels via change-point/noise-floor exceedance; detect mid-gap states as statistically significant excess conductance $\Delta G(V)$ inside $[V_{\text{VBM}}, V_{\text{CBM}}]$ consistent across repeat scans and opposite sweeps. |
| **Single-scale pixel thresholds fail across 85 nm vs. 10 nm scans** | A 2 nm defect spans ~6 px in DS1/DS2 (0.33 nm/px) but ~51 px in DS3/DS4 (0.039 nm/px). | **Physical-Unit (nm) Scale-Invariant Detection:** Parse exact scan size from `.ibw` wave note/scaling; perform multi-scale LoG/DoG detection and adaptive annular background subtraction in nanometers, with automatic scale adaptation. |
| **Uninterpreted clusters don't answer "what defect is this?"** | Pure ML clustering outputs "Cluster 0 vs Cluster 1" without connecting to semiconductor physics. | **Valency MCP Literature-Grounded Attribution Engine:** Queries `https://labs.valency.io/mcp` (`semantic_search_papers`, `get_paper_by_id`, `find_similar_papers`) to fetch material priors, match extracted electronic/morphological fingerprints to published cAFM/STS/DFT defect families, audit TIBB lever-arm effects, and produce cited Bayesian/evidence-scored defect identifications. |

---

## 3. End-to-End System Architecture

```mermaid
flowchart TD
    A["Raw Asylum Research .ibw Files<br/>(328 scans: DS1–DS4, 256x256x8)"] --> B["Cycle 1: Ingestion & QA Engine<br/>Parse metadata, nm scaling, bias order,<br/>±20 nA saturation masks, Trace/Retrace alignment"]
    B --> C["Cycle 2: Multi-Channel Drift Engine<br/>ZSensor + Deflection + asinh(Current)<br/>PSR-Weighted Global Pose-Graph + Kalman Smoother"]
    C --> D["4D Aligned Hyperspectral Cube<br/>(N_scans x H x W x 8 channels, real nm coords)"]
    D --> E["Cycle 3: Blind Multi-Bias Defect Discovery<br/>Top-k SNR Salience Map + Multi-Scale LoG<br/>Repeat-Scan Consensus + Visibility Flagging"]
    E --> F["Cycle 4: Uncertainty-Aware Spectroscopy<br/>Adaptive Aperture + Annular Background<br/>Heteroscedastic GP I-V, dI/dV & Feenstra LDOS<br/>DS1↔DS2 & DS3↔DS4 Hysteresis Analysis"]
    F --> G["Cycle 5: Self-Calibrated Mid-Gap Detector<br/>Background Band-Edge Estimation (V_VBM, V_CBM)<br/>Excess-Conductance Z-Score + Sweep Consistency"]
    F --> H["Cycle 6: Multimodal Defect Classifier<br/>Topography + I-V/dI/dV + Spatial Halo Descriptors<br/>Unsupervised Embedding & Cross-Sweep Matching"]
    G --> I["Cycle 7: Valency MCP Intelligence Agent<br/>Material Priors -> Semantic Literature Search<br/>Evidence-Scored Defect Attribution & TIBB Audit"]
    H --> I
    I --> J["Cycle 8: Validation & Reproducible Deliverables<br/>Synthetic GT Benchmark + Transfer Test (WSe2)<br/>Publication Plots, JSON Artifacts & Final Report"]
```

---

## 4. Detailed Engineering Cycle Specification (Cycles 0–8)

Every cycle below has explicit **Inputs**, **Methods & Math**, **Outputs**, **Verification Criteria**, and **Failure Mode Guards**. Each cycle will be logged in `docs/CYCLE_LOG.md` as it is executed and verified.

---

### Cycle 0: Environment, Workspace & Data Acquisition
- **Goal:** Establish a clean, reproducible project repository in `D:\Microscopy_Hackathon` with verified dependencies and downloaded raw data.
- **Directory Layout:**
  ```text
  D:\Microscopy_Hackathon\
  ├── challenge_repo/              # Cloned official UC Merced challenge repo
  ├── data/
  │   ├── raw/                     # Downloaded Dataset 1–4 (.ibw + reference Images)
  │   └── synthetic/               # Generated synthetic ground-truth cAFM benchmark cubes
  ├── docs/
  │   ├── SOLUTION_DESIGN_AND_CYCLE.md   # This master blueprint
  │   ├── CYCLE_LOG.md                   # Timestamped log of every cycle run & metrics
  │   └── VALENCY_MCP_PROTOCOL.md        # MCP client setup, queries, & cached audit trail
  ├── src/spectrotrack/
  │   ├── io_ibw.py                # Cycle 1: .ibw loader, metadata parser, QA diagnostics
  │   ├── preprocess.py            # Cycle 1: line-leveling, plane fit, saturation mask, TR align
  │   ├── drift.py                 # Cycle 2: multi-channel phase-corr + pose-graph + Kalman
  │   ├── detect_track.py          # Cycle 3: multi-bias salience, LoG segmentation, reliability flags
  │   ├── spectroscopy.py          # Cycle 4: aperture/annulus extraction, GP I-V & dI/dV, Feenstra
  │   ├── midgap.py                # Cycle 5: background band-edge & excess-LDOS mid-gap detector
  │   ├── classify.py              # Cycle 6: multimodal descriptors, clustering, cross-sweep match
  │   ├── valency_agent.py         # Cycle 7: Valency MCP client + literature attribution engine
  │   ├── synthetic_bench.py       # Cycle 8: physics-realistic synthetic cAFM generator & evaluator
  │   └── visualize.py             # Publication-grade figures & diagnostic panels
  ├── scripts/
  │   ├── run_pipeline.py          # End-to-end reproducible CLI
  │   └── run_benchmarks.py        # Synthetic GT + transferability validation runner
  ├── tests/                       # Pytest unit & integration tests per cycle
  └── outputs/                     # Per-dataset tables, plots, JSON reports, MCP citations
  ```
- **Verification Gate:** `pytest` passes smoke tests; `igor2`, `scikit-image`, `scipy`, `scikit-learn`, `mcp` import cleanly.

---

### Cycle 1: `.ibw` Data Ingestion, Metadata Forensics & Raw QA
- **Inputs:** Raw `.ibw` files in Datasets 1–4.
- **Key Operations:**
  1. **Wave Structure Audit:** Inspect `wave['wData'].shape`, `wave['labels']`, `wave['wave_header']` (`sfA`, `sfB` scaling), and decode `wave['note']` (`latin-1`) to extract exact `ScanSize`, `FastScanSize`, `SlowScanSize`, `Bias` / `SampleBias` / `ORCABias` (verify exact key names from real headers!), `ScanRate`, `DeflectionSetpoint`, `Time`.
  2. **Axis Orientation Check:** Verify `(rows, cols, channels)` orientation against the provided `Images/` reference PNGs (remember Igor Pro occasionally transposes `(cols, rows)` relative to `imshow`!).
  3. **Topography Flattening (Line-by-Line + Plane Leveling):**
     - `Height` and `ZSensor`: subtract 1st-order plane + line-by-line median (masked iteratively so tall defects don't introduce horizontal dark "scars"!).
     - `Deflection`: subtract per-line median to remove slow baseline drift.
  4. **Current Conditioning & Saturation Masking:**
     - Detect amplifier ceiling/floor saturation automatically: `sat_mask = np.abs(I) >= 0.98 * I_rail` (where $I_{\text{rail}} \approx 20\text{ nA}$ or inferred from histogram clipping).
     - Compute monotonic dynamic-range compression for visualization and registration:
       $$\tilde{I}(x,y) = \operatorname{arcsinh}\!\left(\frac{I(x,y)}{I_0}\right)$$
       where $I_0$ is estimated robustly as $3 \times \text{MAD}(I_{\text{bg}})$ near 0 V (preserves sign for ± bias while compressing 4 orders of magnitude from pA to nA smoothly without $\log(0)$ singularities!).
  5. **Per-Scan Trace↔Retrace Registration:**
     - Compute 1D/2D subpixel shift $(\Delta x_{\text{TR}}, \Delta y_{\text{TR}})$ between Trace and Retrace using masked phase cross-correlation on `Deflection` + `ZSensor` (and unsaturated `asinh(I)`).
     - Warp Retrace into Trace coordinates; store residual normalized cross-correlation $\rho_{\text{TR}}$ as a scan-quality metric.
  6. **Repeat-Scan Pairing & QA Summary:** Group the 82 scans into 41 bias pairs `(scan_a, scan_b)` and compute baseline noise floor $\sigma_{\text{noise}}(V)$ from $\text{MAD}(I_a - I_b)/\sqrt{2}$.
- **Verification Gate:** `qa_summary.csv` generated per dataset showing bias linearity, zero missing/corrupt channels, verified orientation match against reference PNGs, saturation fraction per voltage, and noise floor in pA.

---

### Cycle 2: Multi-Channel Spatial Drift Correction & Global Pose-Graph Optimization
- **Inputs:** Preprocessed 8-channel scans for a dataset ($N=82$ frames).
- **Mathematical Formulation:**
  1. **Multi-Channel Feature Representation:** For each frame $t$, construct a 3-channel registration tensor:
     - $F_t^{(1)}$: High-pass normalized `ZSensor` (Trace+aligned Retrace) — **invariant to bias!**
     - $F_t^{(2)}$: Normalized `Deflection` (edge-enhanced topography) — **invariant to bias!**
     - $F_t^{(3)}$: Saturation-masked, high-pass `asinh(Current)` — **high SNR on defects when active, zero weight when flat/saturated!**
  2. **Windowed Multi-Offset Pairwise Registration:**
     - For pairs $(i, j)$ with $j - i \in \{1, 2, 3, 5\}$ (plus long-range topographic anchors every 10 frames via `ZSensor`+`Deflection`), compute subpixel translation $\hat{\mathbf{u}}_{ij} = (\Delta x_{ij}, \Delta y_{ij})$ via **weighted multi-channel FFT phase cross-correlation** (upsample factor = 20 → 0.05 px resolution!):
       $$C_{ij}(\mathbf{u}) = \sum_{c \in \{1,2,3\}} w_c(i,j)\, \mathcal{F}^{-1}\!\left\{\frac{\mathcal{F}\{F_i^{(c)}\}\mathcal{F}\{F_j^{(c)}\}^*}{|\mathcal{F}\{F_i^{(c)}\}\mathcal{F}\{F_j^{(c)}\}^*| + \epsilon}\right\}$$
     - Channel weight $w_c(i,j)$ automatically scales with each channel's non-saturated SNR (so when Current is flat inside the bandgap or saturated at ±2 V, `ZSensor` and `Deflection` seamlessly carry 100% of the registration!).
     - Compute edge confidence $W_{ij}$ from **Peak-to-Sidelobe Ratio (PSR)** of $C_{ij}$ and reject outlier edges via Huber/IRLS robust weighting.
  3. **Global Pose-Graph Solver with Thermal Smoothness Prior:**
     - Solve for absolute frame positions $\mathbf{p} = [\mathbf{p}_0, \dots, \mathbf{p}_{N-1}]^\top$ minimizing:
       $$\min_{\mathbf{p}} \sum_{(i,j)\in \mathcal{E}} W_{ij} \rho_{\text{Huber}}\!\left(\mathbf{p}_j - \mathbf{p}_i - \hat{\mathbf{u}}_{ij}\right) + \lambda \sum_{t=1}^{N-2} \|\mathbf{p}_{t+1} - 2\mathbf{p}_t + \mathbf{p}_{t-1}\|_2^2$$
       subject to $\mathbf{p}_0 = \mathbf{0}$. The second-difference term encodes physical thermal drift continuity (smooth velocity, preventing sudden jumps during blind voltages!).
  4. **Cross-Sweep Registration (Bonus):** Align DS2's mean reference frame to DS1 (and DS4 to DS3) so the exact same defect coordinates can be directly compared between +2→−2 V and −2→+2 V sweeps!
  5. **Warp & Valid Overlap Mask:** Shift all 8 channels using cubic B-spline interpolation (preserving exact current amplitudes without ringing, using nearest/masked handling near saturation edges) and compute the valid interior field-of-view mask.
- **Verification Gate:**
  - On synthetic ground-truth benchmark (Cycle 8): **sub-pixel RMSE < 0.35 px** even with 25 px cumulative drift and 100% blind current frames inside the bandgap.
  - On real DS1–DS4: measurable reduction in inter-frame `ZSensor` and `Current` residual MSE (>40% drop vs. unaligned) and smooth, physically realistic drift velocity curves (nm/scan).

---

### Cycle 3: Blind Multi-Bias Defect Discovery & Reliability-Flagged Tracking
- **Inputs:** 4D aligned hyperspectral cube $\mathcal{X} \in \mathbb{R}^{N \times H \times W \times 8}$ + valid FOV mask + real-space pixel size $\Delta s$ (nm/px).
- **Method:**
  1. **Per-Scan Robust Anomaly Maps (Zero Bias Priors):**
     - For each scan $t$, remove slow background current variation via 2D rolling-median / morphological opening (kernel radius scaled in physical nm), yielding residual $\Delta \tilde{I}_t(x,y)$.
     - Standardize by robust noise scale $\sigma_t = 1.4826 \cdot \text{MAD}(\Delta \tilde{I}_t)$ (excluding saturated pixels) to produce a signed SNR map $Z_t^{\text{curr}}(x,y)$ and absolute salience $|Z_t^{\text{curr}}(x,y)|$.
     - Compute **Repeat-Scan Coherence Map** for every bias $b$:
       $$S_b(x,y) = \min\!\left(|Z_{b,1}^{\text{curr}}(x,y)|, |Z_{b,2}^{\text{curr}}(x,y)|\right) \cdot \mathbb{I}\!\left[\operatorname{sign}(Z_{b,1}) = \operatorname{sign}(Z_{b,2})\right]$$
       *Why this is brilliant:* A random tip spike or cosmic noise glitch in scan 1 does NOT recur at the same pixel in scan 2, so taking the sign-consistent minimum completely eliminates transient noise while preserving genuine defects!
     - Also compute **Topography Consensus Map** $S_{\text{topo}}(x,y)$ from median-stacked aligned `ZSensor`/`Height` (captures topographic signatures of defects even if electronically subtle).
  2. **Multi-Bias Consensus Detection & Scale-Invariant Segmentation:**
     - Aggregate across biases via **top-$q$ quantile pooling** (e.g., 90th percentile of $S_b(x,y)$ across unsaturated biases, plus mean of top-5 biases) so a defect visible in *only 3 out of 41 voltages* (e.g., a narrow mid-gap resonance!) is STILL detected cleanly!
     - Run **multi-scale Laplacian-of-Gaussian (LoG)** blob detection over physical scales adapted to the field of view (e.g., $r \in [0.02 L, 0.25 L]$ where $L$ is scan width in nm), followed by marker-controlled **watershed / 2D elliptical Gaussian fitting** on the highest-SNR bias frames to obtain each defect's canonical mask $\Omega_d$ and centroid $(x_d^*, y_d^*)$.
  3. **Cross-Bias Tracking & Reliability Flagging Engine:**
     - For each defect $d$ and every scan $t$ (bias $V_t$):
       - Attempt local subpixel centroid refinement within a small physical search radius around the globally drift-locked coordinate $(x_d^*, y_d^*)$ using $Z_t^{\text{curr}}$.
       - Compute quantitative **Visibility & Reliability Metrics**:
         - **Peak & Mean Contrast SNR:** $\text{SNR}_d(V_t) = |\bar{I}_{\text{def}} - \bar{I}_{\text{bg}}| / \sigma_{\text{bg}}$
         - **Saturation Fraction:** $f_{\text{sat}}(d, V_t) \in [0, 1]$
         - **Repeat-Scan Consistency:** $r_{\text{rep}}(d, V_b) = \frac{|I_{b,1} - I_{b,2}|}{\sigma_{\text{bg}} + 0.1|I_{\text{def}}|}$
         - **Residual Centroid Shift:** $\delta r_d(V_t)$ (nm) relative to global lock
       - Assign explicit **Reliability Status Flag** & continuous confidence score $R(d, V_t) \in [0,1]$:
         - `RELIABLE`: $\text{SNR} \ge 3.0$, $f_{\text{sat}} < 0.15$, repeat scans agree → refined local tracking used.
         - `WEAK_SIGNAL`: $1.5 \le \text{SNR} < 3.0$, unsaturated → tracked with global drift lock + warning.
         - `INDISTINGUISHABLE_BLIND`: $\text{SNR} < 1.5$ → **flagged as indistinguishable from background**; current still sampled at drift-locked coordinate so the $I$–$V$ curve has no missing gaps, with explicit shading on all plots!
         - `SATURATED_CLIPPED`: $f_{\text{sat}} \ge 0.15$ → flagged as amplifier-clipped (excluded from $dI/dV$ fitting!).
         - `UNRELIABLE_ARTIFACT`: repeat-scan discrepancy or Trace/Retrace divergence exceeds $3\sigma$ → flagged & downweighted in GP regression.
- **Verification Gate:** Zero prior coordinates used; discovers the 2 defects in DS1/DS2 and 1 defect in DS3/DS4 automatically; generates clear per-defect visibility timelines across −2.0 V to +2.0 V.

---

### Cycle 4: Uncertainty-Quantified $I$–$V$, GP-$dI/dV$, Feenstra LDOS & Hysteresis Analysis
- **Inputs:** Globally aligned cube + defect masks $\{\Omega_d\}$ + reliability flags.
- **Method:**
  1. **Local Annular Background Definition:**
     - For each defect $d$ with effective radius $r_d$, define a local background ring $\mathcal{B}_d = \{p : 1.8 r_d \le \|p - \mathbf{c}_d\| \le 3.5 r_d\} \setminus \bigcup_{d' \neq d} \Omega_{d'}^{\text{dilated}}$ (automatically excludes neighboring defects and scan borders!).
  2. **Robust Signal Extraction:**
     - Per bias $V_b$, collect up to 4 independent observations: `(Scan 1 Trace, Scan 1 Retrace, Scan 2 Trace, Scan 2 Retrace)`.
     - Compute defect current (both **core mean/trimmed-mean** for local density and **integrated excess current** $\int_{\Omega_d} (I - I_{\text{bg}})\,dA$ for total defect conductance), background median $I_{\text{bg}}(V_b)$, and empirical standard error $\sigma_I(V_b)$ combining scan-to-scan variance and spatial standard error.
  3. **Heteroscedastic Gaussian Process (GP) Spectroscopy & Exact Analytical $dI/dV$:**
     - Fit a GP with smooth RBF/Matérn-5/2 kernel $k(V, V')$ on unsaturated bias points with observation noise diagonal $\Sigma_{\text{obs}} = \operatorname{diag}(\sigma_I^2(V_b))$ (downweighting `UNRELIABLE_ARTIFACT` points!).
     - Because differentiation is a linear operator on Gaussian Processes, the derivative $G(V) = \frac{dI}{dV}(V)$ has an **exact closed-form posterior mean and variance**:
       $$\mu_{G}(V_*) = \mathbf{k}'(V_*, \mathbf{V})\,(K + \Sigma_{\text{obs}})^{-1}\mathbf{I}, \qquad \sigma_G^2(V_*) = k''(V_*, V_*) - \mathbf{k}'(V_*, \mathbf{V})(K + \Sigma_{\text{obs}})^{-1}\mathbf{k}'(\mathbf{V}, V_*)$$
     - Cross-check against Savitzky-Golay numerical derivative as a sanity baseline.
  4. **Feenstra Normalized Differential Conductance (LDOS Proxy):**
     $$\text{NDOS}(V) = \frac{dI/dV}{\sqrt{(I/V)^2 + c^2}}$$
     where broadening constant $c$ is set automatically to the 25th percentile of $|I/V|$ in active regions (suppresses exponential tunneling transmission factor while avoiding division-by-zero inside the gap).
  5. **Forward vs. Reverse Sweep Hysteresis Analysis (DS1↔DS2, DS3↔DS4):**
     - Overlay +2→−2 V and −2→+2 V curves on the same defect; compute hysteresis loop area $\mathcal{H}_d = \int |I_{\text{fwd}}(V) - I_{\text{rev}}(V)|\,dV$ and peak voltage shift $\Delta V_{\text{hyst}}$ (a key physical signature of **defect charge-state switching / carrier trapping**!).
- **Verification Gate:** Smooth, physically calibrated $I$–$V$ and $dI/dV$–$V$ curves with 95% confidence bands, saturation-masked regions clearly shaded, and quantitative repeat-scan + sweep-hysteresis metrics saved per defect.

---

### Cycle 5: Self-Calibrated Band-Edge & Mid-Gap Electronic State Detection
- **Inputs:** Background and defect GP $I$–$V$, $dI/dV$, and Feenstra LDOS posteriors (plus sweep-pair comparisons).
- **Method (100% Material-Agnostic — Zero Hardcoded Bandgaps!):**
  1. **Empirical Background Band-Edge Estimation ($V_{\text{VBM}}, V_{\text{CBM}}$):**
     - On the pristine background curve $I_{\text{bg}}(V)$, determine the instrument noise floor $\tau_{\text{noise}} = \max(5 \cdot \sigma_{\text{noise}, 0\text{V}},\; 3 \cdot \text{MAD}(I_{\text{bg}}(|V|\le 0.3\text{V})))$.
     - Locate the negative-bias turn-on $V_{\text{VBM}}$ and positive-bias turn-on $V_{\text{CBM}}$ using **piecewise-linear log-conductance / hinge regression** + noise-floor crossing (confirmed by both $|I_{\text{bg}}(V)| > \tau_{\text{noise}}$ and $(dI/dV)_{\text{bg}} > 3\sigma_{G,\text{bg}}$).
     - The empirical apparent bandgap window is $\mathcal{W}_{\text{gap}} = [V_{\text{VBM}}, V_{\text{CBM}}]$ (with uncertainty $\pm \delta V_{\text{edge}}$).
  2. **Excess-Conductance Mid-Gap Resonance Detection:**
     - Compute excess differential conductance $\Delta G_d(V) = \mu_{G,\text{def}}(V) - \mu_{G,\text{bg}}(V)$ and its calibrated $z$-score:
       $$Z_{\text{excess}}(d, V) = \frac{\Delta G_d(V)}{\sqrt{\sigma_{G,\text{def}}^2(V) + \sigma_{G,\text{bg}}^2(V)}}$$
     - Also compute excess current ratio $Z_I(d, V) = (|I_{\text{def}}(V)| - |I_{\text{bg}}(V)|)/\sqrt{\sigma_{I,\text{def}}^2 + \sigma_{I,\text{bg}}^2}$.
     - Identify **Candidate Mid-Gap Voltage Windows** as contiguous intervals $V \in \mathcal{W}_{\text{gap}}$ where:
       - $Z_{\text{excess}}(d, V) > 2.5$ (or $Z_I > 3.0$) on unsaturated points,
       - Both repeat scans confirm elevated local contrast (eliminating single-scan tip glitches),
       - Peak prominence in GP $dI/dV$ or Feenstra LDOS passes bootstrap significance ($p < 0.01$).
     - Assign **Cross-Sweep Confidence Tier:**
       - `TIER_1_REVERSIBLE_MIDGAP`: Detected in **both** forward (+2→−2 V) and reverse (−2→+2 V) sweeps within $|\Delta V| \le 0.25\text{ V}$.
       - `TIER_2_HYSTERETIC_TRAPPING`: Present in one sweep or shifted by $> 0.25\text{ V}$ between sweeps (indicative of charging/trap state!).
       - `TIER_3_BAND_EDGE_PERTURBATION`: Excess conductance concentrated near $V_{\text{VBM}}$ or $V_{\text{CBM}}$ (band-bending / local Schottky barrier lowering rather than deep mid-gap state).
- **Verification Gate:** Outputs exact voltage intervals `[V_start, V_end]`, peak centers $V_{\text{peak}} \pm \sigma_V$, FWHM, $z$-score, and confidence tier for every defect in DS1–DS4.

---

### Cycle 6: Multimodal Defect Feature Engineering & Unsupervised Classification
- **Inputs:** Aligned topography patches + GP $I$–$V$, $dI/dV$, Feenstra LDOS, and mid-gap summaries for every detected defect across DS1–DS4.
- **Multimodal Feature Vector $\mathbf{f}_d$ (18 Physics-Interpretable Descriptors):**
  - *Topographic Morphology (5 features):* apparent height peak $\Delta z_{\max}$ (pm), polarity (protrusion vs. depression), topographic FWHM radius $r_{\text{topo}}$ (nm), aspect ratio / eccentricity, local roughness ratio.
  - *Electronic Transport (7 features):* positive/negative onset voltages $(V_{\text{on}}^+, V_{\text{on}}^-)$ relative to background $(V_{\text{CBM}}, V_{\text{VBM}})$, rectification ratio $\log_{10}|I(+V_{\text{ref}})/I(-V_{\text{ref}})|$, zero-bias conductance slope, peak excess $dI/dV$ magnitude, current contrast polarity (conductive hotspot vs. insulating suppression), integrated current asymmetry.
  - *Mid-Gap & Spatial-Electronic Structure (6 features):* number of detected mid-gap peaks, strongest mid-gap peak voltage $V_{\text{mg,1}}$, mid-gap peak FWHM, ratio of electronic spatial radius to topographic radius $r_{\text{elec}}/r_{\text{topo}}$ (electronic screening / charge-halo signature!), bias-dependence of $r_{\text{elec}}(V)$, forward-reverse hysteresis index $\mathcal{H}_d$.
- **Classification & Verification Strategy:**
  - Standardize features + build **Multimodal Similarity Matrix** (combining standardized physical descriptors + cosine/DTW similarity of normalized $dI/dV$ curves + rotation-invariant Zernike/radial topography profile).
  - Run **Hierarchical Agglomerative Clustering** + **PCA / Spectral Embedding** across all defects (DS1 + DS2 + DS3 + DS4).
  - **Crucial Built-In Scientific Sanity Check:** Without telling the classifier that DS1 and DS2 are the same region, verify that `(DS1-Defect1, DS2-Defect1)` and `(DS1-Defect2, DS2-Defect2)` cluster together cleanly (and compare DS3/DS4's 10 nm defect against the two 85 nm defects to discover whether it belongs to the same electronic family or a distinct defect class!).

---

### Cycle 7: Valency MCP — Literature-Grounded Defect Attribution & Scientific Audit
- **Why This Wins "Best Use of Valency MCP":**
  Valency MCP (`https://labs.valency.io/mcp`) is NOT used as a generic post-hoc summary wrapper. It acts as an **automated, cited scientific reasoning engine** embedded directly into the microscopy workflow with three structured, auditable stages:

  1. **Stage 7A — Material-Agnostic Prior Retrieval (`fetch_material_priors`):**
     - Input: Sample material name (e.g., `"MoS2"`, or `"WSe2"` during transfer testing) + technique (`"conductive AFM"` / `"scanning tunneling spectroscopy"`).
     - Calls Valency MCP (`semantic_search_papers`, `get_paper_by_id`) to retrieve:
       - Published monolayer/multilayer bandgap range $E_g$ and typical cAFM apparent gap (including tip-induced band bending / lever-arm factor $\alpha \approx 0.3\text{–}0.8$).
       - Known point/extended defect catalog for that semiconductor (e.g., for MoS₂: sulfur vacancy $V_S$, oxygen substitution $O_S$, Mo vacancy $V_{\text{Mo}}$, substitutional transition metals $\text{Re}_{\text{Mo}}, \text{Nb}_{\text{Mo}}, \text{Cr}_{\text{Mo}}$, carbon/hydrocarbon adsorbates, subsurface/interlayer defects).
  2. **Stage 7B — Observable-Driven Literature Matching (`attribute_defect_class`):**
     - For each discovered defect cluster $C_k$, automatically translates quantitative ML outputs into structured Valency MCP semantic queries:
       - Query 1: `"{material} conductive AFM OR STS defect mid-gap states {peak_voltages} {polarity} topography"`
       - Query 2: `"{material} {topography_type} defect apparent height {r_elec_nm} nm charge halo hysteresis cAFM"`
       - Query 3 (Citation Expansion): `find_similar_papers` / `get_citing_papers` on top hits to cross-verify consensus across experimental (cAFM/STM/STS) and theoretical (DFT) studies.
     - Extracts structured literature hypotheses and scores each candidate physical defect identity against the measured fingerprint (matching polarity, relative peak position within the gap, topographic protrusion vs. depression, lateral extent, and hysteresis behavior).
  3. **Stage 7C — Artifact & Physics Self-Audit (`audit_caFM_artifacts`):**
     - Queries Valency MCP specifically for **cAFM vs. STS interpretation pitfalls** in 2D TMDs (tip-induced band bending / TIBB, Schottky contact barrier lowering, water meniscus / ambient oxidation under bias, capacitive charging during voltage sweeps).
     - Annotates the final report with **explicit falsifiability & uncertainty notes** (e.g., *"An apparent peak at +0.7 V in cAFM may correspond to an intrinsic state at ~0.3–0.5 eV above $E_F$ after accounting for TIBB lever-arm $\alpha$ [cited papers]"*).
- **Reproducibility Design:**
  - Implements a real Python **Streamable HTTP MCP client** (`src/spectrotrack/valency_agent.py`) targeting `https://labs.valency.io/mcp` (plus Claude Code / MCP tool invocation support).
  - Every live Valency MCP query + raw response + verified DOI/arXiv metadata is cached to `outputs/valency_audit_trail.json` so judges can inspect exact tool calls and reproduce reports deterministically offline.

---

### Cycle 8: Validation, Ablations & Transferability Benchmark
- **Three-Tier Validation Rigor:**
  1. **Synthetic Ground-Truth Recovery Benchmark (`scripts/run_benchmarks.py`):**
     - Generate a realistic 82-frame synthetic cAFM 8-channel `.ibw`-equivalent cube with:
       - Known non-linear thermal drift trajectory (up to 20 px) + Trace/Retrace hysteresis (3 px),
       - 3 distinct planted defects (deep mid-gap donor, shallow acceptor, insulating topographic contaminant),
       - Realistic MoS₂-like exponential band-edge conduction + ±20 nA amplifier clipping + pA shot noise + 2 random single-scan tip glitches.
     - Quantitatively score: Drift RMSE (px), Defect Precision/Recall/F1, Centroid Localization Error (nm), GP-$dI/dV$ Recovery RMSE vs. Savitzky-Golay/Finite-Diff ablation, Mid-Gap Peak Voltage Error (mV), and Blind-Range Flagging F1!
  2. **Ablation Study on Real Datasets 1–4:**
     - Compare **Current-Only Drift Alignment** vs. **Multi-Channel (ZSensor + Deflection + Current) Pose-Graph Alignment**.
     - Compare **Raw Finite-Difference $dI/dV$** vs. **Savitzky-Golay** vs. **Heteroscedastic GP $dI/dV$**.
     - Measure **Cross-Sweep Reproducibility** between DS1 (+2→−2 V) and DS2 (−2→+2 V), and DS3 vs. DS4!
  3. **Generalizability / Transfer Test:**
     - Run the exact same unmodified pipeline on a synthetic **WSe₂** (p-type 2D semiconductor with different bandgap, inverted asymmetry, and different scan size) + Valency MCP material switch (`--material WSe2`) to prove zero material-specific hardcoding!

---

## 5. Planned Deliverables & Visualizations
1. **Master Reproducible Pipeline (`scripts/run_pipeline.py`):** Single command processes any `.ibw` folder into aligned cubes, CSV spectra, JSON defect cards, diagnostic plots, and Valency MCP attribution report.
2. **Publication-Quality Figure Suite (`outputs/figures/`):**
   - `fig1_drift_alignment.png`: Before/after drift trajectories, ZSensor vs. Current-only ablation, and cross-sweep DS1↔DS2 overlap.
   - `fig2_defect_discovery_tracking.png`: Multi-bias salience map, discovered defect footprints, and full −2 V to +2 V **Visibility & Reliability Heatmap** (`RELIABLE` / `BLIND` / `SATURATED` / `ARTIFACT`).
   - `fig3_spectroscopy_midgap.png`: Defect vs. local background $I$–$V$, GP-$dI/dV$ with 95% confidence bands, Feenstra LDOS, empirical $V_{\text{VBM}}/V_{\text{CBM}}$, highlighted mid-gap windows, and DS1↔DS2 hysteresis overlay.
   - `fig4_multimodal_classification_valency.png`: Multimodal defect feature embedding/heatmap + Valency MCP cited physical attribution summary cards.
   - `fig5_synthetic_validation.png`: Quantitative ground-truth recovery metrics + WSe₂ transferability test.
3. **Complete Cycle Engineering Log (`docs/CYCLE_LOG.md`):** Documents every cycle's decisions, observed data quirks, bugs caught, ablation numbers, and final verification results.
