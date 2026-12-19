# SpectroTrack-MCP — Challenge 1.24 (MoS₂ cAFM Defect Electronic States)

**Physics-Aware Multi-Channel cAFM Drift Alignment, Uncertainty-Quantified GP Spectroscopy, Blind Mid-Gap Discovery, Official `DTMicroscope` Digital Twin Active Sweeps, and Valency MCP Literature Attribution.**

## Documentation & Interactive Deliverables
- **1–2 Page Submission Summary (PDF & Markdown):** [`docs/SpectroTrack_MCP_Project_Summary.pdf`](docs/SpectroTrack_MCP_Project_Summary.pdf) | [`docs/PROJECT_SUMMARY_1_2_PAGES.md`](docs/PROJECT_SUMMARY_1_2_PAGES.md)
- **Interactive Browser Bias & Digital-Twin Explorer (5.2 MB, zero install):** [`outputs/SpectroTrack_Interactive_Explorer.html`](outputs/SpectroTrack_Interactive_Explorer.html)
- **Self-Contained Visual Judge Report:** [`outputs/SpectroTrack_MCP_Report.html`](outputs/SpectroTrack_MCP_Report.html)
- **Master Solution Blueprint & Engineering Cycles (0–8):** [`docs/SOLUTION_DESIGN_AND_CYCLE.md`](docs/SOLUTION_DESIGN_AND_CYCLE.md)
- **Complete Engineering Cycle Log & Verified Results (Cycles 0–14):** [`docs/CYCLE_LOG.md`](docs/CYCLE_LOG.md)
- **Valency MCP Integration Protocol:** [`docs/VALENCY_MCP_PROTOCOL.md`](docs/VALENCY_MCP_PROTOCOL.md)

## Quickstart

### 0. Install Dependencies (includes official `pycroscopy/DTMicroscope`)
```bash
pip install -r requirements.txt
```

### 1. Run Full Verification Test Suite
```bash
pytest tests/ -v
```

### 2. Run Synthetic Ground-Truth & WSe₂ Transferability Benchmarks (Cycle 8)
```bash
python scripts/run_benchmarks.py
```

### 3. Run on Real UC Merced Asylum Research `.ibw` Datasets 1–4 (Cycle 9)
```bash
python scripts/download_box_dataset.py
python scripts/run_pipeline.py --data-root data/raw --out-dir outputs/real_run --material MoS2
```
For live **Valency MCP** (`https://labs.valency.io/mcp`) literature attribution, run `python scripts/valency_oauth_login.py` once to authenticate via OAuth 2.1, then re-run `scripts/run_pipeline.py`.

### 4. Run Official `pycroscopy/DTMicroscope` Stress Test (Option A) & Autonomous Active Bias-Sweep Agent (Option B) (Cycle 10)
```bash
python scripts/run_digital_twin_experiments.py
```
