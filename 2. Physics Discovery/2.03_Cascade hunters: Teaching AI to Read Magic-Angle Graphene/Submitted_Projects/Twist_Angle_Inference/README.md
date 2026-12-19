# Cascade Hunters — Twist Angle Inference on Graphene STM Maps

MIC Hackathon 3 (Challenge 2.3), 15–17 December 2026  
**Team:** Samuel Winch, Joel Solomon Semeneh, Michael Cole, and Awab Ibrahim  
**Challenge:** [cascade-hunters](https://github.com/omniscale-ai/cascade-hunters) · [Dataset](https://huggingface.co/datasets/omniscale-ai/cascade-hunters) · [IPT Solver](https://github.com/omniscale-ai/tbg-ipt) · [Challenge Form](https://forms.gle/fUJh65WQHAHHuTGy5)

Scanning tunneling microscopy (STM) maps of magic-angle twisted bilayer graphene show sawtooth filling cascades as electrons populate the flat bands, pin near zero bias, and reset. This repository implements a modular pipeline across all three tasks of Challenge 2.3: (1) comparing cascade features between real STM maps and 86 IPT theory calculations, (2) recovering twist angle θ, dielectric constant ε, and w0/w1 from 240 distorted synthetic maps, and (3) fitting real published STM/QTM spectra blindly while auditing which parameters can actually be trusted.

## Key Results

- **Task 2 — Parameter inference (`submissions/submission.csv`):** Almost all of the starter baseline's error sits in the hard tier (`92%` of headroom), driven by five microscope axis distortions (gate offset, lever-arm stretch, quadratic gate curvature, bias offset, and tip gating) rather than random noise. Our submitted 5-axis marginalized physics matcher (`src/ch_team/inference.py`) achieves **1.000 near-hit / 60/60 exact on dev** (baseline `0.833`) and **1.000 near-hit on 1,200 freshly generated paired maps** (baseline `0.816`) with `100%` 2σ coverage. On the 240 hidden test maps, it agrees with our independent 360k-parameter neural cross-check on `240/240` rows and with our template-free symmetry-axis pipeline on `238/240` rows. Stress tests remain ≥ 0.95 up to 2× hard distortion before breaking down at 3×.
- **Task 1 — Real vs. theory cascade features (`docs/task1_compare.md`):** Running the same preprocessing and Viterbi band tracker (`src/ch_team/features.py`) on all 86 IPT cascades and real STM panels (Wong 2020, Oh 2021, Choi 2021) shows the reset near ν ≈ 0 aligns with theory while non-zero resets are sparse on real maps. On Oh 2021, real pinned windows are substantially wider than the IPT library (**median `1.02` vs. `0.42` ν**), holding under a second independent curvature cleaning (`0.96` ν). On Wong and Choi, window widening depends on cleaning and gate step size, so we withhold any claim there.
- **Task 3 — Real-data fits & solver audit (`docs/task3_explore.md`):** Blind real-data fits drop in correlation from `~0.98` (synthetic) to `0.14–0.43`. We recommend treating θ as a rough guide only (`2/5` panels within `0.02°` of authors; `3/5` hit grid boundaries) and **refusing ε, w0/w1, and real-data error bars** (`*_sigma` is calibrated on synthetic distortions only, not model bias). Fitting CT-QMC references through the IPT matcher shows that IPT systematically inflates ε (true ε = 6 → 9–10) and narrows pinned windows, while only the strained + relaxed QMC reference reproduces the real-data pile-up at `w0/w1 = 0.7`. Energy-band ablations confirm fits are driven by outer sloping branches (`|E| > 10 mV`) rather than pinned windows. Extending the theory grid via `tbg-ipt` up to `1.16°` pushes Oh 2021 (`1.13°`, a distinct device from Wong `1.06°`) straight to the new grid edge rather than localizing at `1.13°`, and `6 K` runs show reset-edge multistability without explaining degradation below `~10 K`. Independently, direct band-insulator (`ν = ±4`) dip detection recovers published gate calibrations within `1%` and estimates an off-grid `1.21°` sample at `1.19°`.

## Quick Start & Reproduction

```bash
# 1. Create environment (Python 3.12 via uv) and download ~300 MB challenge dataset
#    (If `brew install uv` stalls on macOS, install via: python3 -m pip install --user uv)
./scripts/setup.sh

# 2. Run full test suite (99 tests covering contracts, modules, and documentation gates)
./.venv/bin/python -m pytest -q
./.venv/bin/python scripts/decisions_gate.py
./.venv/bin/python scripts/log_gate.py

# 3. Reproduce the submitted 240-row Task 2 test CSV (with calibrated synthetic sigmas)
./.venv/bin/python scripts/make_submission.py --split test --out submissions/submission.csv
./.venv/bin/python scripts/make_submission.py --split dev --baseline   # starter baseline (0.833 on dev)

# 4. Reproduce Task 1 feature comparison figures and numbers
./.venv/bin/python scripts/b_task1_figures.py --out figures/b_task1

# 5. Reproduce Task 3 live tables and figures (omit --skip-offgrid if tbg-ipt runs/ exist)
./.venv/bin/python scripts/task3_live.py --skip-offgrid
./.venv/bin/python scripts/task3_figures.py
```

## Deliverables & Repository Structure

| Deliverable | Path | Description |
|---|---|---|
| **Task 2 submission CSV** | [`submissions/submission.csv`](submissions/submission.csv) | 240 test predictions (`id, theta, eps, w0w1` + `*_sigma`) from the 5-axis marginalized physics matcher |
| **Task 1 comparison** | [`docs/task1_compare.md`](docs/task1_compare.md) | Real vs. 86-cascade IPT feature comparison, cleaning/resolution sensitivity checks |
| **Task 3 scientific analysis** | [`docs/task3_explore.md`](docs/task3_explore.md) | Blind & post-fit real STM/QTM evaluation, CT-QMC bias, `1.12–1.16°` & `6 K` sweeps, J1–J3 evidence |
| **Live Task 3 record** | [`docs/d_task3_live.json`](docs/d_task3_live.json) | Machine-generated numbers quoted across Task 3 writeup and figures |
| **Team chronology & dead ends** | [`docs/CHRONOLOGY.md`](docs/CHRONOLOGY.md) | Cross-team timeline of milestones, reversals, and audit corrections across Days 1–3 |
| **Decision & lab logs** | [`docs/decisions.md`](docs/decisions.md) · [`docs/README.md`](docs/README.md) | Append-only decision log (`D-001..D-042`) and full index of all four per-owner lab logs |

### Module Ownership (`src/ch_team/`)

All four pipeline components communicate through a frozen contract in [`src/ch_team/interfaces.py`](src/ch_team/interfaces.py):

| Role | Owner | Core Files | Scope |
|---|---|---|---|
| **A** | Samuel Winch | `src/ch_team/nuisance.py`, `simulate.py`, `realaxes.py` | Symmetry axis calibration, real-data gate calibration, off-grid/stress/corner/strain diagnostics |
| **B** | Joel Solomon Semeneh | `src/ch_team/features.py` | Viterbi band tracker, 46-dim cascade feature vector, `prepare_real`, Task 1 figures & residuals |
| **C** | Michael Cole | `src/ch_team/inference.py`, `harness.py` | 5-axis marginalized physics matcher, `NoFitError`/diagnostics, submission CSV, J1/QMC ablations |
| **D** | Awab Ibrahim | `src/ch_team/realdata.py` | Real-data screening & evaluation, QMC bias checks, `tbg-ipt` sweeps, Task 3 writeup & figures |

## Validation Discipline

- **No dev-set tuning:** The official dev split has only 60 items (20 per tier). All model changes were evaluated on freshly drawn paired synthetic banks (`ch_team.simulate.draw()`) with bootstrap confidence intervals (`harness.bootstrap`).
- **Blind real-data protocol:** Author-reported twist angles (`twist_angle_deg`) are stripped from `panel_meta` before inference and inspected only after fits complete (`D-037`). Incompatible observables (optical reflectance, QTM, compressibility) and narrow zoom-in panels (`oh2021/fig1d`) are explicitly refused (`NoFitError`).
- **Append-only audit trail:** Every design choice is logged in [`docs/decisions.md`](docs/decisions.md) (`D-001..D-042`) with explicit falsification criteria (*what breaks if wrong*), enforced in CI by `scripts/decisions_gate.py` and `scripts/log_gate.py`.

## Data & Licensing

Raw challenge data lives in the local Hugging Face cache (`data/`, `*.npy`, `*.npz`, and `runs/` are gitignored). Code follows the upstream challenge repository conventions (MIT for code; individual experimental datasets retain their original source licences as listed in the Hugging Face dataset).
