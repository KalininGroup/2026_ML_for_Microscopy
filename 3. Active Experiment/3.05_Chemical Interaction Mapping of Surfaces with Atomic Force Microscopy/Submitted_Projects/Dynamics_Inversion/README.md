# Dynamics Inversion and Far-Field Anchoring Govern Fast 3D Potential Energy Mapping in FM-AFM/STM

[![License: MIT](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![Release: v1.0.2](https://img.shields.io/badge/release-v1.0.2-0969da)](pyproject.toml)
[![Online Dashboard](https://img.shields.io/badge/dashboard-wong--ziyi.com-0072B2)](https://www.wong-ziyi.com/z2probe-mic3-afm-pes/)
[![YouTube Video](https://img.shields.io/badge/video-YouTube-cc0000)](https://youtu.be/lS_zKaLVT5A)

**Machine Learning for Microscopy Hackathon 3 (MLM3) · Challenge 3.5 · Chemical Interaction Mapping of Surfaces with Atomic Force Microscopy**

**Team Z² Probe:** **Kun Zhao**¹ (Team Leader), **Ziyi Wang**²  
¹Department of Oral Rehabilitation and Regenerative Medicine · ²Department of Advanced International and Information Dentistry — Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan

[2-Page Report PDF](submission/challenge_3_5/summary_2page.pdf) · [Interactive Online Dashboard](https://www.wong-ziyi.com/z2probe-mic3-afm-pes/) · [2-Minute Video Presentation (YouTube)](https://youtu.be/lS_zKaLVT5A) ([Script](submission/challenge_3_5/video_script.md)) · [Quick Start](#quick-start-reproduce-the-3d-pes-output-in--20-s) · [Dependencies & Model Weights](#dependencies-input-data-and-model-weights) · [Visual Walkthrough](#visual-walkthrough) · [Main Findings](#main-findings)

---

## Core Scientific Findings

Reconstructing a quantitative three-dimensional tip–sample potential energy surface $U(x,y,z)$ above a single molecule from coupled frequency-modulation AFM ($\Delta f$) and STM tunneling current ($I$) in **12.8 s** (256 × 50 ms) couples two physical hurdles: scanner $z$-settling ($\tau_z = 15\text{ ms}$) and cantilever PI-PLL lag distort fast 50 ms dwells, while long-range bulk van der Waals forces (~1 eV) mask local tip-apex chemical interactions (published experimental reference scale < 160 meV).

Across **440 controlled runs** (240 held-out synthetic runs across 20 unseen surfaces, 6 strategies, and 2 noise conditions; 10 held-out experimental runs over 16 CoPc/Au(111) tiles replayed through simulated `TipVoxel` dynamics; 10 calibration surfaces; and 180 out-of-model stress runs), three results stand out:

1. **Trajectory ODE inversion is foundational:** Inverting scanner $z$-settling and cantilever PI-PLL lag cuts synthetic total error by **28.89%–61.95%** (paired, $n = 10$) and preliminary experimental CoPc/Au(111) $\Delta f$ RMSE by **10.0%** (75.3× phase error drop), while raising unconstrained $p = 1$ apex error (0.0230 to 0.0490 noise-free), isolating bulk–apex conditioning as the next bottleneck.
2. **Truncating far-field $z$ sweeps degraded experimental transfer (H1 vs. H2):** Neither truncated-$z$ method met the composite acceptance criterion set before held-out evaluation (Holm-adjusted $P = 0.8695$ for both). **Adaptive-$z$ operator GP** lowered noisy synthetic apex error by **31.94% on average across all 20 unseen surfaces**, improving **17/20** (unadjusted one-sided paired Wilcoxon $P = 0.00072$) with conservative **98.66%** coverage for nominal 90% intervals, while increasing paired total error by 41.65%, raising bulk error > 5% on 12/20 surfaces, and worsening CoPc/Au(111) $\Delta f$ RMSE to 0.2177 Hz. Preserving full-$z$ columns while adapting laterally (**Full-depth adaptive XY**, H2) delivered the lowest held-out CoPc/Au(111) $\Delta f$ RMSE (**0.1709 vs. 0.1909 Hz** Uniform Tikhonov, a **10.5% cut**; Uniform Sader–Jarvis 0.1907 Hz) on one deterministic 16-tile run without uncertainty intervals, while reaching total NRMSE $\le 0.05$ in half the median acquisition time of Uniform on design surfaces (2.40 vs. 4.80 s); its noisy synthetic error (0.0142 total, 0.0756 apex) sat slightly above Uniform Tikhonov (0.0135, 0.0731) and the preliminary 16-tile ordering was reversed (Uniform 0.1339 vs. Full-depth adaptive XY 0.1367 Hz).
3. **Observation-only lag diagnostics and complementary stress limits:** Out-of-model stress tests separate parametric-model failure (non-Morse peak force 6.648 nN > 5 nN limit on surface #19, where GP stays 10/10 force-safe) from GP lag sensitivity (5.7× total / 8.1× apex degradation under drift + doubled $z$-lag), where Uniform PLL phase residuals increase **2.443×** as an observation-only lag diagnostic.

![Real-time 3D potential energy surface reconstruction evolving over 12.8 s](docs/assets/pes_3d_evolution.gif)

---

## Quick Start: Reproduce the 3D PES Output in < 20 s

### 1. Install dependencies, then run offline 3D PES replay, stats check, and summary dashboard (MIT, CPU)

```bash
git clone https://github.com/wong-ziyi/z2probe-mic3-afm-pes.git
cd z2probe-mic3-afm-pes
python -m venv .venv && . .venv/bin/activate
make install
```

Once installed, the offline demonstration and verification targets run with zero network access and single-thread BLAS/OpenMP pinned automatically inside the `Makefile`:

```bash
make replay         # < 20 s CPU: evaluates 5 strategies on deterministic synthetic seed 0 + core tests
make verify-stats   # Recomputes supported benchmark stats from per-case scalars + checks archived blocks
make dashboard      # Builds the offline HTML summary dashboard at runs/replay/dashboard.html
make test           # Runs the complete unit test suite (178 passed, 5 optional external-simulator skips)
```

`make replay` runs a deterministic synthetic demonstration on seed 0 (evaluating all five strategies and exporting four reconstructed 3D volumes plus ground truth; isolated multi-surface evaluation is enforced by `make test`). It writes:

- `runs/replay/pes_3d_fields.npz`: 3D total, apex, and bulk potential energy arrays (`31 × 31 × 101` grid spanning 1.0–18.9 Å in $x,y$ and 0.1–29.0 Å in $z$) for ground truth plus Uniform (Tikhonov), Full-depth adaptive XY, Adaptive-$z$ parametric, and Adaptive-$z$ operator GP, along with calibrated GP 90% total-potential prediction intervals.
- `runs/replay/pes_reconstruction_summary.png`: 3-panel visual comparison showing the reconstructed apex slice at $z = 0.50\text{ Å}$, bulk–apex separation curves with 90% uncertainty bands, and 5-strategy accuracy bars.
- `runs/replay/summary.json` & `runs/replay/results.json`: full 5-strategy metrics table and summary-dashboard input.

`make verify-stats` independently recomputes held-out group means, paired Wilcoxon/bootstrap/Holm tests, all 18 stress NRMSE cells, experimental RMSE/gauge tables, and 10-surface calibration consistency directly from `results/per_case_metrics.json` (at `1e-6` full-precision tolerance), and validates the presence and bounds of stored summary blocks (preliminary dynamics ablations, held-out interval coverage, and calibration multiplier $c$).

### 2. Run on official `TipVoxel` and experimental CoPc/Au(111) (pinned upstream fetch)

The official `TipVoxel` simulator (`PolyForm Noncommercial 1.0.0`) and Zenodo CoPc/Au(111) dataset (`CC-BY-NC-4.0`) remain at their upstream repositories and are fetched locally with SHA-256 verification:

```bash
git clone https://github.com/yunusedogan/TipVoxel third_party/TipVoxel
git -C third_party/TipVoxel checkout 7e7827567af4ac62e67e88ad788c1be5f5c39daa
make fetch-eval
python scripts/fetch_artifacts.py --manifest artifacts/manifest.json --tier eval --verify
pip install -e ".[real]"
make eval
```

`make eval` executes the external `TipVoxel` simulator inside isolated `python -I -B` worker subprocesses and reconstructs 3D fields in the parent process for **Uniform grid (Tikhonov)** and **Full-depth adaptive XY**, writing `runs/real_copc/real_copc_pes_3d.npz` and five experimental potential-gauge diagnostics (`runs/real_copc/real_copc_summary.json`).

---

## Dependencies, Input Data, and Model Weights

| Component | Management & Location | Licence | Notes |
| --- | --- | --- | --- |
| **Core Python packages** | `pyproject.toml` (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `jsonschema>=4.0`) | MIT / BSD / PSF | Installed via `make install`; optional extras: `.[test]` (`pytest`), `.[real]` (`h5py`) |
| **Pretrained model weights** | **None required** (0 external weight files) | MIT (code) | Pure closed-form analytical $z$-settling, 40-substep PI-PLL ODE inversion, 32-point Gauss–Chebyshev Tikhonov / Sader–Jarvis, and exact-Cholesky linear-operator Gaussian Process with fixed hyperparameters in source; runs 100% offline on CPU |
| **Synthetic analytical simulator** | Included in `src/mic_agent/` | MIT | Deterministic seed-based FM-AFM/STM forward dynamics + ground-truth $U(x,y,z)$ for `< 20 s` offline `make replay` |
| **Experimental CoPc/Au(111) HDF5** | Pinned upstream fetch (`artifacts/manifest.json` → `make fetch-eval`) | CC-BY-NC-4.0 | Zenodo `doi:10.5281/zenodo.25105350` (`CoPc_Current_FrequencyShift_clean.h5`, 286 MB, SHA-256 `44127717...a32398`), never redistributed |
| **External `TipVoxel` simulator** | Pinned upstream clone (`7e7827567af4ac62e67e88ad788c1be5f5c39daa`) | PolyForm-NC-1.0 | Cloned separately into `third_party/TipVoxel` for optional `make eval`, never vendored |
| **Online interactive dashboard** | Committed at `docs/dashboard/index.html` → [wong-ziyi.com/z2probe-mic3-afm-pes/](https://www.wong-ziyi.com/z2probe-mic3-afm-pes/) | MIT | Zero-CDN standalone HTML deployed via GitHub Pages (`.github/workflows/pages_dashboard.yml`) |

---

## Visual Walkthrough

Every animation below is generated purely from the MIT-licensed analytical FM-AFM/STM simulator:

| Mechanism: Scanner & PLL Lag Inversion | Strategy: H1 vs. H2 Sampling Trajectories |
| :---: | :---: |
| ![Dynamics deconvolution removing 15 ms z-settling and PI-PLL lag](docs/assets/dynamics_deconvolution.gif) | ![Adaptive sampling comparison showing far-field anchoring vs truncated-z GP](docs/assets/sampling_depth_tradeoff.gif) |
| *Analytical $z$-settling and 40-substep PI-PLL ODE inversion recover equilibrium $\Delta f(z)$ from fast 50 ms dwells (28.9%–62.0% synthetic total error cut).* | *Side-by-side 12.8 s acquisition comparing Full-depth adaptive XY (H2) with Adaptive-$z$ operator GP (H1) and 90% uncertainty bands.* |

![Illustrative blind-to-reveal Reviewer Dashboard workflow on the MIT analytical simulator](docs/assets/demo.gif)
*Illustrative blind-to-reveal Reviewer Dashboard workflow on the MIT analytical simulator (`make dashboard` generates the offline HTML summary at `runs/replay/dashboard.html`, and the full interactive online dashboard is published at [wong-ziyi.com/z2probe-mic3-afm-pes/](https://www.wong-ziyi.com/z2probe-mic3-afm-pes/)).*

---

## Main Findings

Supported benchmark tables below regenerate from `results/per_case_metrics.json` via `make verify-stats` (preliminary dynamics ablations, held-out interval coverage, and calibration multiplier $c$ are verified as stored summary blocks in `results/benchmark_summary.json`).

### 1. Held-Out Evaluation (12.80 s Equal-Dwell Budget, All Six Strategies Dynamics-Inverted)

Evaluated blind across $n = 20$ unseen synthetic surfaces (noisy and noise-free; 240/240 runs within force and stiffness safety bounds) and 16 held-out experimental CoPc/Au(111) tiles (64 withheld pixels, 0 boundary violations). Neither truncated-$z$ method met the composite acceptance criterion set before held-out evaluation (Holm-adjusted $P = 0.8695$ for both).

| Strategy | Synthetic Noisy $U_{\text{total}}$ Mean NRMSE ($n = 20$) | Synthetic Noisy $U_{\text{apex}}$ Mean NRMSE ($n = 20$) | 90% Prediction Interval Coverage ($c = 1.496$) | Experimental CoPc $\Delta f$ RMSE Full / Near (Hz, 16 tiles) |
| --- | :---: | :---: | :---: | :---: |
| Uniform grid (Tikhonov, baseline) | 0.0135 | 0.0731 | No interval | 0.1909 / 0.5911 |
| Uniform grid (Sader–Jarvis, baseline) | 0.0131 | 0.0716 | No interval | 0.1907 / 0.5905 |
| Random sampling (5-rep mean on CoPc) | 0.0151 | 0.0735 | No interval | 0.2100 / 0.6503 |
| **Full-depth adaptive XY (H2)** | 0.0142 | 0.0756 | No interval | **0.1709 / 0.5286** (10.5% cut) |
| Adaptive-$z$ parametric (H1) | 0.0145 | 0.0630 | No interval | 0.2659 / 0.8241 |
| Adaptive-$z$ operator GP (H1) | 0.0130 | **0.0489** | 98.66% ($U_{\text{apex}}$ 88.70%) | 0.2177 / 0.6741 |

- **Apex–bulk trade-off under far-field $z$-truncation (H1):** Adaptive-$z$ operator GP lowered noisy held-out $U_{\text{apex}}$ error by 31.94% on average across all 20 unseen surfaces, improving 17/20 vs. Uniform Tikhonov (bootstrap 95% CI [16.50%, 45.00%], unadjusted one-sided paired Wilcoxon $P = 0.00072$; 18/20 vs. Random, 31.91% mean cut, unadjusted $P = 0.00051$) with a raw $U_{\text{total}}$ mean of 0.0130 vs. 0.0135, while increasing paired per-surface $U_{\text{total}}$ error by 41.65% and bulk error > 5% on 12/20 surfaces (3/10 apex and 2/10 total wins on the $n = 10$ design set). Adaptive-$z$ parametric beat Uniform Tikhonov on 20/20 noise-free surfaces (75.3% total and 84.0% apex paired cuts) and achieved a 0.0145 noisy bulk mean (vs. 0.0156), while noisy error reached 0.0145 total / 0.0630 apex and bulk error increased > 5% on 8/20 surfaces.
- **Experimental CoPc/Au(111) transfer and acquisition speed (H2):** Full-depth adaptive XY achieved the lowest held-out experimental $\Delta f$ RMSE (0.1709 Hz full, 0.5286 Hz near; 10.5% below Uniform Tikhonov, with Uniform Sader–Jarvis at 0.1907 Hz) on one deterministic 16-tile run without uncertainty intervals, while its noisy synthetic error (0.0142 total, 0.0756 apex) sat slightly above Uniform Tikhonov (0.0135, 0.0731) and the preliminary 16-tile ordering was reversed (Uniform 0.1339 vs. Full-depth adaptive XY 0.1367 Hz). Both truncated-$z$ methods degraded held-out CoPc/Au(111) $\Delta f$ RMSE (0.2177 and 0.2659 Hz). On the $n = 10$ noisy design set, every strategy reached total NRMSE $\le 0.05$ (`10/10`), with median time 2.25 s (Adaptive-$z$ parametric), 2.40 s (Full-depth adaptive XY), 3.20 s (Adaptive-$z$ operator GP), and 4.80 s (Uniform grid).
- **Conservative 90% prediction intervals:** Across $n = 10$ calibration surfaces (970,610 grid points, counting zero-width $z = 29\text{ Å}$ far-zero points as uncovered), $c = 1.496$ yielded 89.9999% pooled $U_{\text{total}}$ coverage and flagged one outlier calibration surface (#28 at 9.60% coverage; leave-one-out $c$ in 1.000–1.627). On the 20 unseen surfaces, $U_{\text{total}}$ intervals over-covered conservatively at 98.66% ($U_{\text{apex}}$ 88.70%; 0% at the zero-width $z = 29\text{ Å}$ reference plane).

### 2. Prerequisite Dynamics Inversion and Conditioning Diagnostics ($n = 10$ Surfaces)

| Diagnostic | Baseline | Comparison | Measured Effect |
| --- | :---: | :---: | --- |
| Noise-free synthetic dynamics ($n = 10$ prelim.) | 0.0180 total (0.0230 apex) | 0.0065 total (0.0490 apex) | 61.95% paired total cut (10/10); unconstrained $p = 1$ raises apex error |
| Noisy synthetic dynamics ($n = 10$ prelim.) | 0.0265 total (0.0490 apex) | 0.0189 total (0.0854 apex) | 28.89% paired total cut (10/10); 9/10 vs. 10/10 separation passes |
| Drift + 2× $z$-lag ($n = 10$ prelim.) | 0.0456 total | 0.0315 total | 29.19% paired total cut (10/10); Uniform PLL phase rises 2.50× |
| Experimental CoPc preliminary (16 tiles) | 0.1488 Hz (raw) / 0.1749 ± 0.0250 Hz (random, $n = 5$) | 0.1339 Hz (Uniform) / 0.1367 Hz (H2) | 10.0% $\Delta f$ RMSE cut (7.25× far-field, 75.3× phase drop); both beat 5/5 random draws |
| High bulk cutoff $z \ge 11\text{ Å}$ ($n = 10$ design) | 0.0541 apex | 0.1281 apex | 137.0% apex error increase from noisy far-field extrapolation |
| Exact-bulk decomposition ($n = 10$ design) | 0.0541 apex / 0.0130 total | 0.0216 apex / 0.0038 total | 60.1% apex / 70.7% total group-mean reduction isolating bulk conditioning |

### 3. Out-of-Model Stress Diagnostics ($n = 10$ Design Surfaces per Regime)

| Stress Perturbation ($U_{\text{total}}$ / $U_{\text{apex}}$ Mean NRMSE) | Adaptive-$z$ Parametric | Adaptive-$z$ Operator GP | Uniform (Tikhonov) | Physical Diagnostic |
| --- | :---: | :---: | :---: | --- |
| Non-Morse Yukawa + $r^{-6}$ ($\lambda_Y = 0.35\text{ Å}$) | 0.1152 / 0.6763 (9/10 force safe; surface #19 6.648 nN > 5 nN) | 0.0249 / 0.0729 (10/10 safe) | 0.0145 / 0.0475 | Parametric Morse breaks; GP stays force-safe |
| Bulk law mismatch ($p = 2$ + electrostatic) | 0.0358 / 0.0700 | 0.0219 / 0.1738 | 0.0233 / 0.1450 | Gauge-sensitive bulk–apex shift |
| Drift + 2× $z$-lag ($\tau_z = 30\text{ ms}$) | 0.0169 / 0.0638 (43.9% total cut vs. Uniform) | 0.1704 / 0.3608 | 0.0301 / 0.0446 | GP degrades 5.7× total / 8.1× apex; Uniform PLL phase rises 0.003414 to 0.008340 rad (2.443×) |

---

## Architecture and Developer Reference

```mermaid
flowchart LR
    S[("Analytical Simulator or<br/>External TipVoxel + CoPc")]:::data --> P["Isolated Subprocess<br/>(python -I -B)"]:::hidden
    P -- "commanded (x,y,z), dwell, df, I, A, phase" --> D["Analytical Z-Settling & Numerical<br/>PI-PLL Inversion (40 substeps / 50 ms)"]:::code
    D --> I["Amplitude-Aligned Inversion<br/>Tikhonov / Sader-Jarvis / Operator GP"]:::code
    I --> B["Apex-Bulk Separation<br/>Joint vdW / Bare-Au Gauge"]:::code
    B --> G{"Budget < 12.8 s?"}:::gate
    G -- "next (x,y,z) command" --> P
    G -- "budget complete" --> R(["3D Total, Apex & Bulk PES<br/>+ GP 90% Prediction Intervals"]):::result
    D -. "observation-only diagnostic" .-> A[/"PLL Phase-Residual<br/>Lag Shift Diagnostic"/]:::stop
    P -. "scores against hidden truth<br/>after episode ends" .-> R

    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef code fill:#f6f8fa,stroke:#57606a,color:#24292f
    classDef gate fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef result fill:#dafbe1,stroke:#1a7f37,color:#0b3d17
    classDef stop fill:#ffebe9,stroke:#cf222e,color:#67060c
    classDef hidden fill:#fbefff,stroke:#8250df,color:#3e1f79
```

### Strategy Labels and Code Identifiers

| Paper / Figure Name | Code Identifier | Primary Module |
| --- | --- | --- |
| Uniform grid (Tikhonov) | `uniform_4x4_tik` | `src/mic_agent/afm_3_5_baseline.py` |
| Uniform grid (Sader–Jarvis) | `uniform_4x4_sj` | `src/mic_agent/afm_3_5_baseline.py` |
| Random sampling | `random_16_tik` | `src/mic_agent/afm_3_5_baseline.py` |
| Full-depth adaptive XY | `coarse_to_fine_physics` | `src/mic_agent/afm_3_5_baseline.py` |
| Adaptive-$z$ parametric | `adaptive_z_physics` | `src/mic_agent/afm_3_5_adaptive_physics.py` |
| Adaptive-$z$ operator GP | `physics_gp_adaptive_z` | `src/mic_agent/afm_3_5_adaptive_gp.py`, `afm_3_5_adaptive_gp_model.py` |

### Key Package Components

- **CLI entry points:** 3D PES reconstruction (`scripts/reconstruct_3d_pes.py`, saving `pes_3d_fields.npz` with ground truth, four reconstructed total/apex/bulk volumes, and GP total-potential 90% half-width key `physics_gp_pi90_halfwidth_total_ev`), statistical verifier (`scripts/recompute_benchmark_stats.py`), offline HTML summary dashboard (`scripts/build_review_dashboard.py`), and SHA-256 artifact fetcher (`scripts/fetch_artifacts.py`).
- **Core MIT library:** Solver, analytical simulator, subprocess isolation (portable `forkserver` with automatic `spawn` fallback), scoring, statistics, stress, and real-data adapters under `src/mic_agent/` (optional `h5py` lazy-imported for external HDF5 files).
- **Published deliverables:** 2-page PDF (`submission/challenge_3_5/summary_2page.pdf`), figures (`submission/challenge_3_5/figures/`), 2-minute narration script and captions (`submission/challenge_3_5/`), and benchmark scalar archives (`results/benchmark_summary.json`, `results/per_case_metrics.json`).

---

## Physical Scope and References

- **Physical domain:** Reconstructs above-surface tip–sample interaction potentials across 0.1–29.0 Å (NRMSE = RMS error divided by ground-truth RMS over the 31 × 31 × 101 grid). Synthetic benchmarks model smooth short-range Morse wells ($z_{\text{eq}} \le 0.02\text{ Å}$ below the 0.1 Å sampling floor; synthetic seed 0 apex minimum ~-204.6 meV) plus power-law van der Waals backgrounds without repulsive tip buckling.
- **Experimental CoPc/Au(111) scope:** The Zenodo dataset supplies equilibrium $\Delta f$ and $I$ over relative height $z$ ($z_{\text{far}} = 29.0\text{ Å}$, nominal cantilever stiffness $k = 2080.0\text{ N/m}$); experimental benchmark trials replay these equilibrium curves through the simulated `TipVoxel` scanner and PI-PLL dynamics on a 128-pixel masked copy (64 withheld pixels per 16-tile split). Evaluations therefore compare masked $\Delta f$ accuracy alongside five potential-gauge references (held-out Uniform Tikhonov minima: $U_{\text{apex}}$ of -0.25, -30.55, and -68.54 meV for $p = 1$, $p = 2$, and four-site bare-Au(111) subtraction consistent with the published < 160 meV experimental scale; $U_{\text{total}}$ of -0.880 and -0.960 eV for shifted and unshifted Sader–Jarvis).
- **Evaluation & compute scope:** Hyperparameters for the two truncated-$z$ solvers were selected on $n = 10$ design surfaces ($\le 3$ configurations each) after separate synthetic development; held-out synthetic (240), calibration (10), and experimental (10) seeds were generated independently inside isolated subprocesses, and stress runs (180) reused the 10 design surfaces. Per-method solver compute stayed within 600 s across all tracks (for example, 458.7 CPU-s / 459.8 wall-s for operator GP design plus stress, excluding 187.9 s subprocess overhead across six methods in the 405.7 s stress sweep).

### References

- Sader & Jarvis, *Appl. Phys. Lett.* 84, 1801 (2004); Welker, Illek, & Giessibl, *Beilstein J. Nanotechnol.* 3, 238 (2012)
- Sader et al., *Nat. Nanotechnol.* 13, 1088 (2018); Huber et al., *J. Chem. Phys.* 152, 164702 (2020); Laflamme, Guner, & Dagdeviren, *J. Phys. Chem. Lett.* (2025)
- Wagner, *J. Appl. Phys.* 125, 044301 (2019)
- Albers et al., *Nat. Nanotechnol.* 4, 307 (2009); Wang, Zahl, Wang, Altman, & Schwarz, *ACS Nano* (2024) & *J. Phys. Chem. Lett.* (2025)
- Ziatdinov et al., *ACS Nano* 16, 13492 (2022)

## Licence

All code, tests, figures, animations, scalar archives, and the analytical simulator in this repository are released under the **MIT License** (`Copyright (c) 2026 Okayama University`). External `TipVoxel` (`PolyForm Noncommercial 1.0.0`) and Zenodo `CoPc/Au(111)` (`CC-BY-NC-4.0`) remain at their upstream repositories and are fetched separately by end users under their respective licences.
