<div align="center">

# Exposing and Avoiding the Accuracy–Calibration Trap in Nonlinear 3D Microscope Column Inversion

**Physics-informed Bayesian 3D ray tracing, Fisher optimal experimental design, hysteresis-paired sweeps, and split-calibrated uncertainty across Level 1 (18 parameters), Level 2 (33 parameters), and Level 3 (52 parameters) in under 1.8% of the imaging budget**

Machine Learning for Microscopy Hackathon 3 (MLM3) · Challenge 2.4 · **Team Z² Probe**  
Kun Zhao *(Team Leader; Department of Oral Rehabilitation and Regenerative Medicine)* & Ziyi Wang *(Department of Advanced International and Information Dentistry)*  
Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan

[![License: MIT (own code)](https://img.shields.io/badge/license-MIT%20(own%20code)-2da44e)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12%20(tested)%20%7C%20%3E%3D3.10-3776ab)](pyproject.toml)
[![Detailed Online Dashboard](https://img.shields.io/badge/dashboard-live-8250df)](https://www.wong-ziyi.com/z2probe-mic3-column-inversion/)
[![Release v1.1.0](https://img.shields.io/badge/release-v1.1.0-0969da)](https://github.com/wong-ziyi/z2probe-mic3-column-inversion/releases/tag/v1.1.0)

[**2-Page Report PDF**](https://github.com/wong-ziyi/z2probe-mic3-column-inversion/releases/download/v1.1.0/Z2Probe_Challenge_2.4_Report.pdf) · [**Detailed Online Dashboard**](https://www.wong-ziyi.com/z2probe-mic3-column-inversion/) · [**2-Minute Video (YouTube)**](https://youtu.be/vDgrzVl7l5I) · [Quick Start](#quick-start-reproduce-expected-outputs) · [Results](#results-on-60-unseen-columns-levels-13) · [Dependencies & Model Weights](#environment-dependencies-and-model-weights)

</div>

---

## Discovery Summary and Challenge Outputs

Calibrating an electromagnetic microscope column whose as-built lenses depart from optical blueprints by millimeters exposes an unexpected **accuracy–calibration trap**. Pairing smooth C¹ 19-ray 3D relativistic physics with Bayesian MAP inference, Fisher optimal experimental design (OED) on Levels 1–2, calibration-selected paired hysteresis sweeps on Level 3, beam-current fusion, and conformal-style split calibration — requiring no offline pretraining dataset or heavy neural checkpoints (only three learned calibration scalars) — completes **all three challenge levels across 60 unseen columns** on the simulated 300 keV digital twin:

1. **Optical caustics defeat linear and paraxial shortcuts, whereas smooth 3D ray tracing scales from 18 to 52 parameters.** One linearized step triples axial error (`1.447 → 4.391 mm`, score `0.220`), and paraxial replica bounds match only `8/18` Level 1 (`8/6/4`; camera-only `0/7/11`), `17/33` Level 2, and `34/52` Level 3 reference labels (camera-only L3 `7/15/30`). Smooth C¹ Hermite-tapered 3D RK4 propagation matches the 512-ray blueprint tracer to **`13.46 nm`** on Level 2 and **`14.66 nm`** on Level 3 (`2.75 nm` perturbed; `1.04×10⁻⁵` beam-current agreement; `0/30` hysteresis direction mismatches, `1.43×10⁻⁹ T`), matches `18/18` L1 and `31/33` L2 reference labels (`35/16/1` on our `1.77%` L3 schedule), and lifts unseen scores from `0.402 → 0.895` (Level 1, `1.32%`), `0.433 → 0.877` (Level 2, `1.65%`), and `0.387 → 0.782` deployed / `0.797` Fisher comparator (Level 3, `1.77%`), with **all 60/60 unseen columns above our 0.50 reporting threshold**.
2. **The Accuracy–Calibration Trap (`H1` vs. `H2`) and Two Diagnosed Failure Regimes.** On 20 unseen Level 1 columns (`1.32%` budget), closed-loop active probing (**H1**) leads raw geometry (`0.325 mm` axial error, **43.1%** below fixed sweeps; `0.936` accuracy, `0.919` raw score). However, on calibration Column 29 partial-data refits selected a high-excitation double-crossover caustic block (chi-squared per valid residual `1983.3`; fixed sweep raw score `0.956` on the identical column), pushing the pooled nearest-rank 95th-percentile residual ratio (rank 171 of 180; maximum `106.4`) **6.4×** above leave-one-out (`3.711 → 23.836`, **7.2×** static Fisher's `3.319`; finite-sample calibration leverage, Lei et al., 2018; Angelopoulos & Bates, 2023), dropping calibrated score to **0.831** so **H1** did not survive split calibration (**Regime I**). Open-loop static Fisher (**H2**) ranked first on Level 1 (**0.895**, `0.447 mm` axial error, **21.7%** below fixed sweeps `0.571 mm`, `3.8×` below blueprint; paired 95% CI `−0.116 to +0.353 mm`, `10/20` wins) and Level 2 (**0.877**, `99.7%` coverage). 3D RK4 Fisher eigendecomposition exposes **Regime II**, a collective sliding-column axial translation mode (`|cos| = 0.992` on specimen-out Level 2 frames; `0.948` Level 1), lifted **7.6×** by 4 specimen frames on Level 2; on Level 3, extending the 126-frame low-magnification design (`1` specimen frame, `|cos| = 0.889`) with 24 high-magnification frames including 7 specimen anchors lifts the weakest eigenvalue **4.72×** (`|cos| → 0.506`; **3.22×** over the 142-frame specimen-out design, `|cos| = 0.859`), explaining converged local minima on Level 1 Column 30 (`1.748 mm`, chi-squared per valid residual `0.80`) and Level 2 Column 143 (`1.93 mm`, `4.65` vs. fixed `4.63`).
3. **Physics-guided Level 3 compression, calibration-driven arm selection, and realized identifiability gap.** Embedding collective axial scans, 7 specimen anchors, `log(beam_current_A)` aperture-transmission fusion (collapsing `c1_lens` hysteresis Cramér–Rao ratio **7.2×**, `0.713 → 0.099`), and paired UP/DOWN sweeps compressed Level 3 calibration multipliers to `1.007–1.589`. On 10 Level 3 calibration columns, pre-specified calibration selection (`bench/COLUMN_2_4_PROTOCOL.md`) promoted the balanced multi-tier sweep (`0.805`, scale **`1.007`**, `0/10` low-count frames) over nominal Fisher (`0.778`, scale `1.589`, `9/10` low-count frames) before unseen testing, reaching **0.782** calibrated (**20/20 > 0.50**, `0.00055` hysteresis MAE `5.2×` below blueprint, `0.360` upstream MAE `2.1×` below blueprint) alongside `0.797` for the Fisher comparator (`97.1%` coverage). Across all levels, realized identifiability trails idealized Cramér–Rao bounds (`18/0/0 → 12.1/4.6/1.3` L1, `33/0/0 → 18.1/6.7/8.2` L2, `35/16/1 → 22.6/19.1/10.3` L3), and exploratory fourfold exposure reduction (`0.0025 s`, Level 1 design `n = 10`) shifts scores under `0.001`.

<p align="center">
  <img src="assets/gif1_column_ray_caustics.gif" alt="300 keV 19-ray 3D trajectories crossing optical caustics and converging to calibrated parameter intervals across Levels 1 to 3" width="88%">
</p>

### Challenge 2.4 Expected Outputs (`solve.py`)

Challenge 2.4 requests blind recovery of hidden as-built parameters for a simulated **Titan 300 keV TEM** using only free-lens-control calls (`set_lens`, `set_deflector`, `set_specimen`, `set_ht_offset`, `reset`, `acquire`). For every level (`L1`, `L2`, `L3`) and seed, `solve.py` writes one submission JSON containing:

1. **`estimates`:** every hidden parameter as `[value, 1-sigma]` (positions in mm, Glaser half-widths in mm, gains, deflector rotations in degrees, condenser aperture height, and 9 magnetic lens hysteresis parameters),
2. **`identifiability`:** per-parameter tier (`well` if ratio r < 0.10, `coarse` if 0.10 ≤ r < 0.50, `not` if r ≥ 0.50, where r is calibrated uncertainty divided by prior standard deviation),
3. **`acquisitions`:** weighted full acquisitions under `max(1, floor(t_exp / 5.0)) / sqrt(binning)` (budget `3,000.0`, lower cost breaks ties).

Scores weight parameter accuracy by 60% and ±2σ interval quality by 40% (`0.6 : 0.4`). All three levels (**18 parameters at Level 1**, **33 parameters at Level 2**, and **52 parameters at Level 3**) run end-to-end via `solve.py` with atomic startup/deadline fallback in under `1 s`.

```json
{
  "team": "Z2 Probe", "level": "L3", "seed": 210, "images": 150, "acquisitions": 53.033, "seconds": 452.6,
  "estimates": {"c1_lens": {"z_mm": [537.01, 1.49], "hysteresis": [0.00499, 0.00019]}, "diffraction_lens": {"z_mm": [1062.97, 0.61], "gain": [1.0078, 0.0027]}},
  "identifiability": {"c1_lens.z_mm": "not", "c1_lens.hysteresis": "well", "diffraction_lens.z_mm": "coarse", "diffraction_lens.gain": "well"}
}
```
*(Excerpt directly from our live fresh-clone HTTP `solve.py --level L3 --seed 210` replay against `mlm3.column_oracle.server` [score `0.824`, accuracy `0.828`, interval `0.817`, tiers `22/17/13`, all 52 tiers matching the calibrated `σ / prior_σ` threshold rule under `mlm3.column_oracle.score`]; archived earlier receipt `280.2 s`, `0.824` [accuracy `0.829`, interval `0.818`] is preserved in `bench/results/2026-12-17-column-2-4-solve-http-smoke-l3/http_smoke_receipt.json` alongside Level 1 and Level 2 receipts.)*

---

## Quick Start: Reproduce Expected Outputs

### 1. Fast Offline Replay, Verification & Unified Dashboard (CPU only, `< 20 s` after install)

```bash
git clone https://github.com/wong-ziyi/z2probe-mic3-column-inversion.git
cd z2probe-mic3-column-inversion
python -m venv .venv && source .venv/bin/activate
make install        # pip install -e ".[test]" (CPU only; no large checkpoints to download)
make replay         # solve.py --help + rebuild unified 6-tab offline dashboard into runs/replay/dashboard.html (< 5 s)
make verify-stats   # verify all 48 L1/L2/L3 headline numbers + lockfile parity + fail-closed mutation checks (< 1 s)
make test           # full offline pytest suite (238 passed, 6 optional skipped, 0 failed)
```

`make dashboard` rebuilds the unified, 6-tab standalone HTML dashboard into `runs/replay/dashboard.html` so local replays keep `git status` clean. Single-level diagnostics remain available via `python scripts/build_column_2_4_dashboard.py --results <results.json> --out <dest.html>`.

### 2. Run `solve.py` Against a Local Column Server (Levels 1, 2, and 3 · Optional External Simulator)

Use **two terminals** with the external simulator installed (`MLM3_Challenges` + `EDMORE`, `export EDMORE=/path/to/EDMORE`; `mlm3.column_oracle.server` re-exports `tem_twin3.column_oracle.server`, so either module name works). `solve.py` accepts any non-negative organizer seed (including the Challenge README example `--seed 3` and secret seeds `≥ 1000`), completing in ~`200–450 s` (`< 10%` of the `5,400 s` / `1.5 h` limit) depending on host load.

**Terminal 1 — start the foreground column server (one server per level & seed):**
```bash
export EDMORE=/path/to/EDMORE
export PYTHONPATH=/path/to/MLM3_Challenges
python -B -m mlm3.column_oracle.server --level L1 --seed 11  --host 127.0.0.1 --port 8790 --budget 3000
# Or Level 2 (seed 110, port 8791) / Level 3 (seed 210, port 8792) / official example (--level L1 --seed 3)
```

**Terminal 2 — run `solve.py` (with `EDMORE`/`MLM3_Challenges` importable for `ColumnClient`) and score practice seeds:**
```bash
export EDMORE=/path/to/EDMORE
export PYTHONPATH=/path/to/MLM3_Challenges
# Level 1 (seed 11: score 0.905, 1.32% budget; archived receipt 201.4 s / fresh replay 244.9 s)
python solve.py --level L1 --seed 11 --url http://127.0.0.1:8790 --out runs/L1_11.json --team "Z2 Probe"
python -B -m mlm3.column_oracle.score runs/L1_11.json

# Level 2 (seed 110: score 0.892, 1.65% budget; archived receipt 230.9 s / fresh replay 208.1 s)
python solve.py --level L2 --seed 110 --url http://127.0.0.1:8791 --out runs/L2_110.json --team "Z2 Probe"
python -B -m mlm3.column_oracle.score runs/L2_110.json

# Level 3 (seed 210: score 0.824, 1.77% budget; archived receipt 280.2 s / fresh replay 452.6 s)
python solve.py --level L3 --seed 210 --url http://127.0.0.1:8792 --out runs/L3_210.json --team "Z2 Probe"
python -B -m mlm3.column_oracle.score runs/L3_210.json
```

*(Note: when passing a custom `--policy` callable that is not one of the built-in level arms, `solve.py` inherits the level-default calibration multiplier from `src/mic_agent/column_calibration_locked.json` unless an alternative table is provided via `--calibration-file`; `--calibration-factor` checks the expected calibration factor and rejects mismatches.)*

---

## Visual Walkthrough of Mechanisms and Results

| Physical Bottleneck & 3-Level Scaling | Per-Column L1–L3 Trajectories & CRB Step-Down | Offline Replay & 6-Tab Interactive Dashboard |
| :---: | :---: | :---: |
| <img src="assets/gif2_accuracy_calibration_trap.gif" alt="Accuracy-Calibration Trap and three-level scaling animation" width="100%"> | <img src="assets/gif3_l1_l2_trajectories_crb.gif" alt="Levels 1 to 3 trajectories and Cramér-Rao step-down" width="100%"> | <img src="assets/gif4_replay_dashboard.gif" alt="Offline replay and unified interactive dashboard walkthrough" width="100%"> |

---

## Results on 60 Unseen Columns (Levels 1–3)

All scores come from isolated blind evaluation on the **simulated 300 keV EDMORE/`emtwin` digital twin**; physical microscope transfer remains future experimental work. Across **60 unseen test columns** (internally held-out practice seeds `30–49`, `130–149`, and `230–249`, 20 per level; 200 total unseen arm runs completed with zero crashes — organizer secret seeds `≥ 1000` are evaluated separately), deployed physics-informed Bayesian 3D RK4 solvers scored above `0.50` on **all 60/60 columns** using **1.32%** (Level 1), **1.65%** (Level 2), and **1.77%** (Level 3) of the `3,000`-acquisition budget.

### Level 1: Projection System (18 Parameters · 112 Binned Frames = 39.60 Acquisitions = 1.32%)

| Method (0.01 s, 8×8 binning) | Design (n = 10) | Calibration (n = 10, scale) | Unseen Score (n = 20) | Raw Total / Accuracy / Axial Error | ±2σ Coverage (Min) | Identifiability (Well / Coarse / Not) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blueprint baseline (0 acquisitions) | 0.434 / 1.447 mm | 0.432 (1.000) | 0.402 | 0.402 / 0.341 / 1.683 mm | 96.9% (88.9%) | 0.0/0.0/18.0 |
| Linear one-step *(design only)* | 0.220 / 4.391 mm | — | — | — | — | — |
| Fixed sweep *(baseline)* | 0.937 / 0.297 mm | 0.886 (3.044) | 0.883 | 0.887 / 0.900 / 0.571 mm | 94.4% (22.2%) | 11.8/3.9/2.4 |
| **Static Fisher (H2, *deployed*)** | 0.948 / 0.222 mm | **0.899** (3.319) | **0.895** | 0.901 / 0.915 / 0.447 mm | 92.5% (22.2%) | **12.1/4.6/1.3** |
| Active probing (H1) | 0.949 / 0.232 mm | 0.785 (23.836) | 0.831 | **0.919** / **0.936** / **0.325 mm** | 99.7% (94.4%) | 1.1/10.6/6.3 |
| Kernel-ridge hybrid *(design only)* | 0.945 / 0.262 mm (10/10) | — | — | — | — | — |

On unseen Level 1 columns, active probing (**H1**) lowered raw axial error **43.1%** below fixed sweeps (`0.571` to `0.325 mm`; paired 95% CI `0.049–0.449 mm`; `15/20` wins; `0.936` accuracy, `0.919` raw total). However, on calibration Column 29 partial-data refits chased a double-crossover caustic block (chi-squared per valid residual `1983.3`; fixed sweep scored `0.956`), pushing the pooled nearest-rank 95th-percentile residual ratio (rank 171 of 180; maximum `106.4`) **6.4×** above leave-one-out (`3.711 → 23.836`, **7.2×** static Fisher's `3.319`), dropping calibrated score to `0.831` so **H1** did not survive split calibration. Fixed from calibration before any unseen score was inspected (replacing the original active-probing default), open-loop static Fisher (**H2**, scale `3.319`) led calibrated scoring at **0.895** (median `0.919`, all 20 above `0.50`, `11/20` converged, axial error `0.447 mm`, **21.7%** below fixed sweeps, paired 95% CI `−0.116 to +0.353 mm`, `10/20` wins, width `0.0084 mm`, gain `0.0011`, rotation `0.135°`), winning `12/20` total and `17/20` interval scores over fixed sweeps (`0.883`). Identifiability steps down from `18/0/0` idealized Cramér–Rao bounds to `14.9/3.1/0.0` uncalibrated Laplace and `12.1/4.6/1.3` after split calibration.

### Level 2: Projection, Objective & Condenser (33 Parameters · 140 Binned Frames = 49.50 Acquisitions = 1.65%)

Paraxial replica bounds matched only `8/18` Level 1 (`8/6/4`), `17/33` Level 2, and `34/52` Level 3 reference labels (camera-only paraxial `0/7/11` on Level 1 and `7/15/30` on Level 3, while lifting Level 3 well-identified parameters from `7` to `13` with aperture current and paired sweeps, vs. `3` single-sweep). Smooth 3D RK4 matches the reference tracer at blueprint geometry (512 launch rays/setting) to **13.46 nm** specimen (`4.12 µrad` tilt, `7.21 µm` camera) and yields **33/0/0** idealized Cramér–Rao labels (`31/33` exact reference matches; reference `31/2/0`).

| Method (49.50 acquisitions except blueprint) | Design (n = 10) | Calibration (n = 10, scale) | Unseen Score (n = 20) | Raw Total / Accuracy / Axial Error | ±2σ Coverage (Min) | Identifiability (Well / Coarse / Not) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blueprint baseline (0 acquisitions) | 0.417 / 1.543 mm | 0.411 (1.000) | 0.433 | 0.433 / 0.393 / 1.480 mm | 97.1% (93.9%) | 0.0/0.0/33.0 |
| Fixed sweep *(baseline)* | 0.858 / 0.881 mm | 0.835 (3.230) | 0.857 | 0.876 / 0.883 / 0.614 mm | 98.2% (72.7%) | 18.1/6.4/8.5 |
| **Static Fisher (H2, *deployed*)** | 0.876 / 0.783 mm | **0.847** (2.913) | **0.877** | **0.899** / **0.902** / **0.497 mm** | 99.7% (93.9%) | **18.1/6.7/8.2** |

Deployed open-loop static Fisher (multiplier `2.913`, two lowest leave-one-out scales `1.650` and `1.934`, full range `1.650–3.146`; `10/10` exact order invariance at `0.000 mm`) reached **0.877** calibrated (median `0.892`, range `0.736–0.939`, all 20 above `0.50`, `13/20` converged, `0.497 mm` axial error [median `0.317 mm`, `3.0×` below blueprint `1.480 mm`], `0.0185 mm` width, `0.00201` gain, `0.035°` rotation), edging fixed sweeps (`0.857`) on `13/20` total and `16/20` interval scores. Identifiability steps down from `33/0/0` idealized bounds to `22.1/10.9/0.0` uncalibrated and `18.1/6.7/8.2` calibrated.

### Level 3: Full 52-Parameter Column with Hysteresis & C2 Aperture (150 Binned Frames = 53.03 Acquisitions = 1.77%)

At blueprint geometry (512 launch rays/setting), the Level 3 smooth 3D RK4 propagator matches the reference tracer to **14.66 nm** nominal (`2.75 nm` perturbed, `1.04×10⁻⁵` beam-current relative error, `0/30` hysteresis direction mismatches, `1.43×10⁻⁹ T` max field difference), fuses `log(beam_current_A)` to collapse C1 lens hysteresis Cramér–Rao ratio **7.2×** (`0.713 → 0.099`), achieves `35/16/1` idealized Cramér–Rao labels (reference `37/10/5`), and extends the 126-frame low-magnification design (`1` specimen frame, `|cos| = 0.889`) with 24 high-magnification frames including 7 specimen anchors to lift the weakest Fisher eigenvalue **4.72×** (`0.237 → 1.116`, `|cos|` `0.889 → 0.506`; **3.22×** over the 142-frame specimen-out design, `|cos| = 0.859`, `10/10` exact order invariance `0.000 mm`, `0` residual identities).

| Method (53.03 acquisitions except blueprint) | Design (n = 10) | Calibration (n = 10, scale) | Unseen Score (n = 20) | Raw Total / Axial / Hyst MAE | ±2σ Coverage (Min) | Identifiability (Well / Coarse / Not) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blueprint baseline (0 acquisitions) | 0.393 / 1.439 mm | 0.383 (1.102) | 0.387 | 0.392 / 1.569 mm / 0.00286 | 95.4% (90.4%) | 0.0/0.0/52.0 |
| **Fixed sweep (*deployed via calibration*)** | 0.792 / 0.822 mm | **0.805** (1.007) | **0.782** | 0.782 / 1.042 mm / 0.00055 | 88.9% (53.8%) | **22.6/19.1/10.3** |
| Static Fisher *(comparator)* | 0.830 / 0.770 mm | 0.778 (1.589) | 0.797 | **0.811** / **0.893 mm** / **0.00047** | 97.1% (69.2%) | 20.3/16.4/15.4 |

On 10 Level 3 calibration columns, nominal static Fisher triggered low-count frames on `9/10` columns and Regime I/II tails on Columns 225–226 (`0.778`, scale `1.589`, leave-one-out `1.437–1.637`), so our pre-specified calibration rule (`bench/COLUMN_2_4_PROTOCOL.md`) promoted the balanced multi-tier 3D-RK4 sweep (**`0.805`**, scale **`1.007`**, leave-one-out `1.000–1.065`, `0/10` low-count frames) before opening unseen Columns 230–249. On **20 unseen Level 3 columns**, the deployed sweep scored **0.782** calibrated (median `0.820`, range `0.547–0.864`, all **20/20 > 0.50**, `16/20` converged, `0` time-capped stages, `1.042 mm` axial [median `0.770 mm`], `0.00055` hysteresis MAE [`5.2×` below blueprint], `0.360` upstream norm MAE [`2.1×` below blueprint], `22.6/19.1/10.3` calibrated tiers, winning `11/20` calibrated totals and `14/20` calibrated intervals). Comparator L3 static Fisher reached `0.797` calibrated (`97.1%` coverage, `20.3/16.4/15.4`, `20/20 > 0.50`, `18/20` converged, with 2 stages stopped at the time limit under concurrent host load on Columns 230 and 231 while completing all `150` frames; paired raw ΔTotal `+0.030`, 95% CI `−0.001 to +0.066`), reported side-by-side without post-hoc arm switching.

### Exploratory Fourfold Reduced-Exposure Check (0.0025 s · Level 1 Design Columns, n = 10)

| Method (0.0025 s, 39.60 acquisitions) | 0.0025 s Raw Score | 0.01 s Baseline Score | 0.0025 s Axial Error | 0.0025 s Raw ±2σ Coverage |
| --- | ---: | ---: | ---: | ---: |
| Fixed sweep | 0.937 | 0.937 | 0.300 mm | 86.7% |
| Static Fisher *(deployed)* | 0.948 | 0.948 | 0.229 mm | 88.9% |
| Active probing | 0.948 | 0.949 | 0.237 mm | 90.6% |

Reducing exposure fourfold on ten Level 1 design columns (`1.56×10⁷` mean electrons/frame, zero clipped frames) shifted mean scores by less than `0.001`, indicating optimization error outweighs shot noise within this `8×8`-binned regime.

---

## Method Architecture and Official CLI Verification

```mermaid
flowchart LR
    O[("Simulated 300 keV TEM Column<br/>(Local HTTP ColumnClient · L1/L2/L3)")]:::data --> M["Open-Loop Multi-Tier / Fisher Schedule<br/>(L1: 112 · L2: 140 · L3: 150 frames + log I)"]:::code
    M --> F["19-Ray Smooth 3D Relativistic<br/>Forward Model + Hysteresis Tracker"]:::code
    F --> S["Damped Gauss-Newton + Axial Shift Scan<br/>(L1/L2 Fisher · L3 Balanced Sweep)"]:::code
    S --> C["Apply Split-Calibrated Scale<br/>(L1: 3.319 · L2: 2.913 · L3: 1.007)"]:::gate
    C --> R(["Estimates, Calibrated 1σ &<br/>well / coarse / not Tiers (60/60 > 0.50)"]):::result
    H[["Isolated Evaluator<br/>(Hidden Column Truth)"]]:::hidden -. "scores only after run ends" .-> R

    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef code fill:#f6f8fa,stroke:#57606a,color:#24292f
    classDef gate fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef result fill:#dafbe1,stroke:#1a7f37,color:#0b3d17
    classDef hidden fill:#fbefff,stroke:#8250df,color:#3e1f79
```

Tested against a local HTTP instance of `mlm3.column_oracle.server` (re-exporting `tem_twin3.column_oracle.server`), `solve.py` completed all three levels end-to-end well under the `5,400 s` (`1.5 h`) per-seed limit:
- **Level 1** (seed 11): `39.598` acquisitions (`1.32%`), score **`0.905`** (`12/6/0`, all 18 tiers match the calibrated `σ / prior_σ` rule; archived receipt `201.4 s` with `2.52e-8` parity vs. `--local`, fresh-clone replay `244.9 s`).
- **Level 2** (seed 110): `49.497` acquisitions (`1.65%`), score **`0.892`** (`18/4/11`, all 33 tiers match the calibrated `σ / prior_σ` rule; archived receipt `230.9 s`, fresh-clone replay `208.1 s`; prior isolated run scored `0.882`, traced to a `0.26%` multi-start residual tie along the sliding-column valley shifting only axial uncertainties while lens gains matched `0.999×–1.016×`).
- **Level 3** (seed 210): `53.033` acquisitions (`1.77%`), score **`0.824`** (`22/17/13`, all 52 tiers match the calibrated `1.007×` `σ / prior_σ` rule; archived receipt `280.2 s`, fresh-clone replay `452.6 s`), plus **`0.957 s`** L3 Seed 210 short-deadline fallback (`0.402`, `0` acquisitions) alongside the `0.297 s` L2 Seed 110 fallback (`0.416`).

---

## Environment, Dependencies, and Model Weights

| Component / Package | Tested Version | Role | License |
| --- | --- | --- | --- |
| **Learned Parameters / Model Weights** | **3 split-calibrated scalars (`0` large neural checkpoints)** | Lightweight physics-informed Bayesian 3D RK4 solvers (Levels 1–3) require no offline pretraining; learned calibration multipliers (`3.319` L1, `2.913` L2, `1.007` L3) live in [`src/mic_agent/column_calibration_locked.json`](src/mic_agent/column_calibration_locked.json) | MIT |
| Python | 3.12 (tested on 3.12.9 & 3.12.13, Linux x86_64) | Runtime (`>=3.10` in [`pyproject.toml`](pyproject.toml)) | PSF |
| `numpy` | 2.5.5 | Array math, ray quadrature, Fisher matrices | BSD-3-Clause |
| `scipy` | 1.18.1 | Linear algebra, Schur complements, optimization | BSD-3-Clause |
| `numba` | 0.68.1 | JIT-accelerated 19-ray 3D RK4 propagators (Levels 1–3) | BSD-2-Clause |
| `jsonschema` | 4.26.0 | Submission and tool schema validation in `solve.py` | MIT |
| `matplotlib` | 3.11.2 | Optional figure generation | PSF-based |
| `pytest` *(optional `[test]`)* | 9.2.0 | Offline adapter, L2/L3 RK4, stats, and dashboard tests | MIT |
| External Simulator *(optional)* | `EDMORE@82263a15`, `MLM3_Challenges@7043f1dd`, `pyyaml 6.0.5` | Full local simulator reproduction only (installed separately, never vendored) | Apache-2.0 (simulators); MIT (`pyyaml`) |

---

## Scope and Empirical Boundaries

1. **Simulated digital-twin scope:** All evaluations run on the simulated 300 keV EDMORE/`emtwin` digital twin. Physical Titan 300 or JEOL columns introduce detector point-spread functions, thermal drift, and minor-loop hysteresis requiring future hardware validation.
2. **Finite-sample confidence intervals and calibration selection variance:** Fisher-vs-fixed paired raw score 95% confidence intervals span zero at `n = 20` (Level 1 static vs. fixed: `−0.039` to `+0.059` score, `−0.116` to `+0.353 mm` axial; Level 2: `−0.018` to `+0.059` raw score, `−0.140` to `+0.346 mm` axial, with `13/20` calibrated total wins, two-sided sign test `p = 0.26`; Level 3 Fisher vs. fixed: `−0.001` to `+0.066` score, `−0.111` to `+0.453 mm` axial). At Level 3, pre-specified `n = 10` calibration (`bench/COLUMN_2_4_PROTOCOL.md`) selected fixed sweep (`0.805 > 0.778`), while static Fisher edged mean unseen score (`0.797` vs. `0.782`, with 2 stages stopped at the time limit on Columns 230–231 vs. `0` on deployed); we preserve the pre-specified selection without post-hoc arm switching.
3. **Outlier tails and diagnosed failure regimes:** One scalar multiplier couples calibration outliers to calibrated utility (Regime I: Level 1 active Column 29 chased a caustic double-crossover block at chi-squared per valid residual `1983.3`, lifting scale to `23.836`; two Level 2 calibration columns lifted scale from the two lowest leave-one-out scales `1.650` and `1.934` [range `1.650–3.146`] to `2.913`, giving `99.7%` coverage, whereas deployed L3 and L1 coverages sit at `88.9%` [min `53.8%`] and `92.5%` [min `22.2%`]). Unseen outliers fall into Regime II sliding-column minima (Level 1 Column 30 `0.649` / `1.748 mm`; Level 2 Column 143 `0.736` / `1.93 mm`, `100%` covered) or non-converged fits (Level 1 Column 33: 30-iteration cap, `0.681`, `27.8%` covered, chi-squared per valid residual `17.62`; Level 3 Column 247: non-converged with 16 clipped frames, chi-squared per valid residual `3.01`, `0.547`, `53.8%` covered, `2.80 mm`).

---

## Provenance, Pre-Hackathon & Attribution Disclosure

- **Built during the hackathon (December 15–17, 2026):** All Challenge 2.4 physics solvers (`column_inversion.py`, `column_l2_rk4.py`, `column_l3.py`), smooth C¹ 3D relativistic RK4 ray tracers, hysteresis tracker, beam-current fusion, Schur-complement Fisher experimental design, split calibration, `solve.py` HTTP adapter, 60-column unseen benchmarks, forensic eigenmode analysis, figures, animated GIFs, 6-tab HTML dashboard, 2-page report, and 2-minute video were built after problem release.
- **Pre-hackathon MIT-licensed framework:** The generic subprocess-isolation shell (`src/mic_agent/evaluator.py`, `episode.py`, `instrument.py`, `log.py`, `tasks.py`, `tools.py`) comes from our pre-hackathon MIT-licensed preparation framework.
- **External dependencies and audio attribution:** Pinned upstream simulators (`EDMORE@82263a15` and `MLM3_Challenges@7043f1dd`, Apache-2.0, Christoph Koch et al., Humboldt University of Berlin) are external dependencies and never vendored; all ten cited references are credited in the report; narration in the companion 2-minute video (`https://youtu.be/vDgrzVl7l5I`) was synthesized locally using open-source IndexTTS 2.5 (`github.com/index-tts/index-tts`, Apache-2.0) in the voices of Kun Zhao (slides 1, 3, 5, and 7) and Ziyi Wang (slides 2, 4, and 6), with LatentSync 1.6 synchronizing Ziyi Wang's lip movements (voice files and TTS/video checkpoints are excluded from the repository).
- **AI-assisted development workflow:** Team Z² Probe (Kun Zhao and Ziyi Wang) directed all physics design, experimental controls, verification checks, and submission decisions, using AI coding, review, and editorial assistants during implementation and manuscript polishing.

---

## Repository Layout

```text
├── solve.py                                 # Official organizer CLI (--level L1|L2|L3, --seed --url --out --team)
├── Makefile                                 # One-command CPU workflow: make install / replay / verify-stats / dashboard / test
├── assets/                                  # 4 compact dynamic GIFs + assets/figures/ (3 PNGs for byte-identical dashboard replay)
├── docs/dashboard/index.html                # Unified, 6-tab standalone HTML Detailed Online Dashboard (GitHub Pages)
├── src/mic_agent/
│   ├── column_calibration_locked.json       # Pre-calibrated L1 (3.319), L2 (2.913) & L3 (1.007) multipliers & SHA-256 metadata
│   ├── policies/column_inversion.py         # Level 1 (18p) 19-ray 3D RK4 solver, static/active Fisher & kernel-ridge warm-start
│   ├── policies/column_l2_rk4.py            # Level 2 (33p) 3D RK4 propagator, CRB & open-loop Fisher solver
│   ├── policies/column_l3.py                # Level 3 (52p) 3D RK4 propagator, hysteresis tracker, beam-current fusion & solver
│   ├── column_instrument.py                 # Isolated evaluator boundary & pinned simulator bridge
│   ├── column_submission_adapter.py         # Native ColumnClient / ColumnOracle adapter & calibrated JSON export (L1/L2/L3)
│   └── evaluator.py, episode.py, instrument.py, log.py, tasks.py, tools.py  # Pre-hackathon MIT isolation shell
├── scripts/
│   ├── build_column_2_4_dashboard.py        # Unified 6-tab & single-level standalone HTML dashboard builder (< 1 s)
│   ├── verify_column_2_4_stats.py           # Deterministic L1/L2/L3 stats & mutation verifier against bench/results/ JSONs
│   ├── verify_column_2_4_l2_parity.py       # Zero-acquisition Level 2 3D-RK4 parity & Cramér–Rao verification
│   ├── verify_column_2_4_l3_parity.py       # Zero-acquisition Level 3 3D-RK4, hysteresis, beam-current & eigenmode verification
│   └── submit_column_2_4.py                 # Submission helper & calibration utilities
├── bench/                                   # Protocol & archived Level 1, Level 2 & Level 3 evaluation receipts (JSON, summaries, notes)
├── tests/                                   # Offline adapter, Level 2/3 RK4 & dashboard tests (pytest)
├── pyproject.toml                           # Package metadata & CPU-only dependencies (v1.1.0)
└── LICENSE                                  # MIT (own repository code; Copyright (c) 2026 Okayama University)
```

---

## Acknowledgments and License

- **Challenge 2.4 Organizers:** Christoph Koch, Manish Kumar, Meng Zhao, Hüseyin Celik, and Tolga Wagner (Humboldt University of Berlin) for the Titan 300 digital twin and benchmark.
- **Literature Roadmap:** Literature discovery during method design surfaced *van Hulst et al. (2026)* (*Mechatronics* 117, 103529), *Jehle et al. (2026)* (*Ultramicroscopy* 284, 114379), *Ma et al. (2025)* (*Ultramicroscopy* 273, 114138), *Dwyer & Paganin (2024)* (*Phys. Rev. B* 110, 024110), *Weber et al. (2024)* (*arXiv:2403.08538*), *Angelopoulos & Bates (2023)* (*Found. Trends Mach. Learn.* 16, 494–591), *Lei et al. (2018)* (*J. Am. Stat. Assoc.* 113, 1094–1111), *Hawkes & Kasper (2018)* (*Principles of Electron Optics*, 2nd ed.), *van Bree et al. (2010)* (*IEEE ISIE*, 268–273), and *Oral & Lencová (2009)* (*Ultramicroscopy* 109, 1365–1373).
- **License:** Own repository code and visuals are MIT-licensed (`Copyright (c) 2026 Okayama University`). Upstream EDMORE and `MLM3_Challenges` components are Apache-2.0 and remain external dependencies.
