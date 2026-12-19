# Challenge 2.4: Reverse Engineering a 300 keV TEM Column 
### (“Reverse Engineering a Microscope”)

<p align="center">
 <img src="docs/microscope_digital_twin.png" alt="300 keV TEM digital twin - L1 Seed 3" width="920"/>
</p>

<p align="center">
 <em>Digital twin snapshot - column schematic · cross-grating acquire · fit vs truth (L1 Seed 3, total 0.415)</em>
</p>

---

| | |
|:--|:--|
| **Team** | [SahanaDil](https://github.com/SahanaDil) |
| **Entered levels** | `L1` · `L2` · `L3` |
| **Event** | [ML Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) · Dec 15–17, 2026 |
| **Seed 3 totals** | L1 **0.415** ACCEPT · L2 **0.438** · L3 **0.425** |
| **Repo** | [SahanaDil/microscopyhack](https://github.com/SahanaDil/microscopyhack) |

---

## Challenge source

Official starter kit: [christophys/MLM3_Challenges](https://github.com/christophys/MLM3_Challenges)

| Level | Scope | Starter path |
|-------|--------------------|--------------|
| **L1** | Projection system (diffraction / intermediate / projector lenses, image deflectors; 18 params) | [`titan_column_L1`](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L1) |
| **L2** | L1 + objective, C3, mini-condenser, beam deflectors (33 params) | [`titan_column_L2`](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L2) |
| **L3** | Whole column + C2-aperture height and lens hysteresis (52 params) | [`titan_column_L3`](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L3) |

Filled-in `solve.py` for each level above, plus practice scores and showcase docs.

## In plain language

A 300 keV transmission electron microscope (TEM) is like a giant upside-down flashlight: instead of light, electrons pass through a stack of magnetic lenses and steering coils onto a camera.

<p align="center">
  <img src="docs/TITAN.jpg" alt="FEI Titan3 G2 60-300 TEM (ASTEM)" width="360"/>
</p>

<p align="center">
  <sub>Example of a real Titan-class TEM (FEI Titan³ G2 60-300 / ASTEM). Photo: <a href="https://commons.wikimedia.org/wiki/File:TITAN.jpg">Alice im Miniland</a> / Wikimedia Commons, <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. Challenge 2.4 uses a simulated column of this class, not this photo.</sub>
</p>

The **factory blueprint** gives where every lens and deflector *should* be. Inside the sealed simulated column, manufacturing defects slightly shift, twist, or weaken those parts - with **no direct view** of the interior.

**Task:** `solve.py` turns control knobs, takes up to **3,000** test images, and reports for every hidden part:

1. A best-guess number (position / width / strength), and 
2. A confidence label (`well` / `coarse` / `not` identifiable).

### The three difficulty levels (L1, L2, L3)

Each level unlocks more hidden parts of the microscope from the bottom up:

- **Level 1 (L1 - 18 hidden parameters):** Only the bottom magnifying lenses (the projection system) and bottom image steering coils are slightly off.
- **Level 2 (L2 - 33 hidden parameters):** Everything in L1 plus the main objective lens (right next to the sample) and the upper condenser lenses and beam steering coils are off.
- **Level 3 (L3 - 52 hidden parameters):** The entire microscope column from top to bottom is off - including the top aperture height and hysteresis (a “memory effect” where a magnet stays slightly stronger after powering up than after powering down).

**Scoring (secret seeds after the hackathon):**

- **Accuracy (~60%)** - distance from each estimate to the true value. 
- **Interval score (~40%)** - submitted uncertainty (±σ). Narrow bars help only when the truth falls inside them; overconfident wrong intervals lose points. 
- Labels checked against what is physically knowable (Cramér–Rao / identifiability).

Allowed actions: set lenses and deflectors, insert a gold cross-grating “ruler,” call `acquire` for noisy camera images. The blind acceptance gate must **never** use hidden ground truth.

## Method in plain language

High-level loop in `solve.py`:

1. **Put a known ruler under the beam** - a gold cross-grating. Clear photos of that pattern reveal how much the column *magnifies* and *rotates* the image; blurry or noisy shots get thrown out.
2. **Start from the factory blueprint, then nudge** - each hidden knob is written as “how many steps away from nominal,” so the fit stays on a fair scale instead of mixing millimeters with unitless gains.
3. **Fit in two passes**
 - **Pass 1:** match where the beam lands on the camera and how the image rotates (easier, more stable).
 - **Pass 2:** bring magnification back in to pin down lens strengths and heights.
4. **Adapt the measurement to the level** - L1 can lock mag + rotation together. On L2/L3 the upper lenses often wipe out the grating pattern, so the fit leans on camera-spot measurements and only uses stronger grating shots when contrast survives. L3 also uses a shorter menu of settings so the clock does not run out.
5. **Report a guess and a safety margin** - each parameter gets a value plus an uncertainty band, tagged well / coarse / not. If the fit looks wild (huge steps from nominal), or the 45-minute timer fires, fall back to the public factory design rather than ship a confident wrong answer.

Solver entrypoints: `titan_column_L1/solve.py`, `titan_column_L2/solve.py`, `titan_column_L3/solve.py` (same logic, level branching).

## Method (technical)

Goal: reconstruct hidden as-built optical-column parameters and calibrated uncertainty intervals inside the **3,000-acquisition** budget with **zero runtime access to hidden ground truth** (`truth()` unused by the acceptance gate).

1. **Spatial quality gate** - Acquire cross-grating images; extract `log_mag` and rotation via spatial normalized cross-correlation (NCC); drop low-contrast / non-finite reads.
2. **Prior-normalized z-space** - Parameters are fit as
 $$z = \frac{\theta - \theta_{\mathrm{nom}}}{\sigma_{\mathrm{prior}}}$$
 with fixed absolute finite-difference Jacobian steps $h = 10^{-3}$.
3. **Two-stage damped Gauss–Newton**
 - **Stage 1:** Camera / rotation observables (bypass non-convex caustic ridges).
 - **Stage 2:** Re-introduce magnification (`log_mag` + empirical `c_mag` offset) to lock gains and axial positions.
4. **Level-aware measurement**
 - **L1:** Joint mag+rot lock only.
 - **L2 / L3:** Cam-only centroids when condenser misalignment kills grating contrast; stronger grating shots (0.5 s, binning 4) when contrast survives. L3 design capped to **50** settings.
5. **Honest uncertainty & safety**
 - Posterior from Fisher $(J^{\top}J + I)^{-1}$, scaled by $\max(1, \chi^2_{\nu})$.
 - Identifiability labels (spec): `well` if $\sigma/\sigma_{\mathrm{prior}} < 0.10$, `coarse` if $< 0.50$, else `not`.
 - Reported $\sigma$ floored at $0.40\,\sigma_{\mathrm{prior}}$ for interval robustness.
 - Blind fallback to the public nominal design if `cost/set`, $\max|z|$, or the **45-minute** wall-clock guard (`FIT_WALL_S = 2700`) triggers.

## Benchmark summary (Seed 3)

| Level | Outcome | Total | Accuracy | Interval | Notes |
|-------|---------|------:|---------:|---------:|-------|
| **L1** | ACCEPT | **0.415** | 0.380 | 0.467 | 35/37 usable · ~3 min |
| **L2** | REJECT → nominal | **0.438** | 0.397 | 0.500 | 53/69 usable · 83/3000 acq · 61 min |
| **L3** | wall-clock → nominal | **0.425** | 0.386 | 0.484 | 50/50 capped · 60/3000 acq · 46 min |

Practice: L1 seeds 1–10 mean total ≈ **0.449**; Seed 9 accepted at **0.554**.

## Environment

Graded path runs on **CPU**: **Python 3.12**, **numpy/scipy**, and the organizers’ **EDMORE / emtwin** column oracle (`tem_twin3.column_oracle`). No GPU, no JAX, and no network calls inside `solve.py` at evaluation time. Clone [EDMORE](https://github.com/ben-mengz/EDMORE) beside this repo (or set `$EDMORE`) and `pip install -r requirements.txt` as in the [official setup](https://github.com/christophys/MLM3_Challenges#setting-up).

## CLI usage

Graded (column-oracle server already running):

```bash
cd titan_column_L1 # or titan_column_L2 / titan_column_L3
python solve.py --level L1 --seed <secret> --url http://127.0.0.1:8790 --out L1_<secret>.json --team "SahanaDil"
```

Local practice:

```bash
cd titan_column_L1
python solve.py --level L1 --seed 3 --local --out ../L1_3.json --team "SahanaDil"
cd ..
python -m mlm3.column_oracle.score L1_3.json
```

The three `solve.py` copies are kept in sync (same solver + level branching). Optional Streamlit wrapper: `streamlit run app.py` (presentation only - **not** used by grading). Hosted deploys auto-hide **Run calibration** when `mlm3` is missing or `READ_ONLY=1`.

## Local Streamlit dashboard

```bash
streamlit run app.py # http://localhost:8501
```

Verified against disk (**18/18** exact match on `adaption_logs.csv` ↔ `L1_3.json`). Screenshots from the local run:

**L1 Seed 3 - dashboard overview (ACCEPT 0.415)**

![Streamlit L1 overview](docs/streamlit_l1_overview.jpg)

**L1 Seed 3 - Scores & budget**

![Streamlit Scores & budget](docs/streamlit_scores_budget.png)

**L3 Seed 3 - Digital twin tab (WALLCLOCK_NOMINAL 0.425)**

![Streamlit L3 digital twin](docs/streamlit_l3_digital_twin.png)

**Seed 3 fit trajectory**

![Seed 3 trajectory](docs/fig1_seed3_trajectory.png)

## Adaption Labs (showcase only)

**Not used by grading** - no Adaption calls inside `solve.py`.

### Visualize

`adaption_logs.csv` in [Adaption Visualize](https://adaptionlabs.ai/app) for failure-mode exploration.

Key takeaway: runs that hit **max|z| = 6** never ACCEPT; staying below 6 is where ACCEPT appears.

![Final outcomes by highest z](docs/adaption_outcomes_by_max_z.png)

![Stage-two cost vs runtime](docs/adaption_cost_vs_runtime.png)

![Accuracy vs interval by gate](docs/adaption_accuracy_vs_interval.png)

![Runtime vs overall score](docs/adaption_runtime_vs_score.png)

![Usable settings vs score](docs/adaption_usable_vs_score.png)

### AutoScientist (Tiny) - TEM alignment copilot

**What AutoScientist is:** a product in [Adaption Labs](https://adaptionlabs.ai/) that takes a prompt/completion dataset and automatically fine-tunes a compact open-weight language model (picks a training recipe, runs supervised fine-tuning, reports a win-rate against the base model). **Tiny** means the run is constrained to small models (here under ~10B parameters) so the result stays cheap to serve.

**What this run is for:** a showcase diagnostic chat helper for Challenge 2.4 failure modes - **not** part of graded `solve.py`. Training data: 1000 SFT pairs covering gate rules, $\max|z|$, L1 vs L2/L3 measurement choices, and wall-clock fallbacks.

| Field | Value |
|-------|-------|
| Model | `Qwen/Qwen3.5-2B` |
| Run ID | `2a1d7c2d-07c9-4ff5-9b3e-28a6a40b36d2` |
| Dataset ID | `ba5e6a59-a98e-4934-82eb-9b93610ceb30` |
| Best win rate | **0.535** |
| Status | succeeded |

## Repository layout (graders)

| Path | Role |
|------|------|
| `titan_column_L1/solve.py` | Graded L1 entrypoint |
| `titan_column_L2/solve.py` | Graded L2 entrypoint |
| `titan_column_L3/solve.py` | Graded L3 entrypoint |
| `L{1,2,3}_3.json` | Seed-3 practice submissions (dashboard) |
| `adaption_logs.csv` | Verified run log (18/18 disk match) |
| `app.py` | Optional read-only / local dashboard |
| `docs/streamlit_*` | Local Streamlit screenshots |
| `docs/adaption_*.png` | Adaption Visualize charts |

