# Hackathon Summary: Autonomous TEM Challenge 3.6

**Team:** Dinesh Krishnakumar, Sritej Kumbar — TU Darmstadt  
**Challenge:** Estimate carbon nanotube diameter distributions from 12 camera frames per specimen  
**Method:** Reactor-log prior + autonomous imaging agent  
**Result (updated with the literature protocol detector):** the Bayesian imaging update now beats the prior significantly — mean W1 **0.383 nm** vs **0.437 nm** over 3 seeds × 25 specimens (paired difference −0.054 nm, 95% CI −0.111 to −0.012).

**Read next (judges):** [2-page summary](output/HACKATHON_2Page_Summary.pdf) · [40-page full report](output/CNT_3_6_Full_Report.pdf) · [6-page protocol report](output/TEM_Diameter_Protocol_Report.pdf) · [6-page artifact study](output/TEM_Twin_Artifacts_Report.pdf) · [README](README.md) · [SETUP](SETUP.md)

---

## The Problem

You have an electron microscope and a sample grid with carbon nanotubes. Measure their diameters in 12 camera frames. Before you start, you get a reactor log (catalyst size, temperature, feed, growth time).

Can autonomous imaging beat a simple recipe from the log?

---

## The Answer

**Yes, slightly — but only with the new protocol detector and the Bayesian update.**

**3-seed evaluation (seeds 11, 19, 23) on 25 evaluation specimens, 12-frame budget, 384 px, 80 kV:**

| Strategy | Mean W1 (nm) | 95% CI | vs prior | Mean time (s) |
|----------|---:|---|---|---:|
| **Prior alone** | 0.437 | 0.284–0.600 | baseline | 0.0 |
| **Active + Bayesian update (protocol)** | **0.383** | 0.250–0.525 | **−0.054 nm, CI −0.111 to −0.012** | 21.2 |
| Active + CDF blend update (protocol) | 0.527 | 0.388–0.673 | +0.090 nm, CI +0.035 to +0.151 (worse) | 21.2 |
| Fixed high-mag fields (protocol) | 0.748 | 0.639–0.879 | worse | 36.8 |

The Bayesian update wins on 15 of 25 specimens and improves all three seeds individually (0.370, 0.420, 0.359 vs 0.437). The CDF blend still makes the estimate worse, and fixed imaging is much worse.

For comparison, under the **legacy detector** the same evaluation gave: prior 0.437, Bayesian 0.417 (paired −0.019 nm, CI −0.074 to +0.025, not significant), CDF 0.470, fixed 0.437. The protocol changed the Bayesian conclusion from "no demonstrated gain" to "a small but significant gain". Active imaging still measures only about 3.7 tubes per run, and 18 of 75 active runs (24%) find no tube at all.

---

## What Changed This Iteration

### 1. Literature diameter protocol (default detector)

Implemented in `solution/measure.py` (`measure_protocol`) and `solution/agent.py`:

- **Inner diameter** = centre-to-centre spacing of the two dark wall minima.
- **Outer diameter** = distance between the outer wall edges at the steepest rise into the bright Fresnel fringe (recorded as `Tube.diameter_nm`). The next dark minima outside are recorded separately as `outer_minima_diameter_nm`.
- **Checks:** straight-segment check (required by default), FFT/autocorrelation cross-check of the wall spacing, and a frame-level suspended-over-hole background check (flags stored on each detection).
- **Optics:** measurement frames use extended Scherzer defocus (Cs = 1 mm): −77.5 nm at 80 kV, −83.7 nm at 60 kV. Optional `--voltage-kv 60`; legacy recipes are still available with `--detector legacy`.
- Legacy `measure()` behaviour and tests are preserved; 43 tests pass.

### 2. Detector-only validation (step 3)

Both detectors were run on the **same** 99 training frames (33 specimens × 3 frames, Scherzer defocus, 80 kV) and matched to simulator ground truth:

| | Legacy | Protocol |
|---|---:|---:|
| Detections / matched | 168 / 158 (94%) | 158 / 144 (91%) |
| Outer bias | −1.44 nm | **+0.13 nm** |
| Outer MAE | 1.47 nm | **0.19 nm** |
| Inner bias | +0.50 nm | **+0.15 nm** |
| Inner MAE | 0.59 nm | **0.22 nm** |
| Segment recall | 0.241 (155/644) | 0.219 (141/644) |

The old detector locked onto the strongest dark fringes — the inner walls of multiwall tubes — so it under-read outer diameters by more the thicker the tube. The protocol fixes that, at the cost of matching slightly fewer tubes and being somewhat worse for tubes below 2 nm (0.43 vs 0.27 nm outer MAE).

### 3. Step-4 end-to-end rerun

The full 3-seed, 25-specimen evaluation was rerun with `--detector protocol --voltage-kv 80` using the same policies, seeds, frames and pixels as the legacy baseline. Results are in `output/results_data/multiseed_eval.json`; the legacy baseline is preserved in `multiseed_eval_legacy.json`.

**Caveat:** step 4 compares the bundled protocol change (new detector + Scherzer defocus) against the legacy baseline (old detector + legacy defocus). Step 3, not step 4, isolates the detector alone on identical frames. The end-to-end numbers are also an internal held-out W1 against simulator reference quantiles, not a new organiser encrypted-set score.

---

## How It Works

### 1. Prior (0 seconds)

Parametric mixture model from reactor log:
- Main population: diameter = 0.85 × catalyst_nm (confirmed across all 58 specimens with 0.5% consistency)
- Double-wall peak: fitted at 1.525× main when the main median is below 2.5 nm (literature starting value 1.35×), weight 0.6 × feed
- Shared spread σ ≈ 0.22 (fitted; starting value 0.24)

Result on the 3-seed held-out run: **W1 = 0.437 nm** (mixture constants fitted on the 33 training specimens only; training W1 0.519 nm). On the archived 25-specimen public benchmark, the earlier kernel-regression prior scored 1.700 nm.

### 2. Survey (8–9 frames)

Low-magnification frames at a 5×5 grid (1.45 μm spacing). Detect long, dark, line-like features with a ridge filter at 23 orientations.

Reality: only about 1 in 3 surveys nominated a target in the legacy run; the protocol run averages 3.7 detected tubes per active run with 24% of runs finding none.

### 3. Target & Measure (3–4 frames)

Shift the beam to the best target; take a high-mag frame. The protocol detector finds wall bands, reads inner and outer diameters, and applies straight/FFT/suspended checks.

Decision: Which magnification?
- **Thin (170k×):** If 30% of estimate is <1.6 nm
- **Wide (85k×):** If previous frame failed or median >6 nm  
- **Balanced (120k×):** Default

### 4. Update

Two fusion strategies:
- **Bayesian:** Re-estimates the prior's spread and second-population weight from the measured diameters
- **Blend (CDF update):** Mixes the measured diameters into the prior's distribution, with a weight chosen on the training specimens

With about 2–4 measured tubes per specimen, the posterior update is the only one that helps; the CDF blend still pulls the distribution away from the good reactor-log prior. In the CLI, `--update posterior` selects the Bayesian update; the default is `--update cdf`.

### 5. Stop or Loop

Repeat until budget exhausted or convergence detected.

---

## Why Imaging Still Has Limited Headroom

**Three bottlenecks:**

### #1: Survey Overhead (~70% of budget)
- Most of the 12-frame budget goes to finding targets.
- The fixed grid is slower (36.8 s vs 21.2 s mean instrument time) and did much worse.

**What would fix it:** better line detection, or accepting more candidate fields.

### #2: Low Detector Recall
- Step-3 protocol segment recall is 21.9% of truth segments in frame (legacy 24.1%).
- Most targeted frames still yield no detection; 24% of active runs find no tube.

**What would fix it:** a learned detector trained on simulator ground truth, or relaxing the suspended/FFT gates.

### #3: Remaining Width and Selection Bias
- The protocol reduces outer MAE from 1.47 to 0.19 nm on matched detections, but it is slightly worse below 2 nm (0.43 vs 0.27 nm) and finds slightly fewer tubes.
- Measurements remain biased toward whatever is visible and well-aligned in the targeted field.

**What would fix it:** weight each tube by 1 / (recall at its size), and evaluate on more seeds/specimens.

---

## Numbers

**3-seed, 25-specimen protocol run (75 active runs):**

| Measurement | Value | Why It Matters |
|---|---|---|
| Mean detected tubes per active run | 3.73 | Still a small sample per specimen |
| Runs with zero detections | 18 / 75 (24%) | A quarter of runs keep the prior unchanged |
| Fixed-grid mean detected tubes | 2.51 | Fixed fields find even fewer |
| Mean instrument time, active | 21.2 s | About 21 s of simulated scope time per run |
| Mean instrument time, fixed | 36.8 s | 43% more than active |
| Protocol outer MAE | 0.19 nm | vs 1.47 nm legacy |
| Protocol inner MAE | 0.22 nm | vs 0.59 nm legacy |
| Protocol segment recall | 21.9% | vs 24.1% legacy (644 truth segments) |

**Detector checks on matched protocol detections:** straight 100%, FFT 90.3%, suspended 70.8%, all three 64.6%, mean confidence 0.94.

---

## What We Tried

1. **Bayesian posterior update (protocol detector)** – holds the main peak fixed by the reactor log and updates only spread and second-population weight
   - Result: **0.383 nm vs 0.437 nm prior**, paired −0.054 nm, CI −0.111 to −0.012 (significant); better on 15/25, worse on 8, tied on 2
   - Legacy detector version: 0.417 nm, paired −0.019 nm, CI −0.074 to +0.025 (not significant)

2. **Blended (CDF) update (protocol detector)** – mixes measured diameters into the prior
   - Result: 0.527 nm, significantly worse than the prior (difference +0.090 nm, CI +0.035 to +0.151)

3. **Literature protocol detector** – outer wall edge + inner wall minima + Scherzer defocus + checks
   - Result: outer MAE 1.47 → 0.19 nm, inner MAE 0.59 → 0.22 nm, slightly lower recall

4. **Inverse-visibility weighting** – correct for the detector finding wide tubes more often
   - Tested offline only with the earlier prior and legacy detector: 1.500 → 1.444 nm, CI includes zero
   - Not yet tested with the new protocol detector and prior; the most promising next step

---

## Multi-Seed Validation

**Why 3 seeds?**

Random seed controls:
- Stage position visiting order (different grids)
- Which tubes happen to be sampled
- Stochastic detection success

One lucky run with 10 tubes could fool you. Bootstrap across 3 seeds shows (protocol detector):
- Seeds used: 11, 19 and 23
- Bayesian minus prior: −0.054 nm, CI (−0.111, −0.012), significant at the 5% level
- Bayesian minus blended update: −0.144 nm, CI (−0.218, −0.077), Bayesian clearly better than blend
- Per-seed Bayesian means: 0.370, 0.420, 0.359 nm vs 0.437 nm prior

**Data:** [`output/results_data/multiseed_eval.json`](output/results_data/multiseed_eval.json) (protocol), [`multiseed_paired_analysis.json`](output/results_data/multiseed_paired_analysis.json) (specimen-level paired intervals), [`multiseed_eval_legacy.json`](output/results_data/multiseed_eval_legacy.json) (legacy baseline), and [`output/results_data/protocol_validation.json`](output/results_data/protocol_validation.json) (detector-only validation).

---

## Reproducibility

**Unit tests (no simulator needed):**
```bash
~/temenv/bin/python -m pytest tests/ -q
# Output: 43 passed
```

**Full 3-seed evaluation (requires temtwin, ~2.5 h for the protocol detector):**
```bash
~/temenv/bin/python archive_code/multiseed_eval.py \
  --cnt-data ~/repositories/cab-ucf/tem_cnt_data \
  --seeds 11 19 23 --frames 12 --pixels 384 \
  --detector protocol --voltage-kv 80
```

**Detector-only validation (step 3, both detectors on identical frames):**
```bash
~/temenv/bin/python solution/validate_protocol.py --frames 3
```

**Single quick run (headline Bayesian update):**
```bash
~/temenv/bin/python solution/agent.py \
  --data ~/repositories/cab-ucf/tem_cnt_data \
  --split eval --samples S4 S8 S15 --policies active prior \
  --prior mixture --update posterior \
  --detector protocol --voltage-kv 80 --frames 12 --pixels 384 --seed 19 \
  --out results/check
```
`--update posterior` is required for the Bayesian result; the default is `--update cdf`.

---

## Files

**Code:**
- `solution/prior.py` – Mixture model and posterior update
- `solution/measure.py` – Literature protocol detector + legacy detector
- `solution/agent.py` – Scherzer optics, `--detector`, `--voltage-kv`
- `solution/validate_protocol.py` – Step-3 detector validation
- `archive_code/multiseed_eval.py` – 3-seed evaluation
- `tests/` – 43 unit tests

**Results:**
- `output/results_data/multiseed_eval.json` – protocol 3×25×4 evaluation
- `output/results_data/multiseed_eval_legacy.json` – legacy 3×25×4 evaluation
- `output/results_data/protocol_validation.json` – step-3 detector accuracy
- `output/results_data/detector_calibration.json` – legacy recall, bias, confidence

**Documentation:**
- [`README.md`](README.md) – Judge guide, headline results and repository map
- [`solution/README.md`](solution/README.md) – Agent, protocol and validation details
- [`output/HACKATHON_2Page_Summary.pdf`](output/HACKATHON_2Page_Summary.pdf) – submission-ready 2-page summary
- [`output/CNT_3_6_Full_Report.pdf`](output/CNT_3_6_Full_Report.pdf) – full report (40 pages), including both detector approaches (Section 16) and imaging artifacts (Section 17)
- [`output/TEM_Diameter_Protocol_Report.pdf`](output/TEM_Diameter_Protocol_Report.pdf) – protocol and validation report (6 pages)
- [`output/TEM_Twin_Artifacts_Report.pdf`](output/TEM_Twin_Artifacts_Report.pdf) – imaging-artifact study (6 pages: defocus, beam damage, support film, tilt)
- [`output/CNT_3_6_Explanation_and_Improvements.pdf`](output/CNT_3_6_Explanation_and_Improvements.pdf) – technical guide on the earlier baseline
- [`docs/PHYSICS.md`](docs/PHYSICS.md), [`docs/FRINGE_AND_WEIGHTING.md`](docs/FRINGE_AND_WEIGHTING.md) – physics and weighting notes
- [`archive_code/README.md`](archive_code/README.md) – report builders and reproducibility scripts
- [`SETUP.md`](SETUP.md) – How to build simulator and reproduce results

---

## Key Takeaway

With the legacy detector, imaging did not beat the reactor-log prior; the honest stopping rule was to report the prior.

With the literature protocol detector (outer wall edge, inner wall minima, Scherzer defocus, straight/FFT/suspended checks), the **Bayesian update now beats the prior with a small but statistically significant margin** — 0.383 vs 0.437 nm, 95% CI of the difference −0.111 to −0.012 nm — while the CDF blend and fixed imaging still lose. The gain is real but modest: about 88% of the prior's error remains on average, and a quarter of runs still find no tube. The sensor improvement moved the needle; more specimens, better recall and calibration weighting are the next steps.

---

**Hackathon:** Microscopy Hackathon 3 | **Challenge:** 3.6  
**Team:** Dinesh Krishnakumar, Sritej Kumbar — TU Darmstadt  
**Repository:** [github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final](https://github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final)  
**Dates:** December 15–17, 2026  
**Evaluation:** 3 seeds, 25 specimens, real simulator, 43 tests
