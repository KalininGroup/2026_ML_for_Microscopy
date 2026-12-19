# Autonomous TEM Carbon Nanotube Characterization

**Hackathon:** Microscopy Hackathon 3 | **Challenge:** 3.6  
**Team:** Dinesh Krishnakumar, Sritej Kumbar — TU Darmstadt  
**Repository:** [github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final](https://github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final)  
**Goal:** Estimate carbon-nanotube diameter distributions from 12 camera frames per specimen

---

## Start Here (Judges)

| Read | Deliverable | What it answers |
|---:|---|---|
| 1 | [2-page summary](output/HACKATHON_2Page_Summary.pdf) | The fastest overview: headline result, method, artifact montage and conclusion |
| 2 | [Full report (40 pages)](output/CNT_3_6_Full_Report.pdf) | The complete story: dataset rules, defocus/Fresnel physics, methodology, both detector approaches (Section 16), artifact study (Section 17) and limitations |
| 3 | [Protocol report (6 pages)](output/TEM_Diameter_Protocol_Report.pdf) | Why the literature diameter protocol replaced the legacy detector, and what changed with it |
| 4 | [Imaging-artifact study (6 pages)](output/TEM_Twin_Artifacts_Report.pdf) | Measured temtwin evidence on defocus/Fresnel fringes, beam damage, support film and tilt |
| 5 | [Technical guide (20 pages)](output/CNT_3_6_Explanation_and_Improvements.pdf) | Earlier baseline explainer and improvement roadmap (legacy-detector benchmark) |
| 6 | [Video (2 min)](output/CNT_3_6_video.mp4) | Earlier iteration walkthrough; its numbers predate the protocol update |

**Supporting documents:** [Hackathon summary](HACKATHON_SUMMARY.md) · [Setup and reproduction](SETUP.md) · [Solution and protocol details](solution/README.md) · [Physics notes](docs/PHYSICS.md) · [Fringe and weighting maths](docs/FRINGE_AND_WEIGHTING.md) · [Build scripts](archive_code/README.md)

> **Which results are current?** The submitted result is the protocol-detector, 3-seed held-out evaluation below. The 2-page summary, 40-page full report, protocol report, artifact study and `output/results_data/` JSON files are current. The video, technical guide PDF and executed notebook/HTML document the earlier legacy-detector baseline and are kept for context and audit.

---

## The Take-Home

The reactor log does most of the work. The legacy detector then made imaging useless — but a literature TEM diameter protocol fixes its outer-width bias, and **with the protocol the Bayesian imaging update now beats the prior significantly, though modestly**.

**3 seeds (11, 19, 23) × 25 held-out specimens, 12 frames, 80 kV:**

| Strategy (protocol detector) | W1 (nm) | 95% CI | Paired vs prior |
|---|---:|---|---|
| **Prior (reactor log only)** | 0.437 | 0.284–0.600 | baseline |
| **Active + Bayesian update** | **0.383** | 0.250–0.525 | **−0.054 nm (−0.111 to −0.012)** |
| Active + CDF blend update | 0.527 | 0.388–0.673 | +0.090 nm (+0.035 to +0.151) |
| Fixed high-magnification fields | 0.748 | 0.639–0.879 | +0.312 nm (+0.219 to +0.405) |

The Bayesian update is better on 15 of 25 specimens, worse on 8, tied on 2, and improves all three seeds individually (0.370, 0.420, 0.359 vs 0.437). Under the **legacy detector** the same evaluation gave prior 0.437, Bayesian 0.417 (paired −0.019 nm, CI −0.074 to +0.025, not significant), CDF 0.470, fixed 0.437.

The gain over the prior is about 12% of its mean error, so the honest claim is small but statistically significant — not a large win. The CDF blend and fixed imaging remain worse than the prior.

---

## What Changed: Literature Diameter Protocol

The default detector (`solution/measure.py: measure_protocol`) now follows published TEM practice:

- **Inner diameter:** centre-to-centre spacing of the two dark wall minima.
- **Outer diameter:** outer edge of each wall band at the steepest rise into the bright Fresnel fringe. Stored as `Tube.diameter_nm`; the next dark minima outside are recorded separately as `outer_minima_diameter_nm`.
- **Scherzer optics:** measurement frames use extended Scherzer defocus, Cs = 1 mm: −77.5 nm at 80 kV, −83.7 nm at 60 kV (optional `--voltage-kv 60`). Magnification and exposure are unchanged.
- **Checks:** straight-segment check required by default; FFT/autocorrelation wall-spacing check and suspended-over-hole background check recorded as flags.
- **Legacy preserved:** `measure()` and `--detector legacy` restore the old detector and −28/−42/−65 nm defocus recipes.

### Detector-only validation (step 3)

Both detectors on the **same** 99 training frames (33 specimens × 3 frames at Scherzer focus, 80 kV), matched to simulator truth:

| | Legacy | Protocol |
|---|---:|---:|
| Detections / matched | 168 / 158 (94%) | 158 / 144 (91%) |
| Outer bias | −1.44 nm | **+0.13 nm** |
| Outer MAE | 1.47 nm | **0.19 nm** |
| Inner bias | +0.50 nm | **+0.15 nm** |
| Inner MAE | 0.59 nm | **0.22 nm** |
| Segment recall (644 truth segments) | 0.241 (155/644) | 0.219 (141/644) |

The old detector locked onto the strongest dark fringes — the inner walls of multiwall tubes — and under-read outer widths by more the thicker the tube. The protocol fixes that, but finds slightly fewer tubes and is worse below 2 nm (0.43 vs 0.27 nm outer MAE).

**Caveat:** step 4 compares the bundled protocol (new detector + Scherzer optics) against the stored legacy baseline (old detector + legacy defocus). Step 3 is the detector-only comparison on identical frames. Both are internal held-out W1 measurements, not a new organiser encrypted-set score.

---

## The Agent (5 Steps)

1. **Prior** – Reactor log (catalyst, temperature, feed, time) → parametric mixture distribution (0.85 × catalyst rule, double-wall peak at the fitted 1.525× multiplier, σ = 0.22; constants fitted on training only)
2. **Survey** – Low-mag frame on a seeded grid; find line-like features
3. **Target** – Shift beam to a target; choose Thin/Balanced/Wide zoom
4. **Measure** – Protocol detector: wall minima for inner diameter, wall edge into Fresnel fringe for outer diameter, plus straight/FFT/suspended checks
5. **Update** – Bayesian posterior update (peak fixed by reactor log; updates spread and second population), or CDF blend; repeat or stop. The Bayesian update is selected with `--update posterior`; the CLI default is the CDF blend.

---

## Results and Limitations

**Protocol 3-seed run:**
- Mean detected tubes per active run: **3.73**; **18 of 75 active runs (24%) found no tube**.
- Fixed fields: mean 2.51 tubes/run; 1 of 75 runs found none.
- Mean instrument time: active **21.2 s**, fixed **36.8 s**, prior 0 s.
- Check pass rates on matched protocol detections: straight 100%, FFT 90.3%, suspended 70.8%, all three 64.6%, mean confidence 0.94.

**Legacy detector calibration (why the old imaging failed):**
- Recall 12.2% (78 of 641 tubes in view); median width bias −0.20 nm (thin) to −1.38 nm (wide).
- Legacy seed-19 budget: 213 of 299 frames (71%) were surveys; 30 of 86 targeted frames found a tube; 9 of 25 runs found none; average 2 tubes/run.

**Key insight:** with only ~3.7 tubes per run, a more accurate detector is necessary but not sufficient. The protocol makes the Bayesian update's small corrections converge in the right direction; recall, selection bias and a strong fixed baseline are the next bottlenecks.

### Key result files

- [`output/results_data/multiseed_eval.json`](output/results_data/multiseed_eval.json) — protocol 3×25×4 evaluation
- [`output/results_data/multiseed_paired_analysis.json`](output/results_data/multiseed_paired_analysis.json) — specimen-level paired intervals
- [`output/results_data/multiseed_eval_legacy.json`](output/results_data/multiseed_eval_legacy.json) — legacy baseline
- [`output/results_data/protocol_validation.json`](output/results_data/protocol_validation.json) — step-3 detector validation
- [`output/results_data/detector_calibration.json`](output/results_data/detector_calibration.json) — legacy recall and width bias
- [`output/results_data/survey_lengths.json`](output/results_data/survey_lengths.json) — survey-frame length tracing
- [`output/results_data/`](output/results_data/) — all canonical JSON/CSV result tables

---

## Repository Map

| Path | Contents |
|---|---|
| `output/` | Submission PDFs, video, executed notebook/HTML, result tables (`results_data/`) and figures (`visualisations/`) |
| `solution/` | Current agent and scoring code: `agent.py`, protocol/legacy detector (`measure.py`), prior/posterior (`prior.py`), physics layer (`physics.py`), protocol validation (`validate_protocol.py`), archived benchmark outputs (`results/benchmark/`); details in [`solution/README.md`](solution/README.md) |
| `tests/` | 43 unit tests (prior, posterior, protocol, physics, stopping, survey lengths) |
| `archive_code/` | Report/figure builders, multi-seed evaluation and calibration scripts, archived originals; roles in [`archive_code/README.md`](archive_code/README.md) |
| `docs/` | Mathematical notes: [`PHYSICS.md`](docs/PHYSICS.md) and [`FRINGE_AND_WEIGHTING.md`](docs/FRINGE_AND_WEIGHTING.md) |
| `SETUP.md` | Step-by-step simulator build and reproduction commands |

---

## Code

**Main files:**
- `solution/prior.py` – Mixture model from reactor log and Bayesian posterior update
- `solution/measure.py` – Literature protocol detector (`measure_protocol`) and legacy detector (`measure`)
- `solution/agent.py` – Scherzer optics, `--detector protocol|legacy`, `--update posterior|cdf`, `--voltage-kv 80|60`
- `solution/validate_protocol.py` – Step-3 detector validation on identical frames
- `archive_code/multiseed_eval.py` – 3-seed evaluation with bootstrap CIs
- `tests/` – 43 unit tests (including 11 protocol tests)

**Tests:** 43 passing
```bash
~/temenv/bin/python -m pytest tests/ -q
```

---

## To Reproduce

Commands assume the `~/temenv` environment built in [`SETUP.md`](SETUP.md); substitute your own Python interpreter as needed.

**Unit tests (no simulator):**
```bash
~/temenv/bin/python -m pytest tests/ -q
# Output: 43 passed
```

**Full 3-seed protocol evaluation (~2.5 h, requires temtwin):**
```bash
# See SETUP.md for simulator build
~/temenv/bin/python archive_code/multiseed_eval.py \
  --cnt-data ~/repositories/cab-ucf/tem_cnt_data \
  --seeds 11 19 23 --frames 12 --pixels 384 \
  --detector protocol --voltage-kv 80
```

**Detector-only validation (step 3):**
```bash
~/temenv/bin/python solution/validate_protocol.py --frames 3
```

**Single quick run (headline Bayesian update):**
```bash
~/temenv/bin/python solution/agent.py \
  --data ~/repositories/cab-ucf/tem_cnt_data \
  --split eval --samples S4 S8 S15 \
  --policies active prior \
  --prior mixture --update posterior \
  --detector protocol --voltage-kv 80 \
  --frames 12 --pixels 384 --seed 19 \
  --out results/check
```
`--update posterior` is required for the Bayesian result; the CLI default is the CDF blend (`--update cdf`). `--detector legacy --update cdf --prior mixture` reproduces the earlier legacy behaviour.

---

## Read More

- **2-page summary (submission-ready):** [`output/HACKATHON_2Page_Summary.pdf`](output/HACKATHON_2Page_Summary.pdf)
- **Full report (40 pages):** [`output/CNT_3_6_Full_Report.pdf`](output/CNT_3_6_Full_Report.pdf) — includes dataset rules, the defocus/Fresnel experiment, the two detector approaches (Section 16), the imaging-artifact study (Section 17) and the protocol results
- **Protocol report (6 pages):** [`output/TEM_Diameter_Protocol_Report.pdf`](output/TEM_Diameter_Protocol_Report.pdf)
- **Imaging-artifact study (6 pages):** [`output/TEM_Twin_Artifacts_Report.pdf`](output/TEM_Twin_Artifacts_Report.pdf)
- **Technical guide (20 pages):** [`output/CNT_3_6_Explanation_and_Improvements.pdf`](output/CNT_3_6_Explanation_and_Improvements.pdf) — earlier baseline explainer and roadmap
- **Video (2 min):** [`output/CNT_3_6_video.mp4`](output/CNT_3_6_video.mp4) — earlier iteration; numbers predate the protocol update
- **Executed notebook/HTML:** [`output/cnt_3_6_solution.ipynb`](output/cnt_3_6_solution.ipynb), [`output/cnt_3_6_solution.html`](output/cnt_3_6_solution.html) — earlier baseline analysis
- **Technical summary:** [`HACKATHON_SUMMARY.md`](HACKATHON_SUMMARY.md)
- **Agent/protocol details:** [`solution/README.md`](solution/README.md)
- **How to run:** [`SETUP.md`](SETUP.md)

---

## Why This Matters

1. **Data insight** – Diameter ∝ catalyst size (0.85×, 0.5% consistent) gives a free prior that removes ~74% of the old error.
2. **Statistics** – A mixture prior plus Bayesian update, evaluated on 3 seeds × 25 specimens with paired bootstrap intervals.
3. **Autonomous systems** – Survey → target → measure → update loop on the organiser's simulator, without ground-truth access during runs.
4. **Measurement science** – Testing the detector against simulator truth revealed the legacy detector was measuring inner walls. Fixing it with a literature protocol cut outer MAE from 1.47 to 0.19 nm and changed the end-to-end verdict for the Bayesian update from "not significant" to a small significant gain.
5. **Honest reporting** – The gain is modest (12% of prior error); 24% of active runs find no tube, and CDF blending/fixed imaging remain worse.

---

## Links

- Simulator: <https://github.com/cab-ucf/tem_sim>
- Datasets: <https://github.com/cab-ucf/tem_cnt_data>
- Challenge: Microscopy Hackathon 3, Challenge 3.6

---

**Hackathon:** December 15–17, 2026  
**Repository:** [github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final](https://github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final)  
**Evaluation:** 3 seeds, 25 specimens, real simulator, 43 unit tests

---

*Team: Dinesh Krishnakumar, Sritej Kumbar (TU Darmstadt)*
