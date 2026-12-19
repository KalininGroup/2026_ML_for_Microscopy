# TwinLitho: soft-development inverse design, robust planning and calibration feedback

Microscopy Hackathon 3, Challenge 3.21 (TwinLitho, MPI-FKF). Solo entry by
Sakibul Islam Sazzad, University of Central Florida.

**Question.** For a target nanostructure, which electron dose map gives the target
after simulated exposure and hard development? And what happens when the process
drifts away from the one used for planning?

## Approach

Everything runs on the challenge's own simulator (`twinlitho.py`,
`twinlitho_workflows.py`, copied unchanged). The scoring protocol, layouts, seeds and
the 80 × 80, 0.5 nm benchmark are the starter notebook's. Our run reproduces the
starter's reference numbers exactly (Uniform 0.129, Physics 35 0.320, ML 0.207,
ML + refine 5 0.240 on held-out layouts).

1. **SoftDev planner (physics).** The starter solver fits exposure to 1.4 × target by
   least squares. The score, however, only asks whether each pixel crosses the
   threshold. We optimise that directly: a balanced logistic loss on
   σ(k·(E − 1)), inside vs outside the target, plus a small dose penalty, with
   projected Adam inside [0, 4]. The sharpness k is raised 12 → 48 → 192, so the
   plan first finds the shape and then pins every edge pixel to the right side of
   the threshold.
2. **Robust planner.** The same loss averaged over the nominal process plus five
   processes sampled around it (gain ±15 %, core −15/+30 %). The range was chosen on
   our own validation shifts, not on the public shift.
3. **ML warm start (hybrid).** Ridge regression on 16 multiscale shape features
   (signed distance, Gaussian context at 1–16 px, adjoint), trained on SoftDev
   plans of the 36 training layouts. Used alone (3 ms) or refined with 60 SoftDev
   steps.
4. **Calibration feedback (advanced extension).** One exposure of a calibration
   pattern (square shots of 2–8 px at six doses plus a drift marker) under the
   unknown process. Gain, core width and drift are fitted by grid search on the
   developed binary image, and the layout is replanned with the fitted process.
5. **Digital twin (v2.0 extension).** Plans are exported to the TwinLitho JSON
   format, reloaded, converted to virtual dwell instructions and executed. An
   instrument-aware polish optimises through the dwell quantisation
   (straight-through rounding), because at higher beam current one dwell tick is a
   large dose step.

**Tuning data.** Training layouts are seeds 0–11, as in the starter. All choices
(sharpness schedule, robust prior) were made on validation layouts (seeds 50–55) and
validation shifts (own seed), see `results/validation.json`. The public process-shift
values are visible in the starter. So we also score 6 **fresh random shifts** (gain
0.85–1.15, core 0.85–1.35 ×, drift ±1 px around nominal, seed 31415) that no
choice was made on.

## Results

Mean per-layout IoU (Dice; contour distance in nm; undefined contours; mean dose; ms
per layout, 2 CPU cores).

| Method | Held-out (12) | Unseen bowties (8) | Public shift (12) | Fresh shifts (72) |
|---|---|---|---|---|
| Uniform | 0.129 | 0.652 | 0.003 | 0.090 |
| Physics 35 (starter) | 0.320 | 0.795 | 0.082 | 0.287 |
| ML + refine 5 (starter) | 0.240 | 0.762 | 0.069 | 0.234 |
| **Ours SoftDev** | **0.999** (1.000; 0.00 nm; 0/12; 0.56; 546 ms) | **1.000** | 0.167 | 0.513 |
| **Ours SoftDev robust** | 0.772 (0.861; 0.24 nm; 0/12; 0.62; 3.1 s) | 0.935 | **0.255** | **0.567** |
| Ours ML (no refinement) | 0.628 (3 ms) | 0.899 | 0.222 | 0.455 |
| Ours ML + refine 60 | 0.932 (109 ms) | 0.999 | 0.126 | 0.474 |
| Ours + 1 calibration exposure | — | — | **0.981** | **0.97–1.00** |

All numbers per layout are in `results/benchmark.csv` (reference CSV format plus a
"Fresh shifts" split). Undefined contours under shift: 6/12 for Physics 35, 2/12 for
SoftDev robust.

- **The objective was the bottleneck, not the optimiser.** Matching the threshold
  directly lifts held-out IoU from 0.32 to 0.999. The starter's least-squares target
  (1.4 inside, 0 outside) cannot be reached for 1.3–4.2 nm features with a 1.1 nm
  core and an 18 % halo, so its optimum leaves thin features undeveloped. The price is
  1.7× the mean dose of Physics 35 (0.56 vs 0.33).
- **The ML warm start is three times better than the starter's ML at the same speed**
  (0.63 vs 0.21 in 3 ms). Refined for 60 steps (about 100 ms) it reaches 0.93, against
  0.999 for full SoftDev at 0.55 s.
- **What breaks under shift (Fig. 3).** We split the public shift into its parts. The
  robust plan fixes gain (0.42 → 0.94) and core broadening (0.56 → 0.89), but not
  the 2-pixel drift. Even a planner that knows the true gain and core, but not the
  drift, reaches only 0.36. Unknown drift sets the ceiling, and no open-loop dose map
  can remove it.
- **One calibration exposure removes it.** Fitting gain, core and drift from a single
  calibration pattern recovers them (public shift exactly on our 0.01/0.05 grid;
  fresh shifts within 0.02 in gain and 0.04 nm in core, with exact drift). IoU goes
  back to 0.97–1.00 for all seven shifted processes. This is a model-matched,
  noise-free test: the observation comes from the same simulator family.
- **Robustness costs nominal fidelity.** The robust plan gives up 0.23 IoU at nominal
  conditions. On validation, softer plans (lower k) were also more robust. The prior
  we kept (gain ±15 %) is the widest that keeps validation nominal IoU ≥ 0.8. We stated
  this rule after seeing the validation grid; the next-wider prior would have scored
  +0.007 on validation shifts.

**Failure case (Fig. 2, rings seed 101).** Physics 35 misses most ring outlines (IoU
0.56). SoftDev reproduces the target exactly at nominal conditions. Under the public
shift, the robust plan still prints the rings, but displaced by the 1 nm drift: missed
pixels on one side and extra pixels on the other (IoU 0.46). In the v2 model, the
rings layout (seed 11) is the hardest case for us too. The wider effective core
(probe added) limits it to 0.87 planned and 0.70–0.86 executed.

## Digital twin (v2.0 extension, `results/twin/`)

- **Forward simulation of a previously exported JSON:** the starter's
  `examples/inverse.json` reproduces IoU 0.756. Every plan of ours is exported,
  reloaded with `load_result` and driven from the reloaded file.
- **Virtual recipe:** `virtual_recipe_bowtie_50pA.json` / `.csv`, serpentine order,
  beam blanked during moves. Assumptions: 300 µC/cm² threshold, 10/50/100 pA, 0.01 µs
  tick and minimum, 100 µs maximum dwell, 0.1 µs settling.
- **Planned vs executed.** At 10 pA (dose quantum 0.13) execution matches the plan
  (RMSE 0.02, IoU 1.00 for bowtie, lines and dots). At 50–100 pA one tick is 0.67–1.33
  threshold units. Executed IoU of the continuous plan drops to 0.64 (lines),
  0.95 (bowtie) and 0.47 (rings). The instrument-aware polish restores 1.00, 1.00
  and 0.71. No points are clipped. "Skipped" points are low-dose background pixels
  below one tick. The v2 starter inverse gives 0.00–0.76 here. Estimated execution
  time is 0.1–0.8 ms per field.

## Reproduce

```bash
git clone https://github.com/SakibulIslamSazzad/mic3-twinlitho-dose
cd mic3-twinlitho-dose
pip install -r requirements.txt
python run_all.py      # about 8 minutes on 2 CPU cores; no external data
```

| Script | Output |
|---|---|
| `s00_validate.py` | sharpness schedule and robust prior on validation layouts and shifts |
| `s01_benchmark.py` | all methods, all splits, `results/benchmark.csv`, `summary.json` |
| `s02_shift_analysis.py` | shift decomposition and oracle planners |
| `s03_feedback.py` | calibration exposure, parameter fit and replanning |
| `s04_twin.py` | JSON export and reload, virtual recipes, planned vs executed |
| `s05_figures.py` | `figures/f1`–`f4` |

`twinlitho_dose.ipynb` shows the results and figures. Seeds: starter 2026 (adjoint and
PSF draws are replayed so the starter ML is reproduced exactly), robust prior 2027,
fresh shifts 31415, validation shifts 99. Timing is wall-clock for planning only;
training and scoring are outside the timer, as in the starter.

## Video

`video/mic3_twinlitho_dose_video.mp4`, 1:37 narrated summary; `video/v0*.py` rebuild it.

## Credits

The simulator, v2 workflows and the example JSON come from
[TwinLitho](https://github.com/KenanElibol/TwinLitho) by Kenan Elibol (MIT, commit
4c700eb), copied unchanged. All data are generated procedurally. Our code is under the
MIT License.
