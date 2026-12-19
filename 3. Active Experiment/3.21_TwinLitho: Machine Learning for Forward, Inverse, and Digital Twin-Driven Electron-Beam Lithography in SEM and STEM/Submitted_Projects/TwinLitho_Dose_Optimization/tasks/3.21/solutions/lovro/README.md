# 3.21 TwinLitho: inverse dose planning that optimises what is scored

**Headline (official splits, notebook metrics, `results/summary.json`):**

| method | Held-out IoU | Bowties IoU | Process-shift IoU | edge (held-out) | missing contours | mean dose | time/layout |
|---|---|---|---|---|---|---|---|
| Uniform (baseline) | 0.129 | 0.652 | 0.003 | 2.45 nm | 6/12 | 0.29 | 0 ms |
| Physics 35 (baseline) | 0.320 | 0.795 | 0.082 | 0.79 nm | 4/12 | 0.33 | 46 ms |
| **Ours-L** (developed-pattern loss, L-BFGS-B) | **0.993** | **1.000** | 0.220 | 0.00 nm | 0/12 | 0.52 | 265 ms |
| **Ours-ML** (physics-trained U-Net, one pass) | 0.968 | 0.996 | 0.212 | 0.02 nm | 0/12 | 0.62 | **8 ms** |
| **Ours-ML + refine** | 0.992 | 1.000 | 0.216 | 0.01 nm | 0/12 | 0.58 | 98 ms |
| Ours-L robust (generic ensemble) | 0.731 | 0.922 | 0.329 | 0.30 nm | 0/12 | 0.67 | 3.2 s |
| **Ours closed-loop** (1 calibration exposure → fit → plan) | 0.989 | 1.000 | **0.959** | 0.01 nm | 0/12 | 0.52 | 0.55 s |

The reference notebook's ML reaches 0.0–0.15 IoU on these splits (`reference-results/benchmark.csv`).
Per-layout rows: `results/benchmark.csv` (same fields as the reference CSV). Figures: `results/iou_bars.png`,
`results/failure_shift.png`. Hardware: Apple M5 CPU, single process per split, times are wall-clock per layout.

## Method

**Why the baseline fails.** Physics-35 fits the *exposure* to 1.4 inside and 0 outside with squared error. What is scored
is the *developed* pattern (exposure ≥ 1). Squared error spends its effort on the exposure level deep inside
features and in the background instead of on which side of the threshold each pixel falls. On dense layouts the
proximity halo then pushes whole regions over or under the threshold.

**Ours-L (`solver.py`).** We minimise a class-balanced logistic (softplus) loss on the soft developed pattern
σ(c·(e−1)), inside e ≥ 1+m and outside e ≤ 1−m, plus a 10⁻³ dose penalty. It is solved with L-BFGS-B, with exact gradients
through the twin's adjoint and the dose cap [0, 4] as box constraints. A continuation in the development contrast,
c = 4 → 8 → 16 → 32 → 64, starts with a smooth landscape and ends at the hard threshold. The margin m = 0 and the
schedule were chosen on **validation layouts (seeds 300–303)**, never on the test or bowtie seeds (`tune2.py`,
`tune_val.json`).

**Ours-ML (`mlmodel.py`, `train_models.py`).** A small U-Net (3 input channels: target, tanh signed distance to the
edge, and target density at the halo scale) outputs dose = 4·sigmoid(·), so the cap holds by construction. It is
trained **without dose labels**: the loss is the same developed-pattern loss evaluated through a differentiable
torch copy of the twin (agrees with the numpy twin to 7.6·10⁻⁷). Training targets are random generic shapes
(rectangles, ellipses, wedges, ring segments: 35 %) and lines/dots/rings layouts with random seeds, **excluding
the test (100–103), bowtie (200–207) and validation (300–303) seeds**. It never saw a bowtie and scores 0.996 on
them. Training: 2000 steps × 16 layouts, about 27 min on CPU (`train_nominal.log`).

**Closed loop (`calib.py`).** Write one 5×5 calibration pattern (square widths 2–8 px × doses 1.2–4.0) on the
evaluator's process and observe only its developed binary mask. Fit gain, core width and integer drift by maximum
likelihood: a soft-development BCE, with an integer drift grid followed by Nelder–Mead. Then re-plan with Ours-L on the
fitted twin. On the published shift (true g 0.87, core 1.35, d(4,0)) the fit gives g 0.882, core 1.378, d(4,0).
It also recovers random hidden processes to within a few percent (`python calib.py`). It costs one extra exposure,
reported separately because it is a different protocol from the open-loop baselines.

## Failure analysis (`results/failure_shift.png`)

Open-loop plans that are perfect on the nominal process (IoU 0.99) fail under the published shift (0.22): the
4-pixel drift moves every ring, and the 13 % lower gain shrinks the developed features. Robust optimisation over a
*generic* uncertainty set (gain ±15 %, core −15/+25 %, ±1 px drift) reaches only 0.33. It cannot anticipate a 2-px
extra drift, and it pays for robustness on the nominal process (0.73). The robust U-Net is weaker still: the
ensemble objective is hard to learn (training loss 0.36 vs 0.008). The lesson is that a 4-px drift has to be
*measured*, and one calibration exposure is enough (0.959). The remaining closed-loop errors are single pixels at
ring edges, where the fitted core (1.378) differs slightly from the truth (1.35).

## v2.0 extension (`v2_drive.py`, `results/v2/`), kept separate from the benchmark table

Planned on the v2 model (SEM PMMA/Si, 30 keV, 2 nm probe → effective core σ = hypot(1.1, 2/2.355) nm), exported to
JSON, reloaded with `load_result`, forward-simulated (identical IoU), and driven as a virtual recipe. Instrument
assumptions: 10 nA, dwell tick 0.01 µs (one tick ≈ 0.133 dose units), 0.01–100 µs, 0.1 µs settle, serpentine, threshold 300 µC/cm².

| layout | v2 physics inverse | ours planned | ours executed | dose RMSE | skipped / clipped | est. time |
|---|---|---|---|---|---|---|
| bowtie/2026 | 0.756 | 0.998 | 0.998 | 0.016 | 201 / 0 | 0.31 ms (1023 cmds) |
| rings/101 | 0.497 | 0.960 | 0.958 | 0.023 | 613 / 0 | 0.66 ms (2541 cmds) |
| lines/100 | 0.000 | 1.000 | 1.000 | 0.017 | 637 / 0 | 0.39 ms (1284 cmds) |

Skipped points are halo-correction doses below half a dwell tick. They do not change the developed pattern.
Recipes: `results/v2/*_recipe.csv`. Limitation: the recipe model has no beam-settling dependence on jump length
and no charging; the plan was not re-optimised for dwell quantisation (it did not need to be here).

## Data use and reproduction

No tuning on test layouts or on the shifted process. Validation seeds 300–303 were used for margin and schedule.
The U-Net training seeds exclude all evaluation seeds (`mlmodel.EXCLUDE`).

```bash
cd t3.21 && source ../.venv/bin/activate     # numpy, scipy, torch 2.x (CPU), TwinLitho at ../ext/TwinLitho
python train_models.py nominal && python train_models.py robust   # about 27 min each on CPU (seeds 0 / 1)
python bench.py          # all splits and methods -> results/benchmark.csv, results/summary.json
python figures.py        # iou_bars.png, failure_shift.png
python v2_drive.py       # v2.0 extension
```
