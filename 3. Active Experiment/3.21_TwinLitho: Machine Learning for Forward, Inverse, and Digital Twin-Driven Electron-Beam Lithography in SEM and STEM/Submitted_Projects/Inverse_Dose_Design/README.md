# twinlitho-inverse

> ### 🔬 [Visit the project website: prathampatil.github.io/twinlitho-inverse](https://prathampatil.github.io/twinlitho-inverse/)
> Draw, type or upload your own nanopattern and compare the host's dose plan with ours, computed live in your browser. Watch the 2-minute explainer video (also [on YouTube](https://youtu.be/mLCwednaLNg)), and see every result at a glance. **Start there**; this README is the technical reference.

**Threshold-aware inverse dose design for electron-beam lithography.** This is a submission to the MIC Hackathon 3 challenge *3.21 TwinLitho: machine learning for forward, inverse and digital twin-driven electron-beam lithography in SEM and STEM* (host: Kenan Elibol, MPI-FKF).

The task: given a binary target nanopattern (80 × 80 px, 0.5 nm/px), return a bounded dose map (0 to 4, threshold units) that prints the target after blur and threshold development. Scoring is mean IoU on three host splits: held-out layouts, unseen bowties, and a shifted process.

![Benchmark](figures/fig1_benchmark.png)

## Everything at a glance

![Host vs ours on every shape family and every test](figures/compare_all.png)

Host baseline (grey) against our margin solver (blue) on all 13 shape families and every test in this README; orange marks ours with robust planning or a calibration print. Drawn from the result CSVs by `python scripts/compare_all.py`. On 17 Dec every scoring script was rerun from a clean copy and reproduced every IoU in `results/` exactly (timings aside).

![Host vs ours on all 13 shape families, with dose maps](figures/before_after_all.png)

One unseen layout per family on the portal's SEM PMMA/Si process at 10 pA: the target, each planner's delivered dose and what it prints (`python scripts/before_after_all.py`). Our doses add assist exposure around features and push extra dose into corners and line ends, where the host's plan under-prints.

## All four beam and resist processes

The planner works on every process the host defines: SEM or STEM beam, PMMA/Si or HSQ/Si resist. It only needs the process's forward model, so nothing is retuned per process. Pooled over the three unseen-layout portal sweeps (`external_sweep.csv`, `path_eval.csv`, `new_shapes_eval.csv`; 21 shape families × seeds, 63 layouts per process), scored as the portal does (IoU after dwell-tick rounding):

| Process | Host v2 inverse | Ours | Ours, worst layout | Layouts where ours < host |
|---|---|---|---|---|
| SEM, PMMA/Si | 0.44 | **0.93** | 0.27 (1.5 nm dots, below the beam's resolution) | 0 of 63 |
| SEM, HSQ/Si | 0.52 | **0.96** | 0.83 | 0 of 63 |
| STEM, PMMA/Si | 0.71 | **1.00** | 0.99 | 0 of 63 |
| STEM, HSQ/Si | 0.84 | **1.00** | 1.00 | 0 of 63 |

`python scripts/per_process.py` prints this table. The fast-write planner was checked on the same four processes (`path_eval.csv`, `new_shapes_eval.csv`). The host's v1 benchmark, the stress test, the robust and closed-loop sealed tests and the power-law test use SEM PMMA/Si only, the hardest of the four. The website's playground runs all four.

## Results (host protocol, mean over layouts)

| Method | Held-out layouts (12) | Unseen bowties (8) | Process shift (12) | Time per layout |
|---|---:|---:|---:|---:|
| Uniform dose (host) | 0.129 | 0.652 | 0.003 | — |
| Physics, 35 steps (host) | 0.320 | 0.795 | 0.082 | 52 ms |
| Ridge ML (host, reference CSV) | 0.207 | 0.794 | 0.097 | 1.2 ms |
| Ridge ML + 5 refinement steps (host) | 0.240 | 0.762 | 0.069 | 12 ms |
| **Margin solver (ours)** | **0.928** | **0.979** | 0.198 | 45 ms |
| **Physics-loss CNN (ours)** | **0.949** | 0.935 | 0.222 | 13 ms |
| **CNN + 20 margin-solver steps (ours)** | **0.954** | **0.985** | 0.223 | 31 ms |

Separate category, outside the host's "nominal planner inputs" rule:

| Method | Process shift (12) |
|---|---:|
| Margin solver + **one calibration test print** (ours) | **0.818** |
| Oracle: margin solver with the true shifted process | 0.830 |

Every method has zero missing contours on held-out layouts and bowties. The host physics baseline misses 4 of 12. All per-layout rows, including Dice, contour distance and mean dose, are in [`results/benchmark.csv`](results/benchmark.csv), in the host's CSV format. Our reproduction of the host's Uniform and Physics 35 rows matches their reference CSV exactly; `scripts/run_benchmark.py` asserts this. Host ML rows are copied from their reference CSV.

## What we changed, and why it works

### 1. Margin loss instead of squared error (the main gain)

The host baseline fits the exposure to 1.4 × target with a squared error. Development is a hard threshold at exposure 1, so the only thing that matters is which side of 1 each pixel lands on. Squared error asks every exposed pixel to hit one value, which a blurred dose can't reach near edges. It also spends effort on pixels that already develop correctly.

We penalise each pixel only for being on the wrong side of the threshold, or inside a safety margin *m*, using a smooth hinge:

- inside the target: softplus(k · ((1 + m) − E)) / k
- outside the target: softplus(k · (E − (1 − m))) / k

We add a small dose cost λ·mean(dose) and solve with bounded L-BFGS-B, so 0 ≤ dose ≤ 4 holds exactly. Gradients come from the simulator's own adjoint (`tli/solver.py`). k = 24, m = 0.10 and λ = 1e-3 were chosen on our own validation layouts (seeds 50–61). The host test splits were not used for tuning (`results/tuning.csv`).

![Examples](figures/fig2_examples.png)

### 2. A CNN trained through the physics, with no dose labels

A small U-Net (`tli/cnn.py`) maps a target to a dose in one pass. It is trained by back-propagating the same margin loss through a PyTorch copy of the TwinLitho forward model. That copy matches the NumPy simulator to within 5e-7 (unit test). The network never sees a solver output, so it learns to solve the inverse problem itself. It beats the solver it replaces on held-out layouts (0.949 vs 0.928) and is 3.5× faster. On never-seen bowties it drops to 0.935, and 20 solver steps from its output bring that back to 0.985.

![CNN training](figures/cnn_training.png)

Training is quick and stable (`scripts/cnn_training_curve.py`, `scripts/plot_cnn_training.py`). After each epoch we scored the network on our 36 validation layouts, which it never trains on. Validation IoU goes from 0 after epoch 1 (the dose is still too low to print) to 0.81 by epoch 5, passes the margin solver (0.92) for good at epoch 13 and levels off at 0.95 from epoch 17. The dips at epochs 7, 12 and 16 come while the one-cycle learning rate is still high; it falls to zero by epoch 25. This curve comes from a rerun with the same data, settings and seed as `models/unet_nominal.pt`. CPU floating-point order makes the weights differ slightly (per-epoch loss within 4 %), but both models score 0.952 on validation.

### 3. Process shift: drift can't be averaged away, but it can be measured once

The host's shifted process moves the beam by (+2, +1) px (1 nm and 0.5 nm), lowers gain to 0.87 and widens the core blur to 1.35 nm. On 1–4 nm features, a 1 nm misregistration alone ruins IoU whatever the dose. So the nominal plan, our robust ensemble planner (0.251), and the CNN all stay near 0.2.

What does work is what a lab would do: expose one fixed calibration pattern, look at the developed result, and fit drift, gain and core width to it (`tli/shift.py`). On the host shift, the fit recovers drift exactly, gain to 0.875 (true 0.870) and core to 1.35 nm. Replanning with the fitted model gives 0.818 IoU, against 0.830 when the true process is known. On 8 other shifts drawn from a tolerance prior, the calibrated plan matches the oracle (0.914 vs 0.914). This uses one extra exposure, so it is reported separately from the protocol-compliant results.

![Process shift](figures/fig3_process_shift.png)

### 4. Physics check: what the "halo" really is (Monte Carlo)

We used our own validated single-scattering Monte Carlo electron simulator (`third_party/bse_sim`, from the author's buried-bse project, Joy 1995 physics) on bulk Si. It records where backscattered electrons re-cross the resist and how much energy they deposit there. At 30 keV the backscatter-to-forward energy ratio is η_E ≈ 0.49 (backscatter coefficient η = 0.163). The halo is about 2.5 µm wide (σ), and only 0.07 % of its energy lands within the 40 nm benchmark field (`results/mc_psf.csv`).

So the benchmark's 13 nm, 18 % halo is not substrate backscatter. At these scales, substrate backscatter is an almost uniform background whose level depends on pattern density over micrometres. It acts like a gain change of up to roughly 1 + 0.49 × (local density). That is the same kind of shift as the host's gain of 0.87, and it is another reason a calibration print, rather than a fixed model, is needed in practice. The MC has no fast secondary electrons, so it cannot validate a nm-scale halo from those. We only rule out substrate backscatter as its source.

**Secondary electrons (added 17 Dec).** The Monte Carlo now also counts secondary electrons (SE) that escape the Si surface (Lin & Joy 2005 model, calibrated for Si within ~15 % at 5-30 keV; `scripts/mc_se.py`, `results/mc_se.csv`). These enter the resist from below. At 30 keV the SE yield is δ = 0.057 per primary: about 0.039 made by the beam on its way in (SE1, within ~3 nm of the beam, so part of the core) and 0.018 made by backscattered electrons on their way out (SE2, following the micrometre-wide halo). With a mean SE energy of 2-10 eV and a 30-100 nm PMMA film, SE1 adds 0.07-1.2 % and SE2 0.03-0.6 % to the primary beam's energy deposit, against 49 % from backscattered electrons. The backscatter results are unchanged (η = 0.163). So substrate SE change nothing at the benchmark's scale: they neither explain the 13 nm, 18 % halo nor change the gain-like backscatter background. Two caveats: SE energy is not tracked by the model, so the 2-10 eV bracket is our assumption; and SE made inside the resist itself, which Manfrinato et al. (2014) tie to the nanometre-scale PSF, are still not modelled.

![MC halo](figures/fig4_mc_halo.png)

## Reproduce

Python 3.10+ on CPU. Total run time is about 25 minutes on 4 cores, most of it CNN training.

```bash
pip install -r requirements.txt
python scripts/tune_solver.py          # validation-only hyperparameter grid  (~4 min)
python scripts/run_benchmark.py        # host baselines + margin solver      (~1 min)
python scripts/process_shift.py        # robust / calibrated / oracle         (~3 min)
python scripts/train_cnn.py            # physics-loss U-Net, seed 0           (~11 min)
python scripts/run_cnn_benchmark.py    # CNN rows                             (<1 min)
python scripts/mc_psf.py               # Monte Carlo halo (needs numba)       (~2 min)
python scripts/mc_se.py                # substrate secondary electrons        (<1 min)
python scripts/make_figures.py
python scripts/robust_eval.py validate && python scripts/robust_eval.py test       # (~5 min)
python scripts/closedloop_eval.py validate && python scripts/closedloop_eval.py test  # (~8 min)
python scripts/select_eval.py validate  # feature-size switch, negative result     (~2 min)
python scripts/path_eval.py             # fast write planner + beam path            (~5 min)
python scripts/new_shapes_eval.py       # five new shape families                   (~4 min)
python scripts/powerlaw_tail.py         # power-law PSF tail stress test            (~2 min)
python -m pytest -q tests
```

A trained model is included at `models/unet_nominal.pt`, so `run_cnn_benchmark.py` runs without retraining.

**Timing protocol (host's):** `perf_counter` around dose prediction only. Training and forward scoring are outside the timer. The CNN is timed single-threaded. The solvers use NumPy's default threading. Machine: 4-core cloud CPU, no GPU.

## Data use and splits

- Host splits unchanged: train seeds 0–11, held-out 100–103 (lines, dots, rings), bowties 200–207, and the shifted process (dx = 4, dy = 0, gain = 0.87, core = 1.35). The planner always gets the nominal process, except in the clearly labelled calibrated and oracle rows.
- Hyperparameters: validation seeds 50–61 only.
- CNN training: 2000 procedurally generated lines, dots and rings layouts from seeds 1000–2999, generated with the host's own `geometry()`. This is more layouts than the host's 36, but from the same generator and families. Bowties are never seen in training.
- Process-shift prior (drift ±2 px, gain ±15 %, core ±30 %) was fixed as a generic tolerance. Strategy choice was made on 8 shifts sampled from it (`results/process_shift_validation.csv`), not on the host's shift. The host's shift lies inside this prior.

## Testing on the host's v2 engine, its portal, and unseen layouts

The host also ships a v2.0 engine (`twinlitho_workflows.py`, vendored in `third_party/twinlitho/`) and an evaluation portal, `challenge.html` in the host repo. The portal scores a pair of JSON files: the planned dose (inverse IoU) and the same dose after a virtual instrument turns it into whole dwell ticks (virtual IoU). `tli/v2.py` runs our margin solver on the exact v2 physics (probe-widened core, truncated kernels), then refines the dose on the instrument's dose grid (one tick = 0.133 dose units at 10 pA), so planned and delivered doses are the same map.

```bash
# The portal's default case, SEM PMMA/Si bowtie seed 2026 at 10 pA -> two JSON files in submissions/
python scripts/external_eval.py case
# Any preset, family or seed, or your own 80 x 80 target (image, white = expose; or .npy)
python scripts/external_eval.py case --mode STEM --material HSQ/Si --family rings --seed 12345
python scripts/external_eval.py case --mask my_shape.png
# Unseen-layout sweep: 4 presets x (4 host families + crosses, L-bends, letters, random polygons) x 3 new seeds
python scripts/external_eval.py sweep        # -> results/external_sweep.csv (~10 min)
# Hidden process: plan on nominal settings, score on random drift, gain and blur
python scripts/external_eval.py blind
```

Upload `*_inverse.json` and `*_digital_twin.json` to the portal. We checked the default pair with the portal's own JavaScript `evaluatePair`, run in headless Chromium: it accepts the files and gives the scores below.

| Test | Host v2 inverse | Ours |
|---|---|---|
| Portal default case (inverse / virtual IoU) | 0.756 / 0.756 | **0.967 / 0.967** |
| Host families, new seeds, 4 presets (mean virtual IoU, n = 48) | 0.557 | **0.955** |
| Shapes the host never generates, 4 presets (n = 48) | 0.703 | **0.978** |
| Hidden process shift, 40 layouts: plan on nominal / on true settings | | 0.402 / 0.823 |

Our worst unseen case is SEM PMMA/Si dots seed 7002 (IoU 0.27): 9-pixel dots, 1.5 nm across, under an effective core blur of 1.39 nm. Those dots are below what this beam can resolve, so no dose map prints them separately. The blind test repeats the main lesson: an unknown drift ruins any plan, so measure the process first (one calibration print, `tli/shift.py`).

## Are we gaming the scorer? A stress test on hidden physics

Every score above is measured with the same simulator that the planner optimised against. A plan can exploit that model's exact blur, threshold and pixel grid, so the score may say more about fitting the scorer than about printing well. `scripts/stress_test.py` breaks that link. Plans are made on the nominal model as usual, then scored by an independent simulator, written separately (padded FFT, not the host's code), with physics changes the planner is never told about. It first checks that this simulator agrees with the host's at nominal settings. Layouts are 16 unseen ones (SEM PMMA/Si, new seeds, host families and novel shapes).

| Hidden change | Uniform | Host v2 inverse | Ours | Ours, dwell ticks | Ours, no margin |
|---|---|---|---|---|---|
| none | 0.20 | 0.44 | 0.94 | 0.95 | 0.91 |
| gain -8 % / +8 % | 0.14 / 0.29 | 0.39 / 0.53 | 0.82 / 0.84 | 0.84 / 0.86 | 0.68 / 0.81 |
| beam core 25 % wider | 0.13 | 0.33 | 0.69 | 0.69 | 0.65 |
| half-pixel drift | 0.20 | 0.46 | 0.81 | 0.81 | 0.80 |
| 5 % shot noise | 0.20 | 0.44 | 0.94 | 0.95 | 0.91 |
| 3 % resist threshold variation | 0.21 | 0.45 | 0.92 | 0.93 | 0.88 |
| 0.5 nm acid diffusion | 0.18 | 0.42 | 0.91 | 0.91 | 0.88 |
| 8 % exponential PSF tail | 0.18 | 0.42 | 0.91 | 0.92 | 0.88 |
| all of these, milder, at once | 0.12 | 0.32 | 0.65 | 0.66 | 0.60 |
| process window (share of dose scales 0.80-1.20 with IoU >= 0.9) | 0.00 | 0.04 | 0.25 | 0.32 | 0.20 |

What this says, honestly:

- The ranking holds under every change: our plans beat the host's everywhere, so the gap isn't an artefact of scoring on the planning model.
- The safety margin earns its keep: removing it lowers every row, most for a dose that is 8 % low (0.82 vs 0.68).
- The absolute numbers are optimistic. A beam 25 % blurrier than modelled, or several small errors together, takes us from about 0.94 to 0.65-0.69. The process window is narrow: IoU 0.9 survives only about ±5 % dose error. Knowing the real blur and gain, from a calibration print, matters more than any planner change.
- Noise that averages out (shot noise, resist variation) costs almost nothing. Systematic errors (blur, gain, drift) cost the most.

Run it with `python scripts/stress_test.py` (about 5 minutes; writes `results/stress_test.csv`).

## A planner that tolerates dose and blur errors

`tli/robust.py` plans one dose map against a grid of nine plausible processes: dose x 0.9 / 1.0 / 1.1 and beam blur x 0.9 / 1.0 / 1.3 (the "wide" grid; "narrow" is half as wide). It minimises either the average margin loss over the grid or a soft maximum, which focuses on the processes the plan handles worst. Drift is left out on purpose: averaging over drift smears the plan, so drift is measured with a calibration print instead.

**Protocol, so the test cannot be tuned to:** `scripts/robust_eval.py validate` tries 8 settings (grid width x average/worst-case x margin 0.10/0.15) on validation layouts (seeds 12000+) under random lab errors (RNG seed 1). Each trial draws dose ±10 %, blur -10 % to +30 %, sub-pixel drift ±0.5 px, shot noise up to 5 %, resist variation up to 3 %, diffusion up to 0.5 nm and a PSF tail up to 8 %, all scored by the independent FFT simulator. The rule fixed in advance picks the best mean IoU under lab errors, and writes it to `results/robust_choice.json`: wide grid, worst-case, margin 0.10. `scripts/robust_eval.py test` refuses to run without that file. It then runs once, with no tuning, on new layouts (seeds 13000+) and new errors (RNG seed 2).

Sealed test, 16 unseen layouts, SEM PMMA/Si, mean IoU:

| | Host v2 inverse | Ours, nominal | Ours, robust (frozen) |
|---|---|---|---|
| No error | 0.30 | 0.85 | 0.87 |
| Random lab errors, mean of 6 per layout | 0.24 | 0.62 | **0.71** |
| Random lab errors, worst of 6 | 0.17 | 0.45 | **0.58** |
| Process window (dose scales 0.80-1.20 with IoU >= 0.9) | 0.01 | 0.20 | **0.32** |
| Dose -8 % / +8 % | 0.23 / 0.41 | 0.73 / 0.74 | 0.81 / 0.79 |
| Beam blur +25 % | 0.19 | 0.54 | 0.69 |
| Half-pixel drift | 0.30 | 0.73 | 0.75 |
| All errors together, milder | 0.18 | 0.54 | 0.68 |
| Time per plan | 44 ms | 37 ms | 3.0 s |

Caveats:

- The blur +25 % and dose ±8 % rows lie inside the planner's grid, so a gain there is expected. Drift, diffusion, PSF tail and noise are not in the grid. There the gain is small (0.73 to 0.75 for drift) or none (diffusion).
- It is 80 times slower than the nominal solver, because it simulates nine processes per step.
- On 3 of the 16 layouts it is slightly worse or equal under lab errors. The largest loss is the L-bend seed 13001, 0.91 to 0.84.
- Absolute IoU under realistic errors is still only about 0.7. Measuring the real blur and dose remains the biggest win.

### Switching planners by feature size does not help (negative result)

On a perfect beam the robust plan lost accuracy on one dot array (IoU 1.00 to 0.94), so we tried planning robustly only when the pattern's smallest feature is wide enough (`tli/select.py`; feature width = 2 × the largest inscribed radius of each shape). `scripts/select_eval.py validate` scored both planners on 32 fresh validation layouts (seeds 16000-16003, lab-error RNG seed 5) and applied a rule fixed in advance: pick the threshold with the best mean of perfect-beam IoU and mean IoU under lab errors.

| Robust when smallest feature >= | Robust on | Perfect beam | Lab errors, mean | Lab errors, worst |
|---|---|---|---|---|
| 0 nm (always robust) | 32/32 | **0.922** | **0.740** | **0.590** |
| 2.0 nm | 25/32 | 0.911 | 0.729 | 0.584 |
| 3.0 nm | 18/32 | 0.916 | 0.698 | 0.524 |
| 4.0 nm | 8/32 | 0.913 | 0.673 | 0.466 |
| never (always nominal) | 0/32 | 0.911 | 0.665 | 0.450 |

Every threshold is worse than always planning robustly, even on a perfect beam. On features under 2.5 nm the robust plan still wins on average (perfect beam 0.87 vs 0.84, lab errors 0.59 vs 0.51). The losses are scattered across sizes (a 1.4 nm dot array 0.83 to 0.72, a 2.8 nm one 0.97 to 0.92), so feature size does not predict them. The rule froze "always robust" (`results/select_choice.json`), which is the existing robust planner, so we did not spend the sealed test layouts (17000+) on it.

## Closing the loop: measure the machine, then plan

`tli/closedloop.py` does what a lab would do. It prints a fixed calibration pattern (lines of three widths and a row of dots) twice, at dose 1.3 and dose 2.2, on the real machine. Two doses are needed because one threshold print cannot tell a dose error from a blur error. It then fits the model's whole-pixel drift, gain and beam blur to both prints (a grid search, about 1 s), and plans with the robust planner around the fitted values. That covers what the fit cannot see: sub-pixel drift, diffusion, noise and fit error.

**Protocol** (`scripts/closedloop_eval.py`): each trial is a new hidden "machine". It has the lab errors of the robust test, plus an unknown whole-pixel drift on top of the nominal one (dx -2 to +3 px, dy -2 to +2 px). Validation (layouts 14000+, RNG seed 3) compared three variants: calibrate, then plan with the nominal planner, robust narrow or robust wide. The rule fixed in advance froze the best mean IoU, which was robust narrow (0.877, vs 0.869 wide and 0.852 nominal). The sealed test ran once on layouts 15000+ with RNG seed 4: 16 unseen layouts, 4 machines each.

| Planner | Mean IoU | Worst of 4 machines | Time |
|---|---|---|---|
| Host v2 inverse | 0.23 | 0.19 | 51 ms |
| Ours, nominal (open loop) | 0.45 | 0.30 | 46 ms |
| Ours, robust (open loop) | 0.49 | 0.32 | 3.3 s |
| **Calibrate, then robust plan (frozen)** | **0.83** | **0.76** | 3.9 s + two test prints |

The closed loop is never worse than an open-loop planner on any of the 16 layouts. Its weakest cases are the smallest features: dots seed 15001 at 0.44, and rings at 0.61 and 0.76. Those features are near the beam's resolution, so any blur left unmeasured costs them a lot. The cost is two extra exposures per machine or session, which is standard practice in e-beam labs (dose tests).

## Writing faster on the digital twin: fewer shots, shorter path

The host's v2 brief also asks for a better beam path. Its virtual instrument estimates write time as the sum of dwell times plus a 0.1 µs settle per shot. At the default 10 pA one unit of dose is only a 0.075 µs dwell, so **settling, not dose, dominates**. Our nominal plan spends about half its time settling, because it adds faint assist shots outside the target to shape the exposure.

`tli/path.py` attacks both parts:

- **Fewer shots (`fast_plan`).** Start from the nominal plan. Repeatedly switch off the faintest 20 % of shots, re-solve the margin loss on the remaining pixels, snap to whole dwell ticks there, and keep the cut only if the quantized IoU (what the portal scores) stays at least at the nominal plan's and the estimated time falls; otherwise try half as many. A final pass raises the dose cost on the same pixels while IoU holds. About 2 s per layout.
- **Shorter path (`short_path`, `ordered_recipe`).** The host's time estimate and score do not depend on scan order: every shot pays the same settle. On a real pattern generator, though, a blanked jump across the field needs a full settle, while a step to the next pixel does not. Under that assumption (ours, not the host's), we visit each connected shape in a serpentine and the shapes nearest-first. `ordered_recipe` writes the host's recipe with its commands in that order; dwells and delivered dose are unchanged.

`python scripts/path_eval.py`: 96 unseen layouts (4 presets × 8 shape families × seeds 18000-18002). The fast planner's two settings were fixed on the portal's default case only, before this sweep ran. Mean per layout:

| | Host v2 inverse | Ours, nominal | **Ours, fast write** |
|---|---|---|---|
| Portal IoU (after dwell ticks) | 0.603 | 0.979 | **0.980** |
| Shots | 761 | 1418 | **782** |
| Estimated write time (host model) | 179 µs | 292 µs | **223 µs** |
| IoU under random lab errors | 0.53 | **0.83** | 0.82 |
| Long jumps (> 1 px), serpentine → short path | 73 → 29 | 98 → 59 | 106 → 61 |
| Blanked travel, serpentine → short path | 400 → 96 nm | 423 → 198 nm | 505 → 181 nm |

- The fast planner is never less accurate or slower than the nominal plan on any of the 96 layouts. It cuts write time by 25 % at the median (up to 58 %), and is faster than the host's own plan on 16 layouts while printing far better. On the portal's default case it goes from 1567 to 519 shots and 316 to 206 µs at IoU 0.968 (`python scripts/external_eval.py case --planner fast`); the host plan takes 202 µs at 0.756.
- **Cost:** fewer assist shots leave a little less slack for process errors. Mean IoU under random lab errors falls by 0.012, and by more than 0.05 on 11 of 96 layouts (worst 0.15). For a known, well-calibrated tool, use the fast plan; when the process is uncertain, the extra shots are cheap insurance.
- **What it does and does not change.** It never touches the instrument: beam current (10 pA), dwell tick (0.01 µs), dwell limits and settle (0.1 µs per shot) are the host's defaults. Total dwell, i.e. total dose, stays within 5 % of the nominal plan at the median; the time saved is settle on removed shots. Each remaining shot dwells longer (0.11 → 0.23 µs on average), and many sit at or near the benchmark's dose cap of 4 (0.30 µs at 10 pA): the plan concentrates dose into fewer, hotter shots (`figures/fast_write.png`). The cap is respected and the instrument clips no shot, but a real resist could respond differently to such concentrated shots (heating, charging, dose-rate effects) than the linear benchmark model assumes. We have not tested that.
- **Second check, five more shape families** (`python scripts/new_shapes_eval.py`): spirals, combs, stars, checkerboards and wires with isolated dots, 60 layouts, generated after the planner was fixed. Portal IoU 0.975 → 0.976, never lower on any layout; write time 239 → 176 µs (median −27 %); total dwell 128 → 121 µs; IoU under lab errors 0.845 → 0.837. The one large robustness loss is a checkerboard on STEM HSQ (−0.24), where corner-touching squares depend on the faint shots between them.
- The fast planner is an option, not the default: the main results and the submitted portal files use the nominal and robust plans.
- The short path cuts long jumps by 40-60 % and blanked travel by 50-75 % for every planner. This matters only under our jump-settle assumption; the host's model and the portal score are unaffected by order. Writing neighbouring pixels back to back can also worsen charging on insulating substrates, where randomised write orders are used to reduce it (Mun et al. 2004, see `docs/RELATED_WORK.md`). So the short path is an analysis, not a recommendation.

## Related work and a literature check

`docs/RELATED_WORK.md` checks each claim here against published work, found through the Valency research corpus. In short: a threshold-aware cost, label-free physics-trained networks, robust planning over process variations and shot-count reduction all have precedents in optical inverse lithography (e.g. Yu & Yu 2010; Chen et al. 2022; Shen et al. 2011; Wu et al. 2015). Our contribution is applying them to this benchmark and testing them honestly. The check changed two things: measured e-beam PSFs follow a power law far better than a double Gaussian (Hougs et al. 2026), so we added a power-law-tail stress test (`scripts/powerlaw_tail.py`: nominal 0.95 → 0.92 at a 15 % tail, robust 0.94); and write order affects charging (Mun et al. 2004), so the short beam path is not recommended.

## Limitations and failures

- The CNN is trained for one nominal process. Like every planner here, it can't fix drift it doesn't know about.
- Our worst held-out case is a sparse dot array (dots seed 103, IoU 0.81, figure 2, bottom row). Its dots are 1.8 nm across, close to the 1.1 nm core blur, so a few edge pixels are always wrong, and each one costs a lot of IoU on so few pixels.
- The robust ensemble planner costs about 10× more time and slightly *lowers* validation IoU (0.45 vs 0.46). Averaging over drift blurs the plan instead of hedging it. We report it as a negative result.
- Write-time results use the host's settle model; the path ordering uses our own jump-settle assumption, not a measured stage. Beam-current choice, dose-dependent settle and pattern-generator dynamics are not modelled.
- The Monte Carlo uses bulk Si and a thin-resist approximation. It models secondary electrons escaping the substrate (Lin & Joy 2005) but not those made inside the resist, and has no resist chemistry.

## Layout

```
tli/solver.py        margin loss + L-BFGS-B inverse solver
tli/cnn.py           PyTorch forward model, U-Net, physics-loss training
tli/shift.py         robust ensemble, calibration pattern + fit
tli/bench.py         host protocol: splits, processes, scoring, CSV
tli/v2.py            host v2 engine adapter, dwell-tick refinement, portal JSON
tli/robust.py        planner over a grid of dose/blur variants
tli/closedloop.py    two calibration prints, fit drift/gain/blur, then plan
tli/select.py        feature-size switch between planners (negative result)
tli/path.py          fewer shots and a shorter beam path for the v2 digital twin
scripts/             one script per result (see Reproduce)
results/             benchmark.csv and all intermediate tables/logs
figures/             figures 1–4, before/after, explainers
docs/                project website (index.html, assets/, media/ with the explainer video), summary (SUMMARY.md, SUMMARY.pdf),
                     video_slides.pdf (the 13 slides as shown in the video), related work, Valency notes
third_party/         TwinLitho simulator (MIT, unchanged, upstream commit in UPSTREAM_COMMIT); bse_sim MC
```

## Timeline, credits and disclosure

**Timeline.** All work was done during MIC Hackathon 3 (15–17 December 2026). Nothing was started before the hackathon:

- `buried-bse` (the Monte Carlo electron simulator, vendored here in `third_party/bse_sim`): repository created 15 Dec 2026, first code commit 15 Dec 2026, 14:38 UTC ([commit history](https://github.com/prathampatil/buried-bse/commits/main)).
- This repository: first commit 16 Dec 2026, 10:14 UTC ([commit history](https://github.com/prathampatil/twinlitho-inverse/commits/main)).

**External code and data.**

- Challenge, simulator, baselines, data splits and reference results: Kenan Elibol (MPI-FKF), [KenanElibol/TwinLitho](https://github.com/KenanElibol/TwinLitho), MIT licence. Vendored unchanged in `third_party/twinlitho` at upstream commit 54b9523 (`UPSTREAM_COMMIT`, `LICENSE`).
- Libraries: NumPy, SciPy (L-BFGS-B), PyTorch, Matplotlib, Numba (Monte Carlo only) and pytest. Playwright/Chromium was used only to check our portal files with the host's own `challenge.html` scoring script.
- Physics models in the Monte Carlo are published ones, cited in the `third_party/bse_sim` source: single-scattering Monte Carlo after D. C. Joy, screened Rutherford elastic scattering, Joy–Luo modified Bethe energy loss, and the Lin & Joy (2005) secondary-electron model.
- Papers that the methods build on, found with the Valency research corpus, are cited in `docs/RELATED_WORK.md` and `docs/SUMMARY.pdf`; how Valency was used is in `docs/VALENCY.md`.
- No pretrained models are used. The U-Net in `models/` was trained from scratch here (`scripts/train_cnn.py`).
- Slide and website colours: combination No. 312 from Sanzo Wada's *A Dictionary of Color Combinations*. Fonts on the website: Inter, JetBrains Mono and Space Grotesk (Google Fonts, SIL Open Font License).

**AI assistance.** This project was developed by Prathamesh Patil with Claude (Anthropic) as an AI coding and writing assistant. Prathamesh chose the challenge and the direction of the work, made the decisions on method and evaluation, and checked the results. Claude wrote much of the code, figures and text under that direction. Commits made with Claude's help carry a `Co-Authored-By: Claude` trailer.

## Credits

Challenge, simulator and baselines: Kenan Elibol (MPI-FKF), [KenanElibol/TwinLitho](https://github.com/KenanElibol/TwinLitho), MIT licence. Monte Carlo: the author's [buried-bse](https://github.com/prathampatil/buried-bse) simulator (vendored in `third_party/bse_sim`). Built for MIC Hackathon 3, December 2026, by Prathamesh Patil (TU Wien, team Single Electron).
