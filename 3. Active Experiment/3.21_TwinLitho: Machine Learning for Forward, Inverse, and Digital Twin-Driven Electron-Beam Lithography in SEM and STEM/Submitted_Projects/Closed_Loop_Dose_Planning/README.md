# TwinLitho 3.21: hybrid dose planning, digital-twin execution and a closed-loop Claude agent

Solo entry by Mehedi Hassan Dipu (PhD Candidate, Materials Science and Engineering, University of Connecticut) to Machine Learning for Microscopy Hackathon 3, challenge 3.21 (TwinLitho, Kenan Elibol, MPI-FKF).
The benchmark simulator, seeds and scoring are the upstream ones ([KenanElibol/TwinLitho](https://github.com/KenanElibol/TwinLitho), MIT). `twinlitho.py` is vendored unchanged. Everything runs on a CPU.

**Links:** [Video](https://youtu.be/FW8OoUnWJXg) | [Code](https://github.com/mehedihassandipu/twinlitho-3-21) | [2-page summary (PDF)](submission/TwinLitho_3.21_summary.pdf) | [Project description](submission/description.txt)

## What we found

1. **The official physics baseline is held back by its loss, not by the physics.** It minimises exposure error against 1.4 x the target. If you optimise the *developed pattern* instead (soft IoU through the threshold, same 35 steps), held-out IoU goes from 0.32 to 0.85. Many layouts that look unreachable in the baseline table are not.
2. **A small U-Net trained through the differentiable forward model** (no labels, no solver output) plans a dose in about 8 ms and scores 0.97 on held-out layouts. Five physics refinement steps are what make it work on the unseen bowtie family (0.968 to 0.994).
3. **Open-loop planning cannot fix a process shift**, however it is trained. The target contains no information about the drift. A measure, diagnose, re-plan loop can: with a rule-based stand-in for the agent, mean IoU under a hidden shifted process goes from 0.23 to 0.82 in at most 6 virtual exposures (fresh layouts, fresh process). With Claude as the agent (v1 tools) the final IoU on the two fresh shifts is 0.85 to 0.92. With a calibration tool added (v2), it is 0.965 on a third shifted process that was never looked at before it was run (three runs: 0.965, 0.963, 0.965).
4. **The digital twin** turns a dose map into beam coordinates, dwell times and a scan order, and shows when instrument limits matter.

## Results (mean per-layout IoU; full tables with Dice, contour distance, undefined contours, dose and timing in [`results/RESULTS.md`](results/RESULTS.md))

| Method | Held-out layouts | Unseen bowties | Process shift | ms / layout |
|---|---|---|---|---|
| Uniform | 0.129 | 0.652 | 0.003 | 0 |
| Physics 35 steps (official baseline) | 0.320 | 0.795 | 0.082 | 53 |
| Physics-TA 35 steps (threshold-aware, ours) | 0.848 | 0.978 | 0.191 | 120-220 (PyTorch) |
| **U-Net (ours)** | **0.967** | 0.968 | **0.221** | 7-10 |
| **U-Net + 5 refine steps (ours)** | **0.968** | **0.994** | **0.224** | 23-31 |

Fresh evaluation on seeds and processes never used for any design decision (layouts 300-303 and bowties 300-307; shift A: drift (5,-2) px, gain 0.90, core 1.25 nm; shift B: drift (0,1) px, gain 0.80, core 1.50 nm):

| Method | Fresh layouts | Fresh bowties | Fresh shift A | Fresh shift B |
|---|---|---|---|---|
| Physics 35 (official) | 0.388 | 0.795 | 0.130 | 0.030 |
| Physics-TA 35 | 0.897 | 0.978 | 0.225 | 0.099 |
| U-Net + 5 refine steps | 0.977 | 0.993 | 0.235 | 0.173 |

Closed loop, rule-based stand-in for the agent, up to 6 virtual exposures (mean IoU at the first exposure, which is the open-loop plan, then at the last):

| Process | Layouts | First | Last |
|---|---|---|---|
| Public shift | held-out 100-103 | 0.221 | 0.860 |
| Hidden shift | held-out 100-103 | 0.075 | 0.661 |
| Fresh shift A | fresh 300-303 | 0.233 | 0.823 |
| Fresh shift B | fresh 300-303 | 0.165 | 0.692 |

Same loop, driven by Claude (`claude-sonnet-5-5`, live API, same four tools, 12 layouts per row). "Last" is the IoU of the final exposure, which is the number that counts; "Best" is the best exposure seen during the loop.

| Process | Layouts | First | Last | Best | Rule-based last |
|---|---|---|---|---|---|
| Public shift | held-out 100-103 | 0.221 | 0.899 | 0.900 | 0.860 |
| Hidden shift | held-out 100-103 | 0.075 | 0.787 | 0.856 | 0.661 |
| Fresh shift A | fresh 300-303 | 0.233 | 0.915 | 0.943 | 0.823 |
| Fresh shift B | fresh 300-303 | 0.165 | 0.849 | 0.861 | 0.692 |

Claude (v1) beats the rule-based policy on every process. The weak spots are rings and layouts where nothing develops at first: the agent has to guess gain and blur from a few summary numbers and sometimes overshoots on its last exposure.

**v2 of the loop (adds a `calibrate_twin` tool and a sharper refinement optimiser; see "Closed-loop agent" below).** Same Claude model, same 12 layouts per row, last-exposure IoU. v1 columns are copied from the table above.

| Process | Layouts | First | v1 Claude last | v2 Claude last | Status |
|---|---|---|---|---|---|
| **Fresh shift D** (3 runs) | new 500-503 | 0.132 | n/a | **0.965** (0.9654, 0.9634, 0.9654) | clean: fixed and declared before it was run, never looked at offline |
| Fresh shift B | fresh 300-303 | 0.165 | 0.849 | 0.968 | seen while building v2 |
| Fresh shift A | fresh 300-303 | 0.233 | 0.915 | 0.986 | seen while building v2 |
| Public shift | held-out 100-103 | 0.221 | 0.899 | 0.974 | seen |
| Hidden shift | held-out 100-103 | 0.075 | 0.787 | 0.954 | seen |
| Fresh shift C | new 400-403 | 0.041 | n/a | 0.890 | used to debug v2 |

On shift D the per-family means are lines 0.996, dots 0.97, rings 0.92, with about four exposures per layout. Shift C is the weak spot: one dots layout (seed 401) never developed anything in six exposures and ended at 0. Per-run CSVs and transcripts are in `results/agent_runs_v2/`.

![IoU by split](results/fig_iou_by_split.png)

## Method

- **Planner.** U-Net (118,769 parameters, 3 levels) with two input channels: the target and the nominal adjoint of the target. Output is a dose in [0, 4] (4 x sigmoid).
- **Training.** 3,000 procedural layouts (lines, dots, rings; seeds 1000-1999; no bowties). The loss is evaluated *through a differentiable PyTorch copy of the simulator* (matches the numpy one to 7e-7; autograd matches the adjoint): soft IoU + BCE of the soft developed pattern, exposure MSE, small dose penalty. AdamW, one-cycle learning rate 2e-3, 2,000 steps, batch 32, seed 2026. Checkpoint chosen on validation seeds 2000-2039.
- **Refinement.** k projected Adam steps (lr 0.05) on the same loss through the nominal twin, starting from the U-Net dose.
- **Physics-TA.** The same Adam refinement started from 1.6 x target, 35 steps. This is the fair "better physics" comparison at the official budget.
- **Scoring.** Every dose is scored with the original numpy simulator, hard threshold at exposure 1, original `metrics()`. Doses are checked to be finite and inside [0, 4].

The U-Net learned to put dose on edges and corners and less in large interiors, which is a proximity-effect correction (see `results/fig_examples_nominal.png`).

## What did not work

A U-Net trained over a distribution of drift, gain and core width (`weights/unet_robust.pt`) did **not** help: 0.214 on the public shift (0.221 for the nominal model), worse nominal accuracy (0.906 vs 0.967) and worse on the hidden shift (0.041 vs 0.075). The planner only sees the target, so it cannot know which shift it is facing.

## Failure analysis

`results/fig_failure_process_shift.png` shows target, planned dose, developed pattern and error map for three layouts under the public shift. With the nominal plan, thin lines and small dots disappear entirely (IoU 0.00) because the drift moves them off the dose and the lower gain pushes the peak exposure under threshold. Closed loop recovers most of them. The weakest recovery is `rings 100`: it ends at 0.70 with the first agent version and 0.85 with the calibration tool, because the ring holes fill in from proximity-effect exposure, a genuine residual failure. On nominal conditions the weakest held-out layout is also `rings 100` (0.86).

![failure](results/fig_failure_process_shift.png)

## Digital twin (virtual only, no hardware commands)

`digital_twin.py` follows the repository's virtual-recipe v1 conventions (10 pA, 0.01 us tick, 0.1 us settling, 300 uC/cm2 reference threshold, beam blanked between points) and reproduces the repo's own recipe on RMSE, point count and write time. For 20 nominal layouts at 10 pA: planned vs delivered dose RMSE 0.015, about 1,080 points written, 158 below-minimum-dwell points dropped, estimated write time 313 us, and **IoU unchanged by execution (0.978 to 0.978)**.

Beam current is a real trade-off. `instrument_aware.py` plans the dose *through* the dwell quantisation (straight-through estimator):

| Beam current | Dose step per tick | Write time | IoU, naive rounding | IoU, instrument-aware |
|---|---|---|---|---|
| 1 pA | 0.013 | 2168 us | 0.978 | 0.978 |
| 10 pA | 0.133 | 313 us | 0.978 | 0.979 |
| 50 pA | 0.667 | 135 us | 0.972 | 0.978 |
| 100 pA | 1.333 | 109 us | 0.963 | 0.973 |

Exported example: `results/virtual_recipe_bowtie205_50pA.json` and `.csv`; figure `results/fig_digital_twin.png`.

## Closed-loop agent (extension)

`agent_loop.py` gives an LLM four tools: measure the current exposure (virtually expose, develop, return IoU, missed and unintended pixels, estimated shift, area ratio), update the twin's belief about the process (drift, gain, core width), re-plan through the updated twin, and finish. The true process is hidden; the agent only sees measurements. It logs its reasoning and a figure per exposure. `--offline` runs the rule-based stand-in with the same tools.

To run it with Claude on Windows, follow [`RUN_CLAUDE_AGENT_WINDOWS.md`](RUN_CLAUDE_AGENT_WINDOWS.md). The Claude code path was tested against the real `anthropic` SDK with a mocked HTTP layer (`tests/test_agent_mock.py`); it has since been run live with Claude (results above). The scripts read the key from `anthropic_key.txt` next to them (git-ignored), falling back to `ANTHROPIC_API_KEY`; the key is never printed or logged. `run_agent_all.cmd` and `run_agent_hidden.cmd` reproduce the Claude runs on Windows.

### v2 additions

`calib.py` fits drift, gain and core width by exhaustive grid search to every developed pattern measured so far (empty exposures included), with a tiny prior toward nominal. `agent_loop_v2.py` exposes it as the `calibrate_twin` tool and replaces the refinement with an annealed-sharpness version (`refine_sharp`); `agent_eval_v2.py` runs batches (`--process`, `--layouts`, `--run`, `--offline`); `run_agent_v2.cmd` reproduces every v2 row in order. Without any LLM, calibration plus replanning (`--offline`) scores 0.95 to 0.99 on the public, hidden, fresh A, fresh B and fresh C processes, so most of the gain comes from the calibration tool and the optimiser, and Claude's job is to follow the workflow (measure, calibrate, replan, finish). I did not run the offline policy on shift D.

## Reproduce

```
pip install -r requirements.txt
python run_all.py                # shipped weights, about 2 minutes on 2 CPU cores
python run_all.py --train        # also retrain both models (about 30-40 minutes; same seeds, but I have not checked that retraining gives bit-identical weights)
python run_all.py --agents       # also re-run the rule-based closed-loop batches
```

Environment: Python 3.13, PyTorch 2.15 (CPU), numpy, scipy, matplotlib; 2 CPU cores, no GPU. Seeds: training seed 2026 (robust model seed 7). Splits: training layouts seeds 1000-1999, validation 2000-2039, public held-out 100-103, public bowties 200-207, fresh layouts 300-303, fresh bowties 300-307. Timing protocol: wall-clock dose prediction including refinement, batch size 1, with forward scoring outside the timer. `python tests/test_twin_torch.py` checks the PyTorch twin against the numpy one. A clean copy of this repo reproduced all 440 per-layout IoU values exactly.

## Data use and disclosure

- No training data comes from outside the procedural generator. Test seeds and the bowtie family were never used for training.
- The loss weights, sigmoid sharpness, learning rates and architecture were fixed before the final runs and not tuned on test splits. I did look at the public test-split scores once, with a 100-step smoke checkpoint, before launching the full training; no design choice changed because of it. Checkpoints were selected on validation seeds only.
- The process-randomised model's training range (drift x in 0..5, y in -3..2, gain 0.8-1.1, core 1.0-1.5 nm) includes the public shift condition. The hidden shift (drift (-1,2), gain 0.82, core 1.45) lies partly outside it. This model is reported as a negative result.
- The "nothing developed" recovery rule in the agent was added after the loop stalled on five public-shift layouts. The public and hidden closed-loop numbers are therefore not clean held-out estimates. The **fresh shift A/B numbers are**: layouts and processes were fixed before they were run.
- v2 (calibration tool) was built and debugged on shift C and layouts 400-403, after I had seen v1 results on public, hidden and fresh A/B. Only shift D (layouts 500-503) is a clean held-out number; A, B, public and hidden are not clean for v2. The calibration step uses the full developed pattern, which is more information than the summary numbers v1 saw.
- The v1 Claude numbers are one run per layout; shift D has three v2 runs. Run-to-run variation is real: `dots 101` on the public shift ended at 0.71 when run alone and 0.83 in the batch. For some layouts the last exposure is worse than the best one (Last vs Best above), because the agent changes its belief on the final exposure.
- The closed loop uses measurements from the process under test (up to 6 exposures). It is the feedback extension, not the standard open-loop protocol.
- The learned and TA doses are higher than the official baseline (mean dose 0.5-0.65 vs 0.33). The task only caps dose at 4.0, but this is a real cost.
- 12 held-out layouts is a small sample; see the bootstrap intervals in `results/RESULTS.md`.

## Files

`twin_torch.py` differentiable twin and loss; `train.py` U-Net training; `evaluate.py`, `evaluate_fresh.py` official-protocol scoring; `digital_twin.py`, `instrument_aware.py`, `run_digital_twin.py` execution and instrument study; `agent_loop.py`, `agent_eval.py` closed-loop agent (v1); `calib.py`, `agent_loop_v2.py`, `agent_eval_v2.py`, `run_agent_v2.*` v2 with calibration; `run_agent_all.*`, `run_agent_hidden.*` Windows launchers for the Claude runs; `make_submission_zip.py` builds the clean code ZIP (no key, no virtual environments); `make_*figure*.py`, `summarize_results.py` figures and tables; `weights/` trained models; `results/` CSVs, figures, recipes, agent transcripts, training logs; `tests/`.
