# AtomFab hackathon

Train an autonomous agent to build a silicon structure of your own design in graphene. Aim for reliable, accurate fabrication while minimizing beam exposure, unnecessary actions and structural damage. Choose your target, reward function and learning algorithm.

Use [starter.ipynb](starter.ipynb) for the entire challenge. **Run All Cells** trains the agents on a small target, compares them on the same trials, displays an interactive replay and creates your submission archive.

**Train your agent in the supplied hybrid JAX MD environment.** The starter uses `FabricationEnv(..., backend="hybrid")` for training and the same backend for all policies, baselines and submission replays. If you replace the learner, call `reset` and `step` on the environment passed to `train_agent`.

## Installation

Use a fresh Python 3.11 environment. Run these commands in a terminal.

```sh
git clone https://github.com/glorenz1/atomfab-gym.git
cd atomfab-gym
python -m pip install -e ".[notebook,physics]"
python -m jupyter lab hackathon/starter.ipynb
```

If you already have the repository, run the last two commands from its root. A CPU is sufficient. JAX compiles kernels on the first reset and exchange. Allow a few minutes for training, evaluation and replay.

## What the agent simulates

The challenge samples an intended exchange, unintended exchange, miss or damage from the [synthetic probabilities](../docs/scientific-backends.md#versioned-benchmark-layouts). For a proposed swap, the simulator swaps the coordinates, zeros velocities and runs four 0.25 fs JAX MD steps with Tersoff forces. It checks the resulting site assignments and bond topology before accepting the move. Misses and synthetic damage skip this step. The optional electron-impact experiment in section 10 models momentum transfer separately.

You can use `obs["positions"]` in Å, `obs["velocities"]` in Å/fs and `obs["forces"]` in eV/Å in your policy or reward. Each row is a persistent atom ID. For example, `obs["forces"][obs["atom_at_site"][site]]` gives the force on the occupant of a lattice site. The starter Q learner uses site occupancy. Its training log counts swaps that pass the MD checks.

## Getting started

Run the defaults once, then change one of the three **EDIT** cells. Use **Run Selected Cell and All Below** from your change. Expand folded code with the ellipsis if you want to inspect it.

1. **Target, section 3.** Choose a preset or draw your own. Use at least 3 cells along x and 2 along y for the Tersoff cutoff. Hover for site IDs. **Generate start** fixes a training layout and **Clear start** restores randomized starts. Set your budgets, click **Validate**, then run from the cell *below* the editor. Rerunning the editor resets your drawing. To work entirely in code, set `USE_DESIGNER = False`.
2. **Reward, section 5.** Change the weights or replace `shaped`. Compare it with the sparse completion reward using the same training and evaluation seeds.
3. **Agent, section 6.** Change `train_agent` or `policy`. The starter learns the silicon atom, neighboring carbon and exposure together. The `exposure` comparison learns only the dose and uses greedy positioning.

Section 2 controls training steps, trial count and seeds. Expand its folded cell for Q-learning parameters, `TRAIN_SEEDS`, the graph planner and `EVAL_MANUAL`. Manual evaluation requires a fixed initial layout. Evaluation otherwise samples starts independently of your training layout.

In sections 7–8, inspect a failure and compare the same episode under a different controller. Download **fabrication.zip** in section 9 before closing the kernel. Static previews may omit widgets and downloads.

## Example run

The default bent trimer on a 3 × 2 sheet uses 1,536 interactions per fit, training seed 17 and evaluation seed 845319. The 16 paired trials included 10 distinct starts. In trial 2, the shaped Q learner completed two exchanges. Each passed a 1 fs JAX MD check.

```text
Occupied sites    [1, 3, 11]  →  [1, 3, 12]  →  [2, 3, 12]
Exposure used          0               2              3
                     Start          Exchange        Target
```

| Controller | Exact builds | Mean accuracy | Trials with damage | Mean exposure | Mean actions |
|---|---:|---:|---:|---:|---:|
| Shaped Q learner | 9/16 | 75.0% | 4/16 | 8.69 | 6.44 |
| Sparse Q learner | 4/16 | 56.3% | 6/16 | 11.75 | 9.88 |
| Learned exposure | 12/16 | 89.6% | 4/16 | 5.94 | 2.06 |
| Random | 1/16 | 35.4% | 10/16 | 17.81 | 9.44 |
| Greedy | 14/16 | 93.8% | 2/16 | 5.75 | 5.75 |
| Dose-aware | 12/16 | 89.6% | 4/16 | 5.88 | 2.88 |

Greedy completed the most builds in this small sample. The shaped learner finished more often and had fewer damaged trials than the sparse learner. These figures describe one hybrid task and seed pair. Compare policies on the same backend, target, difficulty, rates and budgets.

## Expected submission

Submit your **fabrication.zip** and a short explanation of your target, starting difficulty, reward, policy and findings. Include the number of training steps, seeds, evaluation episodes and distinct starts. Report completion, accuracy, damage, exposure and action counts alongside the baselines. Explain a failure or limitation. Use fresh evaluation scenarios after tuning.

The archive contains your structure, training configuration, evaluation plan and results, reward and policy source, checkpoints and offline replay. If you replace the starter learner, include the dependencies and loading code for your model. Verify your own submission by extracting the archive, opening `report.html` and running `python fabrication_policy.py` in the extracted folder with the same environment. This checks that the reloaded policies reproduce the recorded trajectories.

## Optional extensions

Install any additional dependencies in the same environment from the repository root, then restart the kernel.

```sh
python -m pip install -e ".[notebook,physics,ppo]"  # Masked PPO
python -m pip install tblite==0.8.0               # GFN1-xTB reference only
```

Expand section 10 and enable `RUN_IMPACT` for the isolated-silicon investigations. Add `RUN_SWEEPS` for parameter scans or `RUN_REFERENCE` for prescribed impulses and zero-impulse controls. These investigations are optional. Synthetic exposure has no physical time conversion, and graph reachability alone cannot establish experimental stability. See [simulation models and limitations](../docs/scientific-backends.md).
