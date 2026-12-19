# Check before you stop: training-free verified stopping for SEM autofocus & autostigmation

**Microscopy Hackathon 3 - Challenge 3.25** · Team: **Babita** and **Shubham Garg** (University of Tennessee, Knoxville and University of Miami)

Built on [SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym) by Kevin Zhang et al. (MIT License). Dataset: [DOI 10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491).


![Line search stops one step off; the verified stop checks the neighbours and lands on the optimum (real SEM-FASTGym micrographs)](results/figures/episode_vol_02.gif)

## What we added
| File | What it does |
|---|---|
| `baselines/verified.py` | Verified stop, adaptive verified stop and budget-aware stop, with strict step accounting |
| `baselines/methods.py` (end of file) | Registers our variants, ablations and plug-in versions of other baselines |
| `scripts/run_verified.sh`, `scripts/summarize_verified.py` | One-command experiments and result tables |
| `scripts/make_session_folds.py`, `configs/folds_session.json` | Leave-one-session-out split matching the preprint |
| `scripts/stats_verified.py`, `results/stats_summary.md` | Bootstrap 95% CIs and paired Wilcoxon tests |
| `scripts/animate_episode.py`, `scripts/make_figures.py`, `results/figures/` | Episode animation and figures |
| `results/` | All per-fold results (selected settings and success curves) |

## Idea
Controllers usually end *next to* the expert optimum, or run out of steps, rather than getting lost. We add two training-free rules to a classical line search:
1. **Verified stop** - before stopping, image the 6 neighbouring settings; stop only if the current one is the sharpest (mid-frequency Fourier energy); otherwise move and check again.
2. **Budget-aware stop** - if the step budget is about to run out, stop at the sharpest setting already imaged (strict mode charges one step to go back).

No network is trained. Base-search hyperparameters are tuned on training volumes only, using the repository's own benchmark harness and step accounting.

## Results (exact-optimum success)
| Split | Method | 50 steps | 25 steps |
|---|---|---|---|
| 5-fold CV (40 held-out volumes) | Quadratic line search | 0.787 | 0.128 |
| | RL agent (Zhang et al., in prep.) | 0.805 | 0.661 |
| | **Line search + verified stop (strict)** | **0.869** | 0.657 |
| Leave-one-session-out (7 sessions) | RL agent (Zhang et al., in prep.) | 0.730 | 0.594 |
| | **Line search + verified stop (strict)** | **0.864** | **0.626** |


### Plug-in result: the same stop rule on MAPFoSt
| Split | Method | 50 steps | 25 steps | Mean steps (cap 50 / 25) |
|---|---|---|---|---|
| 5-fold | MAPFoSt (paper 0.074) | 0.069 | 0.069 | ~8 |
| 5-fold | RL agent (Zhang et al., in prep.) | 0.805 | 0.661 | 22.6 |
| 5-fold | **MAPFoSt + verified stop (strict)** | **0.829** | **0.720** | 24.7 / 20.9 |
| Session | RL agent (Zhang et al., in prep.) | 0.730 | 0.594 | - |
| Session | **MAPFoSt + verified stop (strict)** | **0.769** | **0.625** | 25.3 / 20.9 |

The unchanged stop rule turns MAPFoSt (fast but rarely exact) into a coarse-to-fine controller that beats the RL agent at both budgets with a similar number of steps. MAPFoSt's calibration is fitted on training volumes, so it degrades more on unseen sessions than line search + verified stop.
Run: `python -m pip install "mapfost>=4.3" requests scikit-image && python -m baselines.mapfost_tables && python scripts/run_baselines.py --methods mapfost mapfost_verified_strict`


### Plug-in test across all six methods (5-fold CV)
| Base method | 50 steps: before -> after | 25 steps: before -> after |
|---|---|---|
| Quadratic line search | 0.787 -> **0.869** | 0.128 -> **0.657** |
| MAPFoSt | 0.069 -> **0.829** | 0.069 -> **0.720** |
| Random sampling | 0.087 -> **0.771** | 0.018 -> **0.306** |
| Greedy hill climbing | 0.709 -> **0.761** | 0.096 -> **0.210** |
| Coordinate sweep | 0.374 -> **0.730** | 0.144 -> **0.283** |
| Nelder-Mead | 0.372 -> **0.546** | 0.083 -> **0.313** |

The unchanged stop rule improves every method at both budgets (12 of 12). Even random sampling rises from 0.087 to 0.771: the stopping decision, not the search, is the bottleneck. Baseline numbers match the preprint to within 0.005.


### Extension: adaptive verified stop (focus neighbours first, early stop with a margin selected on training volumes)
| Method (5-fold, strict) | 50 steps | Mean steps | 25 steps | Mean steps |
|---|---|---|---|---|
| RL agent (Zhang et al., in prep.) | 0.805 | 22.6 | 0.661 | - |
| MAPFoSt + verified stop | 0.829 | 24.7 | 0.720 | 20.9 |
| **MAPFoSt + adaptive verified stop** | 0.797 | **21.8** | **0.748** | **18.7** |

At 25 steps this is our best controller: higher success than the RL agent with about 4 fewer images. No gain on line search, so reported for MAPFoSt only.


![Success vs step budget](results/figures/fig1_success_vs_budget.png)
![Leave-one-session-out](results/figures/fig2_session_split.png)

Our baseline runs reproduce the published line search (0.787 vs 0.788) and hill climbing (0.709 vs 0.708) numbers. RL numbers are cited from Zhang et al., in preparation, with permission. Raw per-fold results are in `results/`; confidence intervals and paired tests in `results/stats_summary.md`. Tuning on the training volumes picked the same setting in all 12 folds, so the method does not depend on which volumes it is tuned on.

## Reproduce
```bash
pip install -e . scikit-learn pytest
python scripts/download_dataset.py
bash scripts/run_verified.sh                       # 5-fold CV, caps 50 and 25
python scripts/make_session_folds.py sessions.csv
mkdir -p outputs/baselines_session && for d in tables tables_open frames_open; do ln -sfn ../baselines/$d outputs/baselines_session/$d; done
BENCH=v1_session bash scripts/run_verified.sh      # leave-one-session-out
```
New code: `baselines/verified.py`, additions at the end of `baselines/methods.py`, `scripts/run_verified.sh`, `scripts/summarize_verified.py`, `scripts/make_session_folds.py`.

---

# Original SEM-FASTGym README

# SEM-FASTGym

[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25042491.svg)](https://doi.org/10.5281/zenodo.25042491)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Dataset License: CC BY 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**SEM-FASTGym** (**F**ocus and **AST**igmation **Gym**) is a dataset and offline Gymnasium RL environment for scanning electron microscope (SEM) focus and stigmation correction. This repository also includes our RL agent and benchmark scripts to reproduce the paper *"SEM-FASTGym: Dataset and Reinforcement Learning Agent for Focus and Astigmatism Correction on Scanning Electron Microscope"*.

Dataset: [SEM-FASTGym V1.0 on Zenodo (`10.5281/zenodo.25042491`)](https://doi.org/10.5281/zenodo.25042491).

## Installation

Python 3.11+ is required (RL training runs on CPU; GPU is only helpful for the optional DeepFocus CNN baseline).

```bash
git clone https://github.com/zzy-kevin/SEM-FASTGym.git
cd SEM-FASTGym

# Option A: pip editable install
pip install -e ".[dev]"

# Option B: conda environment
conda env create -f environment.yml
conda activate sem-fastgym
pip install -e . --no-deps
```

For inference-only deployment (no PyTorch, Gymnasium, or Stable-Baselines3 needed):

```bash
pip install numpy opencv-python onnxruntime
```

## Dataset Download

Download and extract the dataset into `data/sem_fastgym_v1/` (see the [Zenodo record](https://doi.org/10.5281/zenodo.25042491) for full dataset details):

```bash
python scripts/download_dataset.py

# Or from a manually downloaded archive
python scripts/download_dataset.py --local-zip /path/to/SEM-FASTGym_v1.0.zip
```

## Using SEM-FASTGym as a Digital Twin / RL Environment

Both `SEMSimulator` and `SEMFastGym` return raw `388 × 388` `uint8` micrographs by default.

`open_world_margin` (default `2`, backed by pre-fitted beam parameters for all 40 V1.0 volumes) is an option to synthetically expand each real focus-stigmation volume beyond its recorded boundary using a fitted Gaussian MTF beam model, terminating episodes that step farther out as `left_area` (set `open_world_margin=None` for closed-world clamping). Note that this can artificially inflate the performance of some learned models if they learn to detect that the outer boundary micrographs are synthetically generated.

### Offline Digital Twin (Any Algorithm: Classical, BO, CNN, VLM, etc.)

```python
from sem_fastgym import SEMSimulator

sim = SEMSimulator("data/sem_fastgym_v1", volume_id="vol_01", max_steps=50)
img = sim.reset()                         # (388, 388) uint8 start micrograph; rel_pos == (0, 0, 0)
img, done, info = sim.step(dz=+1)         # +1 focus step; rel_pos == (1, 0, 0)
img, done, info = sim.step(dx=-1)         # -1 stigmator X step; rel_pos == (1, -1, 0)
img, done, info = sim.step(dy=+1)         # +1 stigmator Y step; rel_pos == (1, -1, 1)
img, done, info = sim.move_to(0, -1, 1)   # jump to episode-relative lattice offset (rz, rx, ry)
result = sim.stop()                       # EpisodeResult(outcome='success'|'wrong_stop'|..., steps=...)
```

Example plugging in a CNN that takes a micrograph and predicts one of 7 actions (`0 = STOP`, or `±1` step along `Z`, `X`, or `Y`):

```python
import numpy as np
from sem_fastgym import SEMSimulator

# Suppose cnn(img) outputs 7 logits for [STOP, -Z, +Z, -X, +X, -Y, +Y]
MOVES = {1: (-1, 0, 0), 2: (1, 0, 0), 3: (0, -1, 0), 4: (0, 1, 0), 5: (0, 0, -1), 6: (0, 0, 1)}

sim = SEMSimulator("data/sem_fastgym_v1", volume_id="vol_01", max_steps=50)
img = sim.reset()
done = False
while not done:
    logits = cnn(img)                                  # shape (7,)
    probs = np.exp(logits - np.max(logits))
    probs /= probs.sum()
    action = int(np.argmax(probs))                     # or sample from probs
    if action == 0:
        result = sim.stop()
        break
    img, done, info = sim.step(*MOVES[action])
else:
    result = sim.result
print(result.outcome, result.steps, result.final_distance)
```

### Gymnasium Environment (Train Any RL Model)

```python
import gymnasium as gym
import sem_fastgym  # registers "SEM-FASTGym-v1"

# Default: (388, 388, 1) uint8 image Box (SB3 CnnPolicy ready), discrete13 actions, open_world_margin=2
env = gym.make("SEM-FASTGym-v1", dataset_root="data/sem_fastgym_v1")

# Or pass custom feature/reward hooks or continuous delta_box actions (for SAC/TD3)
env = sem_fastgym.SEMFastGym(
    "data/sem_fastgym_v1",
    obs_fn=my_feature_extractor,   # optional: replace raw images with your own features
    action_mode="delta_box",       # optional: continuous [-1, 1]^4 -> (dz, dx, dy, stop)
)
```

### Benchmark Your Own Controller

```python
from sem_fastgym import evaluate_controller

def my_controller(sim):
    # Use sim.image, sim.step(dz, dx, dy), sim.move_to(rz, rx, ry), or sim.acquire(rz, rx, ry)
    sim.stop()

summary = evaluate_controller(my_controller, "data/sem_fastgym_v1", fold=0, max_steps=50)
print(summary["exact_success"], summary["mean_steps"], summary["failure_distance"])
```

## Pretrained ONNX Policy

The pretrained ONNX policy in [`pretrained/plain47_64_64_32/`](pretrained/plain47_64_64_32/) was trained on the SEM-FASTGym V1.0 dataset collected on a Hitachi SU7000 SEM. Verify inference offline with:

```bash
python scripts/afas_rl_v2.py --self-check
```

To connect a microscope controller or simulator, implement the `SEMInterface` protocol (`get_focus`, `set_focus_safe`, `get_stigmation`, `set_stigmation`, `get_mag`) and supply an image capture callback `grab_image_fn(roi_coords) -> np.ndarray`:

```python
import sys
sys.path.insert(0, "/path/to/SEM-FASTGym/scripts")
from afas_rl_v2 import CONFIG, run_rl_pipeline

CONFIG["Z_STEP_DAC"] = 40.0
CONFIG["STIG_STEP_DAC"] = 60.0

stats = {}
final_z, final_sx, final_sy = run_rl_pipeline(
    sem=my_sem_adapter,
    grab_image_fn=my_grab_image,
    roi_coords=None,
    stats=stats,
)
print(stats)
```

## Reproducing the Paper

### 1. Featurization & Precomputation

```bash
python scripts/build_feature_tables.py --workers 8
python scripts/build_oob_tables.py --margin 3 --workers 8
python scripts/precompute_interpolation_tables.py
```

### 2. 5-Fold CV (RL Agent)

```bash
python scripts/run_cv5.py --seeds 0 1 2 --workers 5
```

### 3. Deployment ONNX Export (All 40 Volumes)

```bash
python scripts/train_deploy_model.py
```

### 4. Baselines

```bash
python scripts/run_benchmark.py --workers 8
# CPU-only (skip DeepFocus CNN)
python scripts/run_benchmark.py --workers 8 --skip-deepfocus
# Standalone cap-25 RL re-evaluation
python -m baselines.rl_reeval --budget 25 --workers 5
```

## Repository Layout

```text
SEM-FASTGym/
├── sem_fastgym/   # SEMSimulator digital twin, SEMFastGym Gym env, benchmark helper, paper PPO agent
├── baselines/     # Paper baselines and open-world evaluation harness
├── configs/       # 5-fold split (folds_cv5.json) and training configs
├── pretrained/    # Pretrained all-40 ONNX policy bundle (plain47_64_64_32)
├── scripts/       # Dataset downloader, precomputation, CV, benchmark, and afas_rl_v2.py
└── tests/         # Unit and dataset integrity tests
```

## License

- **Code:** [MIT License](LICENSE).
- **Dataset:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (DOI [`10.5281/zenodo.25042491`](https://doi.org/10.5281/zenodo.25042491)).

## Citation

```bibtex
@misc{zhang2026semfastgym,
  author       = {Zhang, Kevin and Ma, Magnus and Menezes, Luke and Liu, Yutong and Zhu, Yin and Stanko, Masha and Wang, Zhi Yi and Yu, Dian and Howe, Jane and Hattrick-Simpers, Jason},
  title        = {{SEM-FASTGym}: Dataset and Reinforcement Learning Agent for Focus and Astigmatism Correction on Scanning Electron Microscope},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25042491},
  url          = {https://doi.org/10.5281/zenodo.25042491}
}
```
