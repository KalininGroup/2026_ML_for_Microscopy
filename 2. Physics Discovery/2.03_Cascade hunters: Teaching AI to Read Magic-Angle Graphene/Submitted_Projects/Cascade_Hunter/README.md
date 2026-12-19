# Cascade Hunters: Teaching AI to Read Magic-Angle Graphene

A challenge of the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (15–17 December 2026).

> **This fork adds our solution, the Cascade Hunter** (`src/cascade_hunters/hunt/`): analysis by synthesis that
> inverts the public generator on the noise-free current channel, then turns the same engine to the real STM maps.
> Submission summary: [SUBMIT.md](SUBMIT.md). Method and all results: [SOLUTION.md](SOLUTION.md). How to rerun
> everything: [Reproduce our results](#reproduce-our-results-end-to-end) below. The starter kit after that section is
> unchanged.
>
> **Submission deliverables** (rebuilt by `python scripts/build_deliverables.py`):
> [two-page write-up](docs/Cascade_Hunter_Project_Write-Up.pdf) ·
> [presentation](docs/Cascade_Hunter_Project_Presentation.pdf) ([PPTX](docs/Cascade_Hunter_Project_Presentation.pptx)) ·
> [two-minute pitch script](docs/Cascade_Hunter_2min_Pitch.md) ·
> [pipeline figure](docs/cascade_hunter_pipeline.png) (editable: [Excalidraw](docs/cascade_hunter_pipeline.excalidraw), open it at excalidraw.com).
>
> ![Cascade Hunter pipeline](docs/cascade_hunter_pipeline.png)

## Reproduce our results end to end

### 1. Install

Python 3.10 or later. From the root of this repository:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows (Git Bash): source .venv/Scripts/activate
pip install -e ".[hunt]"
pytest -q                            # 29 unit tests
```

The dataset (~300 MB) downloads from Hugging Face on first use. To use a local copy instead:
`export CASCADE_HUNTERS_DATA=/path/to/cascade-hunters-data`.

For the IPT twin only (optional), check out the solver next to this repository:

```bash
git clone https://github.com/omniscale-ai/tbg-ipt ../tbg-ipt
```

### 2. Run everything (tasks 1, 2 and 3)

```bash
WORKERS=8 bash scripts/run_all.sh
```

`WORKERS` is the number of maps fitted in parallel. Each worker needs one core and about 0.5 GB of memory: on a
machine with little free memory, lower it (we ran with 2 to 14). The script runs, in order:

| Step | Command (inside `run_all.sh`) | Output | Time (8 workers) |
|---|---|---|---|
| Gates G0 (current is noise-free) and G1 (our operator equals the generator) | `hunt.checks g0`, `hunt.checks g1` | `results/g0_*.json`, `results/g1.json` | minutes |
| Task 2, dev: fit the 60 maps, calibrate τ, score | `hunt.predict --split dev`, `hunt.calibrate`, `cascade_hunters.score` | `submissions/hunter_dev.csv`, `models/calibration.json` | ~1.5 h |
| Task 2, test: fit the 240 maps (widening and rescue included) | `hunt.predict --split test` | `submissions/hunter_test.csv` | ~5 h |
| Tasks 1 and 3 | `scripts/run_task3.sh` (below) | `explore/` | several hours |
| Report | `hunt.report` | `results/REPORT.md`, `results/real_experiments.csv` | seconds |

Fits are cached per map in `.hunt_cache/<split>/`: an interrupted run resumes where it stopped, and the decision
can be recomputed from the cache without refitting
(`python -m cascade_hunters.hunt.predict --split test --require_cached --workers 1 --out submissions/hunter_test.csv`).

### 3. Tasks 1 and 3 only

```bash
WORKERS=4 bash scripts/run_task3.sh
python -m cascade_hunters.hunt.report --out results/REPORT.md
```

`run_task3.sh` runs:

1. the cascade features of the QMC reference (`task3 features`);
2. the download of Oh 2021 Device B from Zenodo (`scripts/fetch_oh_deviceB.py`, into `data_local/`);
3. the blind fits of the real maps, each with the dip-at-E_F test and the χ² attribution (`hunt.explore`):
   - Wong 2020 fig1c low res and high res;
   - Oh 2021 Device B fig1f, Device A fig1c and fig1d;
   - the hole side and the electron side of Wong low res, fitted separately;
4. the robust signatures, in theory space and in data space (`task3 signatures`);
5. the chemical potential of Zhang 2026 (`task3 mu`);
6. the blind test on maps made from the QMC reference (`task3 blind`).

When `../tbg-ipt/runs/qmc_twin` exists, the IPT twin is added as an extra candidate to every fit. To compute it
first (~20 min on 12 threads):

```bash
TBG_IPT=../tbg-ipt bash scripts/run_twin.sh
```

### 4. On GitHub Actions

`.github/workflows/pipeline.yml` (Actions tab, "pipeline", "Run workflow") runs the same steps on hosted runners:
the 300 task-2 maps in 15 parallel shards, then task 3 and the report. Inputs:

- `task3_only`: skip the task-2 fits and run only task 3 and the report;
- `task3_names`: run only the listed task-3 entries, for example `oh2021_fig1d qmc_blind`;
- `commit_results`: commit the submission, calibration and report back to the branch.

The results are attached to the run as artifacts.

### 5. What you should get

| Output | Expected result |
|---|---|
| `python -m cascade_hunters.score submissions/hunter_dev.csv` | near hits 1.00 / 1.00 / 0.95 (easy / medium / hard), overall **0.975** (baseline 0.833) |
| `submissions/hunter_test.csv` | 240 rows; 6 maps need the rescue (pe_1560, pe_2107, pe_3701, pe_6816, pe_7288, pe_8906) |
| `results/real_experiments.csv`, Wong 2020 low and high res | θ 1.08, ε 4, w0/w1 0.7 (measured twist 1.06°) |
| same, Wong hole side / electron side | 1.08 / 4 / 0.7 with no dip; 1.00 / 4 / 0.8 with a dip of depth 0.95 |
| same, Oh 2021 Device B (same device, 0.2 K) | 1.00 / 4 / 0.7, dip depth 0.79 at E_F |
| same, Oh 2021 Device A fig1c / fig1d (0.4 % strain) | 1.10 / 5 / 0.8 and 1.04 / 10 / 0.9 (θ not identified) |
| `explore/qmc_blind.json` | decision 1.02 / 9 / 0.8 on all 8 maps, against the assumed QMC point 1.05 / 6 / 0.8 |
| `explore/qmc_twin_compare.json` | pinned-window width 1.55 (IPT twin) against 2.60 (QMC) |

Small differences in the last digit of a χ² are expected across machines; the nodes and the decisions are not
expected to change. Every number is discussed in [SUBMIT.md](SUBMIT.md) and [SOLUTION.md](SOLUTION.md).

### Where things are

| Path | Content |
|---|---|
| `src/cascade_hunters/hunt/` | the engine: `render.py` (operator), `objective.py`, `gatemap.py`, `fit.py`, `pipeline.py`, `decide.py`, `predict.py` (task 2); `explore.py`, `signatures.py`, `task3.py`, `report.py` (tasks 1 and 3) |
| `scripts/` | `run_all.sh`, `run_task3.sh`, `run_twin.sh`, `fetch_oh_deviceB.py` |
| `docs/` | submission deliverables: write-up, presentation, pitch script, pipeline figure (`python scripts/build_deliverables.py` rebuilds them) |
| `submissions/` | `hunter_test.csv` (submitted), `hunter_dev.csv` |
| `explore/` | per real map: `summary.json`, `analysis.json`, `cascades.csv`, `best_fit.png`, `models.npz`; `signatures.json`, `qmc_blind.json`, `qmc_twin_compare.json`, `zhang_mu.json` |
| `results/` | `REPORT.md`, `real_experiments.csv`, gate results |
| `tests/` | unit tests |

---

Twist two graphene sheets by ~1.1° and the electrons start to behave collectively. In tunnelling spectra this shows up as a *cascade*:
as you add electrons, the energy levels jump step by step. Physicists can simulate cascades, but nobody knows which simulation
matches which real sample. **Teach a machine to tell.**

| | |
|---|---|
| Story and task details | https://omniscale-ai.github.io/cascade-hunters (the `docs/` folder) |
| Data (~300 MB) | https://huggingface.co/datasets/omniscale-ai/cascade-hunters |
| Solver for new theory points | https://github.com/omniscale-ai/tbg-ipt |
| Submit | https://forms.gle/fUJh65WQHAHHuTGy5 |
| Prize fund | **1,500 USD** |

## Start in one minute
```bash
pip install "cascade-hunters @ git+https://github.com/omniscale-ai/cascade-hunters"
```
```python
import cascade_hunters as ch
e  = ch.load_experiment("wong2020", "fig1c_low_res")   # real STM map: bias (mV) x gate (V)
th = ch.load_theory("th1.06_xi10_eps6")                 # theory cascade A(w, nu), theta = 1.06 deg, eps = 6
pe = ch.load_pseudo(ch.pseudo_ids("dev")[0], "dev")     # pseudo-experiment with a known answer
```
The dataset downloads on first use. To use a local copy, set `CASCADE_HUNTERS_DATA=/path`. Or open the notebooks:

| Notebook | What |
|---|---|
| [00_quickstart](notebooks/00_quickstart.ipynb) | a real cascade next to a theoretical one |
| [01_pseudo_experiments](notebooks/01_pseudo_experiments.ipynb) | what a microscope does to a spectrum; 4 distortion profiles × 3 levels |
| [02_baseline](notebooks/02_baseline.ipynb) | the baseline matcher, its score, and how to write a submission |
| [03_run_the_solver](notebooks/03_run_the_solver.ipynb) | compute new theory points with tbg-ipt |

## The tasks
1. **Compare.** Extract the cascade features (pinned windows, resets, branch energies) from experiment and theory, and set them side by side. Where does theory work, and where does it fail?
2. **Identify (scored).** For each of the 240 test pseudo-experiments, predict the generating model point (twist angle θ, dielectric constant ε, tunnelling ratio w0/w1), with uncertainties if you can.
3. **Explore.** Find where the real samples sit in parameter space. Fit θ, ε and w0/w1 blind, from the spectra alone; only then compare with the twist angle the authors measured (`twist_angle_deg` in each `meta.json`). That comparison tests your fit; it is not an input to it. Use the solver to go between grid points, and decide whether the best fit is where theory expects it or points to missing physics.

   Task 3 is judged on the argument, not on the numbers:
   - which cascade features drive the fit: widths of the pinned windows, reset positions, branch energies;
   - consistency: two measurements of the same device (Wong 2020 and Oh 2021) should land at the same point;
   - the solver bias: IPT makes the pinned windows narrower and the resets earlier, so check against the QMC reference before you read ε off a fit;
   - your code reproduces the fit from the spectra (the submission needs a link to a public repository).

**Stretch goal: go beyond the grid.** Compute new cascades with the solver at points we did not sample: finer steps in θ, ε and w0/w1 (`cascade_hunters.params.write_params`), or another temperature (`--T`). Show whether they bring theory closer to a real sample. Check the solver against the QMC reference first: IPT makes the pinned windows narrower and the resets earlier. Cost: about 20 minutes per cascade on 12 cores; one filling point fits on Colab ([03_run_the_solver](notebooks/03_run_the_solver.ipynb)). Not scored; we review it with task 3.

## Data
| Folder | What |
|---|---|
| `theory/ipt` | 86 cascades from fast approximate theory (THF model + DMFT/IPT): θ 1.00–1.10°, ε 4–10, w0/w1 0.7–0.9 |
| `theory/qmc` | accurate reference spectra (DMFT with CT-QMC) by L. Crippa |
| `pseudo/dev` | 60 pseudo-experiments with answers |
| `pseudo/test` | 240 pseudo-experiments without answers |
| `experiment` | real data: Wong 2020, Oh 2021, Choi 2021, Hu 2025, Zhang 2026 (CC BY 4.0); Xiao 2026 (quantum twisting microscope) and Yu 2022 (local compressibility), shared by their authors for this hackathon |

## Scoring
Submit through the form **https://forms.gle/fUJh65WQHAHHuTGy5**: a CSV with one row per test pseudo-experiment (`id, theta, eps, w0w1` and optionally `theta_sigma, eps_sigma, w0w1_sigma`) and a link to a public repository with code that reproduces it (required). See [submissions/](submissions/README.md).

Per difficulty level we measure:
- **exact hits:** all three parameters right;
- **near hits:** |Δθ| ≤ 0.02°, |Δε| ≤ 1 and the same w0/w1;
- **mean errors** in θ and ε;
- **coverage:** how often the truth lies within 2σ.

The overall score is the near-hit rate weighted easy 1 : medium 2 : hard 3. Check yourself on dev with `python -m cascade_hunters.score my_dev.csv`.

**Baseline on test** (exact / near): easy 89 / 99 %, medium 80 / 96 %, hard 57 / 71 %; overall 0.842. Beat it. On the 60 dev items, which notebook 02 scores, the same baseline gets 0.833: with 20 items per level the dev score is noisy, so do not tune to it.

**Test set replaced on 15 December 2026.** The first version could be reproduced from the public generator and its seed; the new one comes from a secret seed and has new ids. If you downloaded `pseudo/` before, download it again (delete your local Hugging Face cache of the dataset first).

## Citation and licences
- Code: MIT (this repository and tbg-ipt). The data keep the licences of their sources; see each folder's README in the dataset.
- Solver and theory grid: tbg-ipt, https://github.com/omniscale-ai/tbg-ipt.
- THF model and DMFT: G. Rai, L. Crippa et al., *Phys. Rev. X* **14**, 031045 (2024).
- THF parameters: D. Călugăru et al., arXiv:2303.03429 (Low Temp. Phys. 49, 640 (2023)).
- Experiments: the paper of each dataset, as given in its README.

Organisers: Andrey Ustyuzhanin (Constructor), with Tim Wehling, Alexander Lichtenstein and Lorenzo Crippa (University of Hamburg).
