# michack3-sem-afas

An entry for challenge 3.25, **Fast and Robust Autofocus-Autostigmation Adjustment on SEM**, of
the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)
(15-17 December 2026). The challenge runs on
[SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym), an offline simulator made of real
focus-stigmation image volumes (dataset DOI `10.5281/zenodo.25042491`).

## The problem

Bring a scanning electron microscope to best focus and zero astigmatism in as few steps as
possible, on specimens and magnifications the controller has not seen. The simulator replays
real micrographs: 40 volumes over focus and two stigmators, 10 specimens, 25,346 images.

## Result

Exact success (stopping on the expert's optimum), mean over the kit's 5 folds, every start
position, scored with the kit's own `evaluate_controller` on the micrographs:

| | 50 images | 25 images | 10 images | 5 images |
|---|---|---|---|---|
| Best kit baseline per budget | 0.788 | 0.155 | not run | not run |
| This entry, sharpness only | 0.898 | 0.858 | 0.545 | 0.070 |
| **This entry, sharpness and blur direction** | **0.902** | **0.878** | **0.743** | **0.345** |
| This entry, one acquisition date held out (7 dates, sharpness tables) | 0.835 | 0.826 | 0.572 | 0.239 |

![Exact success against the step budget](docs/figures/success_by_budget.png)

- **Method:** a search that has learned the shape of the sharpness peak from the training
  volumes. Every setting near the start is a hypothesis for the optimum; each image updates
  the probability of all of them; the next image is taken at the most probable optimum. No
  neural network and no GPU (`src/semafas/peak.py`).
- **Negative result, kept:** an image-set regressor trained from scratch reached 7 to 13 %
  (`src/semafas/model.py`, `train.py`, `controller.py`).
- **Limits:** almost all failures come from 6 of the 40 volumes; one run per fold.

Report (2 pages): [report.pdf](report.pdf), also as [report.docx](report.docx). The commands
behind every row of the table are under "Reproducing the table" below.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"      # Python 3.12
.venv/bin/pytest                                               # smoke tests, no data

# with the kit and its data set (see docs/DATA.md); needs opencv-python for the image path
(cd external/SEM-FASTGym && python scripts/build_feature_tables.py --workers 32 \
                         && python scripts/build_oob_tables.py --margin 3 --workers 32)
python scripts/build_tensor_tables.py --workers 16
python scripts/peak_search_select.py --split kit --fold 0 --direction --out outputs/peak_select_dir_kit0.json
python scripts/evaluate_peak_controller.py --select outputs/peak_select_dir_kit0.json --budget 25
```

## Reproducing the table

All runs are on CPU, from the repo root, after the three table-building commands above. The
method has no random seed.

```bash
# Row 1, kit baselines (from external/SEM-FASTGym; kit commit 95d5048)
python scripts/run_benchmark.py

# Row 2, sharpness only: for each kit fold f = 0..4
python scripts/peak_search_select.py --split kit --fold f --out outputs/peak_select_kit<f>.json

# Row 3, sharpness and blur direction: for each kit fold f = 0..4
python scripts/peak_search_select.py --split kit --fold f --direction --out outputs/peak_select_dir_kit<f>.json

# Row 4, one acquisition date held out: for each date f = 0..6
python scripts/peak_search_select.py --split session --fold f --direction --out outputs/peak_select_dir_session<f>.json

# Rows 2 and 3 on the micrographs, with the kit's evaluate_controller: for each budget b in 50 25 10 5
python scripts/evaluate_peak_controller.py --select outputs/peak_select_kit<f>.json --budget <b>
python scripts/evaluate_peak_controller.py --select outputs/peak_select_dir_kit<f>.json --budget <b>
```

`peak_search_select.py` chooses the settings per fold and budget on 8 training volumes held back
from the profiles, then scores the test volumes once on the precomputed sharpness tables. The
40 kit-fold values of rows 2 and 3 agree with the kit's evaluator on the micrographs to within
0.0006. Row 4 is computed on the sharpness tables only. The kit's benchmark script stopped
before its imitation and reinforcement-learning stage, so row 1 covers the ten baselines it ran.

## Layout

```
src/semafas/       peak.py (the search), offline.py (evaluation on sharpness tables),
                   peak_controller.py (the controller on images), volumes.py (splits);
                   model.py, train.py, controller.py (the set regressor, negative result)
scripts/           the runs behind the table, and the figure
tests/             smoke tests on synthetic volumes
config/            run parameters
docs/              DATA (data set, upstream commit, setup), figures
report.pdf, .docx  the 2-page report
```

## License

My code: [MIT](LICENSE). SEM-FASTGym is not included here: code MIT, dataset CC BY 4.0,
© Kevin Zhang et al.

**AI assistance:** I used Claude Code (Anthropic) to assist with code development and data analysis. I directed the work and reviewed the resulting code, analyses and conclusions. I take responsibility for the final submission.
