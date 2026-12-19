# Atomic structure from STEM images (hackathon challenge 2.8)
Demo video: https://youtu.be/-6agDM5vnuU
Project summary: [Challenge 2.8 project summary (1).pdf](https://github.com/mehedihassandipu/stem-challenge-2-8/blob/main/Challenge%202.8%20project%20summary%20(1).pdf)

Predicts the full 2D crystal structure (lattice, atom types, fractional coordinates) from a simulated 256x256 STEM image of a C2DB material.
Dataset: `knc6/microscopygpt-c2db-stem` (3,155 train / 352 test images). The method fits candidate structures to the image with a forward STEM simulation, so every answer is a structure that renders to the image it was given.

**Trained on the train split only.** The sample-id prefix (it encodes atom counts) is not used as an input. Test labels are used only for the final score.

## Results on the 352 test images
| Measure | Result | Target |
|---|---|---|
| Lattice a, mean absolute error | 0.082 A | under 0.3 A |
| Lattice b, c, gamma (mean absolute error) | 0.163 A, 0.314 A, 1.15 deg | none given |
| Structure RMSD, median over 327 matched structures | 0.086 A | under 0.1 A |
| Structure RMSD, mean over 327 matched structures | 0.227 A | under 0.1 A |
| Share of all 352 images under 0.1 A | 53% | n/a |
| Organizers' notebook metric (normalized, ignores element identity), mean over 332 matched | 0.0395 | n/a |

The median meets the structure target and the mean does not: a few structures are far off, mostly in atom height, which the image generator ignores. Five test images have no compatible template and get a placeholder structure; they count as failures.

## Method
1. **Lattice from the image.** Autocorrelation gives candidate lattice vectors; a gradient-boosted ranker picks the one for `a`.
2. **Forward simulation.** A numpy port of the AtomVision `STEMConv` model (Z^1.7 weighting, gaussian plus lorentzian profile, 0.05 A/px) renders any candidate structure.
3. **Template transfer.** Train structures with the same reduced formula are placed on the image lattice. For each one, element mappings are tried, the in-plane shift is fitted by cross-correlation, and the best fits are kept.
4. **Learned selector.** A gradient-boosted model trained on 665 held-out train images picks one fit, using fit quality plus electronegativity and size ordering of swapped elements. Cell height and z come from the chosen template.

What limits accuracy: atom height is not in the image, so 85% of held-out failures above 0.1 A are height errors (often a swap of core and outer element). A wider search, a selector trained on about 3,000 images, selector bagging, a chemistry prior on heights, and several cell-height models gave no real gain.

## Repository layout
- `code/` all pipeline scripts and `run_all.sh`; `HPC_NOTES.md` explains the optional wide-search scripts (`launch.py`, `runwide.py`, `sel_trainall.py`).
- `out/` the eight output files (see below).
- `contribution/` the folder in jarvis-leaderboard layout (`metadata.json`, csv.zip files, `run.sh`).
- `docs/` the demo video and its narration script.
- `requirements.txt`, `env.yml`, `run.sh`, `download_data.py`.

## Reproduce
Get the data: `python download_data.py` (needs `huggingface_hub`), or copy the train and test parquet files from the dataset page. Then pick one:
- pip: `python -m venv venv`, activate it, `pip install -r requirements.txt`, `export STEM_DATA=/path/to/data`, `bash run.sh` (Python 3.12 or newer; about 70 minutes on 2 CPU cores)
- conda: `conda env create -f env.yml`, then `bash code/run_all.sh`

Outputs land in `out/`: `stem_predictions.csv.zip`, the structure file `AI-AtomGen-stem_structure-c2db_stem-test-rmse.csv.zip`, and six per-parameter files `..._{a,b,c,alpha,beta,gamma}-c2db_stem-test-mae.csv.zip`.
The names `stem_structure` and `c2db_stem` are placeholders: the jarvis_leaderboard repo has no benchmark for this task yet.

## Verification
- The full pipeline was rerun from scratch in a fresh virtual environment (Python 3.13, the pinned requirements) and all eight output files matched the delivered ones exactly. The rerun was done in two segments; afterwards `run_all.sh` was changed to run the held-out-fit seeds in two independent parallel lanes.
- `env.yml` was checked by building the environment from it with micromamba (Python 3.12) and running the simulator inside it. The full pipeline was not rerun under conda.
