# Fill the Gaps: probabilistic inpainting and next-frame scan prediction

Microscopy Hackathon 3, challenge 1.2. Scanning microscopes are slow. We measure only some of the lines, reconstruct the rest, say how confident we are in each pixel, and use that confidence to choose which lines to measure in the next frame.

**Start here:** [video, 2 min 51 s](https://github.com/jasonmarolany971-afk/fill-the-gaps/releases/download/hackathon-submission/Fill_the_Gaps_video.mp4) (also in [`submission/`](submission/Fill_the_Gaps_video.mp4)), [two-page summary](submission/WRITEUP.md) ([PDF](https://github.com/jasonmarolany971-afk/fill-the-gaps/releases/download/hackathon-submission/Fill_the_Gaps_writeup.pdf)), [slides (PDF)](Fill_the_Gaps_slides.pdf).

Results, figures and limitations are in [REPORT.md](REPORT.md). The slide plan is in [SLIDES_OUTLINE.md](SLIDES_OUTLINE.md). [PROGRESS.md](PROGRESS.md) lists every decision and its reason.

## How this project was made
- **Jason Marolany** chose the challenge, gave the agent its brief and rules (official metrics only, no data leakage, report every failure), approved the follow-up experiments it proposed, and is responsible for the submission.
- **Claude Code** (Anthropic), an AI coding agent, wrote the code, ran the experiments on his Mac, and wrote the report, the slides and the video. Jason recorded the narration himself. Every commit is marked `Co-Authored-By: Claude`.
- [PROGRESS.md](PROGRESS.md) is the agent's own log of decisions.
- The submission form was filled in with Muse, another AI agent.

## Method in short
1. **Pre-fill** the holes with biharmonic inpainting, the best classical method on SICM.
2. **A U-Net** (2.4 M parameters) sees that fill, a line-interpolated fill and the mask. It predicts a correction and a log-variance for each pixel. Measured pixels are copied back exactly.
3. **Ensemble and calibration**: three networks for SICM, one for STEM, with one scale factor per modality fitted on validation scenes only.
4. **Next frame**: the last reconstruction is "virtually scanned" with a regular grid. Rows where the network expects large errors get more lines.
5. **Periodic constraint (STEM)**: in the holes, a quarter of the lattice part of the fill is added back, which restores part of the lattice amplitude the average loses. The amount was chosen on validation.
6. **Plausible samples (SICM, optional)**: a stochastic version of the network draws several fills with the real texture, instead of one smooth average (`src/train_es.py`).

## Install
Python 3.12 and [uv](https://docs.astral.sh/uv/) (or plain `venv` + `pip`). Tested on an Apple M4, 16 GB (MPS); CUDA and CPU are picked up automatically but were not tested.
```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -r starter_kit/requirements.txt -r starter_kit/requirements-ml.txt opencv-python-headless nbconvert nbformat
python starter_kit/check_setup.py
```

If the project folder is synced by iCloud (macOS), name the environment `.venv.nosync`. Otherwise macOS may move its files to the cloud, and imports then time out.

## Get the data
```bash
git clone --depth 1 https://github.com/KalininGroup/2026_ML_for_Microscopy external/starter
mkdir -p data/download data/raw
curl -L -o data/download/Images.zip "https://zenodo.org/api/records/24306933/files/Images.zip/content"   # 44 MB, md5 cc497b621a5a376f8034efb9854403f6
unzip data/download/Images.zip -d data/raw
python src/inventory.py && python src/make_split.py      # -> data/split.csv, data/images.npz
```
`starter_kit/scar.py` and `starter_kit/evaluate.py` are the official scripts, copied without any change. All metrics come from `evaluate.compute_metrics` on masked pixels.

The Zenodo record only contains SICM images. STEM = the 50-frame graphene HAADF-STEM video shipped in the same GitHub repository (challenge 2.2).

## Reproduce each result
| Step | Command | Output |
|---|---|---|
| Leakage check between scenes | `python src/dups.py` | `logs/dups.log` |
| Classical baselines | `python src/tune_pocs.py; python src/bench.py` | `results/baselines.csv` |
| Training banks | `python src/make_bank.py stem 3000 11`<br>`python src/make_bank.py sicm 9000 12`<br>`python src/make_bank.py sicm 9000 34 sicmB` | `data/bank_*.npy` (about 7 GB) |
| Shared model (comparison) | `python src/train.py shared_v2 shared 32 1` | `models/shared_v2.pt` |
| Final SICM ensemble | `python src/train.py sicm_v2 sicm 40 2`<br>`python src/train.py sicm_v2b sicm 36 4 32 logmse sicmB`<br>`python src/train.py sicm_v2c sicm 36 5 32 logmse sicmB` | `models/sicm_v2*.pt` |
| STEM model, run 1 | `python src/train.py stem_v2 stem 20 3` | `models/stem_v2.pt` |
| Final STEM model (post-hoc) | `CONTAMINATE=1 python src/make_bank.py stem 5000 55 stemC`<br>`python src/train.py stem_v3 stem 28 7 32 logmse stemC` | `models/stem_v3.pt` |
| Periodic constraint for STEM by retraining (post-hoc, not kept) | `python src/lattice_check.py; python src/lattice_check2.py`<br>`src/stem_lattice_chain.sh`<br>`python src/choose_stem.py stem_val stem_v3,stem_v4a,stem_v4b stem_choice_val`<br>`python src/choose_stem.py stem_test stem_v3,stem_v4a,stem_v4b stem_choice_test` | `models/stem_v4*.pt`, `results/stem_choice_*.csv` |
| Calibration + final metrics | `python src/uncertainty.py` | `results/calibration.json`, `results/model_final.csv` |
| Recalibration from full scans (post-hoc) | `python src/recalibrate.py` | `results/recalibration.csv` |
| Budget and pattern study | `python src/budget.py` | `results/budget.csv` |
| Temporal model | `python src/make_bank_t.py 5000 21`<br>`python src/train_t.py temporal_v1 sicm_v2 25 6` | `models/temporal_v1.pt` |
| Next-frame lines | `TEMPORAL=temporal_v1 python src/next_frame.py test sicm_v2 S4_0616,S5_NNN 0.1,0.2,0.3 uniform,random,adaptive,oracle,uniform+prev,adaptive+prev 1,0,0.5` | `results/next_frame_test.csv` |
| Plausibility | `python src/plausibility.py; python src/stem_noise.py` | `results/plausibility.csv` |
| STEM periodic constraint without retraining (18 Dec, now the default) | `python src/stem_periodic.py stem_val 0,0.25,0.5,0.75,1,1.5 stem_periodic_val`<br>`python src/stem_periodic.py stem_test 0,0.25,0.5 stem_periodic_test` | `results/stem_periodic_*.csv` |
| Learned SICM sampler (18 Dec) | `python src/make_bank.py sicm 9000 12`<br>`python src/train_es.py sicm_es 25 3`<br>`python src/plausibility_es.py sicm_es` | `models/sicm_es.pt`, `results/plausibility_es*.csv`, `figures/10_sicm_samples.png` |
| Next-frame self-check (18 Dec, failed on validation, not adopted) | `TEMPORAL=temporal_v1 python src/next_frame.py val_checked sicm_v2 S2_0605 0.1,0.2,0.3 uniform,adaptive,checked,uniform+prev,adaptive+prev,checked+prev 1,0,0.5` | `results/next_frame_val_checked.csv` |
| Official command-line check | `python src/official_cli.py` | `results/official_cli/` |
| Report tables | `python src/tables.py; python src/mse_table.py; python src/next_frame_split.py` | `logs/tables.log`, `logs/mse_table.log`, `logs/next_frame_split.log` |
| Figures | `python src/fig_data.py; python src/figures.py; python src/fig_examples.py` | `figures/` |
| Demo | `python src/make_demo.py; jupyter nbconvert --to notebook --execute --inplace demo.ipynb` | `demo.ipynb` |

Training length is set in minutes, so another machine will run a different number of iterations and will not give bit-identical weights. The iteration counts are in `logs/train_*.log`. The trained weights are in `models/`, so every evaluation can be rerun without training.

## Use it on your own image
```python
import sys; sys.path.insert(0, "src")
from model import *
# image: 2D float array (any value in the holes), mask: True = missing
mean, std = reconstruct(image, mask, "SICM")          # or "STEM"
```
`std` is the raw network uncertainty by default. On the held-out dataset its 90 % intervals covered 90 % of the missing pixels, against 82 % with our calibration. Pass `calibrated=True` only for images from the same instrument and settings as ours.
