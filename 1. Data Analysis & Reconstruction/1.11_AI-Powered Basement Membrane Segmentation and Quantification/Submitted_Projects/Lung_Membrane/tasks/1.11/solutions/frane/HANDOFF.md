# UPDATE 2026-12-16: what is running now
`bm111-main` is done and scored (via `bm111-fixed`; ensemble 0.6782). The current run is **`frane1004/bm111-final`**. From `bio-seg/`: `sh bm111/kaggle/check.sh bm111-final`.
When COMPLETE: the score of `k_effb4_cl` goes to `swarm/results.jsonl`; `out_bm111-final/final/final_measurements.json` holds thickness and gaps per image and `sbf_external_test`. Look at `final/overlay/*.jpg` before reporting. Do not restart it without asking Frane. The text below describes the older run.

# Handoff: task 1.11, Kaggle run (written 2026-12-15, for Grok or any other agent)

Frane's laptop is off. The Kaggle run does not need it. Work on branch `frane`.

## What is running
Private kernel `frane1004/bm111-main` (2x T4), started about 18:00 CET on 15 Dec. It trains five models, 8 folds each:
`k_dino_s_self`, `k_unet34_self`, `k_dino_b_self`, `k_unet34_long_cl` (clDice loss), `k_effb4`.
Names with `_self` also write `<name>_teacher` = the same model before self-training.
To beat: laptop U-Net `unet34_s0`, mean Dice **0.6354**, clDice 0.789 (`out/unet34_s0.json`).

## One-time setup (a person does the login)
Needs `uv`. The kernel is private, so this machine needs Frane's own Kaggle login. Frane runs this and signs in in the browser:

    uvx --python 3.12 --with six kaggle auth login

Never put a Kaggle token in this repo, a note or a chat.

## Check status (safe to repeat, every 10 minutes is plenty)

    git fetch && git switch frane && git pull
    cd bio-seg
    sh bm111/kaggle/check.sh

`RUNNING` / `QUEUED`: nothing to do. `COMPLETE`: the script downloads the results and prints one score line per model.
`ERROR`: the logs of finished models are still downloaded. Read `bm111/kaggle/out_bm111-main/*.log` and report. Do not restart the run without asking Frane (30 GPU hours per week).
Live output: `uvx --python 3.12 --with six kaggle kernels logs frane1004/bm111-main`

## When it is COMPLETE
1. Set up once, to score the combined model (about 280 MB of images, no login):

       uv venv --python 3.12 .venv
       uv pip install --python .venv/bin/python numpy scipy scikit-image opencv-python-headless h5py tifffile imagecodecs
       TEM_ONLY=1 .venv/bin/python bm111/download.py && mkdir -p bm111/cache && .venv/bin/python bm111/prep.py
       .venv/bin/python bm111/ensemble.py

2. Append one line per model to `swarm/results.jsonl` (copy the format of the `"agent": "F1"` lines, set `"machine": "kaggle-t4"`), losses too.
3. Add a short summary to `swarm/NOTES.md`, then from the repo root: `sh swarm/push.sh "F1 1.11: Kaggle results"`.

## Rules
- Do not change `common.py` (folds and scorer), the masks, or the ensemble member list after seeing scores.
- Compare `_self` with its `_teacher` to say whether self-training helped. With 9 images, differences of about 0.02 are probably noise.
- The laptop U-Net's probabilities are not in git (37 MB), so an ensemble made elsewhere has five members, not six. Say so when reporting.

## Still open after that
Thickness and gaps on the best model's masks (`morph.py`, `measure_gt.py` shows how), the 7 SBF-SEM slices, and asking Sara Timm whether the extra segments in images 38, 39 and 46 are real membrane.
