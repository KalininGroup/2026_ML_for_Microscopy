# Training the full model (all four specimens)

One SAM ViT-B (Meta's original weights, 96M parameters) is fine-tuned to label every pixel with one of 18 classes.
Everything needed is in this branch, except the recordings, which are on the team's Google Drive (ask Varrun).

**On ISAAC (Slurm):** see [isaac/README.md](isaac/README.md).

**Tested so far:** on an Apple M5 only. The code picks an NVIDIA GPU by itself, but that has never been run. Please do the
short test in step 3 first.

## 1. Install

```bash
git clone https://github.com/brendanelestrange/microscopy-hackathon && cd microscopy-hackathon   # or: git pull
git checkout segment/sam-finetune
conda env create -f segmentation/environment.yml
conda activate microsam
export PYTHONPATH=src
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # must say True
```

`False` usually means conda chose the CPU build of PyTorch, for example because the install ran on a login node without a
GPU. Reinstall on the GPU machine, or set `CONDA_OVERRIDE_CUDA=12.6` (your CUDA version) in front of `conda env create`.

The first run downloads Meta's SAM weights (375 MB). If the GPU machine has no internet, run step 3 once where there is, or
copy the file; `MICROSAM_CACHEDIR` sets the folder.

## 2. Add the recordings

Unzip `sam-training-recordings.zip` in the repo root. It creates `runs/sam/train/<specimen>/<seed>/` with the images and a
`shots.jsonl` (microscope settings of each). Check: `ls runs/sam/train/*/*/shots.jsonl | wc -l` must print 24.

Masks are not read from files: they are drawn from `segmentation/geometry/*.json` while training, so they are exact for any
crop, rotation or tilt. To look at them: `python scripts/make_masks.py segmentation/geometry/asic-1.json runs/sam/train`.

## 3. Short test (a few minutes)

```bash
python -m microscopy.segment.train --name test --steps 50 --val-frames 12 --workers 8
```

It should print a line every 10 steps with loss, s/step and GPU memory, then one line of scores. Scores near 0 are normal
here.

## 4. Full training

```bash
nohup python scripts/train_supervised.py --name full --minutes 480 --val-every 250 --val-frames 96 --workers 8 > full.out 2>&1 &
```

| Option | Meaning |
|---|---|
| `--name` | Must come first (the watcher looks for it). Output goes to `runs/sam/models/<name>/` |
| `--minutes`, `--steps` | Stops at whichever comes first. Time counts across restarts |
| `--batch` | Default 1 (4.9 GB). 2 needs 8.3 GB. Larger is untested |
| `--workers` | Processes that make frames; each frame costs about 0.3-0.5 s of one CPU core, so a fast GPU waits for them. Raise it to the number of cores until s/step stops falling |
| `--lr` | Default 1e-5, the micro_sam paper's value. New output layers use 10x |
| `--specimen photonic` | Train only some specimens |
| `--freeze-encoder` | Train only the small decoder parts: lighter, not tried for quality |

- The supervisor restarts training from the last checkpoint after a crash or 20 minutes of silence. Checkpoints are saved at
  every validation.
- If the job itself is stopped (time limit), run the same command again: it continues. Raise `--minutes` to train longer.
- `scripts/watch_training.sh full` ends with a message when the run finishes or needs help.

**How long?** The soimems trial took 8 hours and 5,892 steps for one specimen. The full model has four, so each specimen gets
a quarter of the steps: expect to need at least about 24,000 steps at batch 1 for the same amount of practice. This is an
estimate, not a measured need. Stop when `val_mean_iou` no longer rises.

## 5. Watch and debug

| File in `runs/sam/models/<name>/` | What it shows |
|---|---|
| `train.out` | Everything printed, including errors |
| `log.jsonl` | Loss every 10 steps; scores per class, specimen and difficulty at each validation |
| `val.png` | Validation frames: left correct, right the model |
| `best.pt`, `last.pt`, `previous.pt` | Best scores so far; the last two checkpoints, for continuing |
| `supervisor.log`, `NEEDS_HELP`, `DONE` | Restarts; three failures in a row; finished |

| Problem | Try |
|---|---|
| Out of GPU memory | `--batch 1`, then `--freeze-encoder` |
| GPU mostly idle, high s/step | More `--workers` |
| `holds a run with other classes` | Choose a new `--name` |
| `no recordings in ...` | Step 2: the zip was unpacked in the wrong place |
| A class stays at 0 | Normal early on. Look at `val.png`. `null` means it was not in any validation frame: raise `--val-frames` |
| Loss is not finite | The frame is skipped; 20 in a row cause a restart from the last checkpoint |

To look at the frames the model is trained on (writes a `check.png` sheet):
`python -m microscopy.segment.crops segmentation/geometry/photonic-1.json runs/sam/train runs/sam/crops --n 30`

Tests: `PYTHONPATH=src uv run pytest`

## 6. Test the model

```bash
python -m microscopy.segment.evaluate runs/sam/models/full/best.pt --seeds 7
python scripts/test_real_views.py runs/sam/models/full/best.pt segmentation/geometry/soimems-6.json runs/sam/tilt/soimems/6
```

The first scores every specimen on a device that training never saw, and writes `test_7.json` and one `test_7_<specimen>.png`
each (worst frames first). The second uses sandbox images tilted as in the challenges (soimems only, `sam-tilt-test.zip`).
To compare: the soimems trial scored 0.812 on seed 7 (body 0.98, anchor 0.95, fingers 0.65 and 0.67).

To use it: `predict(model, image, "photonic")`, see [README.md](README.md). Always name the specimen: the model then only
chooses between that specimen's classes.

## Rules

- **Seeds:** 1-4 train, 6 validation, 7 final test. Do not choose settings by the seed 7 score. Seeds divisible by 5 are the
  team's holdout; the code refuses them.
- Training and testing need no API key and never contact the microscope. Never start a scored challenge for this.

## Classes

| Specimen | Number: class |
|---|---|
| all | 0 background |
| soimems | 1 moving_finger, 2 fixed_finger, 3 anchor, 4 moving_body |
| asic | 5 m1_band, 6 m2_band, 7 m3_band, 8 m4_band, 9 bond_pad, 10 open_window |
| photonic | 11 cladding_window, 12 nitride, 13 grating, 14 heater, 15 spiral |
| metalens | 16 lens, 17 test_lattice |

Bands, grating, spiral, lens and lattice are whole areas: single tracks, teeth, turns and pillars are too fine for SAM's
output, which is a quarter of the image resolution.

## Known weak spots

- Moving and fixed fingers get mixed up, mostly in noisy frames or when little of the body or anchor is in view.
- The spiral is buried: it is labelled only in images taken at 10 kV or more. Below that it is background.
- Photonic: the second heater and the ring window are not labelled and are in no training view, so the model may call them
  anything. The same goes for the neighbours of the asic bond pad.
- Bond pad, grating and spiral are in about 1 in 8 to 1 in 4 of their specimen's frames, the other classes in more.
- Tilted training frames are squashed flat pictures: they contain no visible side walls.
