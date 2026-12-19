# Segmentation model (fine-tuned SAM)

Labels every pixel of a virtual-SEM image with the structure it belongs to, so the pipeline can find what to measure.
It is meant to find features; the measured number should still come from a sub-pixel edge fit.

**State (2026-12-17):** a SegFormer-B1 model (`--arch segformer`, 55 MB) covers all four specimens: seed-7 mean IOU soimems 0.865, asic 0.656, photonic 0.783, metalens 0.955 ([SAM_LOG](../docs/SAM_LOG.md) entry 24). The SAM trial below is **soimems only**. Recordings, masks and training code for
all four specimens are ready; the full model still has to be trained: see [TRAINING.md](TRAINING.md).

| Number in mask | Class | Score on unseen seed 7 (IOU, 1.0 = perfect) |
|---|---|---|
| 0 | background (also springs, leads, pads, etch holes) | 0.93 |
| 1 | moving finger (attached to the body) | 0.65 |
| 2 | fixed finger (attached to an anchor) | 0.67 |
| 3 | anchor | 0.95 |
| 4 | moving body | 0.98 |

**Known limits**

- Finger types get mixed up in noisy images, or when only a sliver of the body or anchor is in view.
- On 12 sandbox images tilted as in the challenges the fingers score 0.64-0.67, body and anchor 0.95-0.96. Those images
  were sharp; misaligned ones, as at a challenge start, are only covered by generated frames.
- Trained on 1024x768 frames that are 60-220 um wide. Expect worse results outside that range.

## Use the model

1. Get `sam-vitb-soimems-trial.pt` (359 MB, too big for git) from the team's Google Drive: ask Varrun.
2. Install the model software once, in its own environment:
   `conda env create -f segmentation/environment.yml`
3. From the repo root:

```bash
conda activate microsam
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1
python -m microscopy.segment.predict sam-vitb-soimems-trial.pt my_image.png --out runs/sam/predictions
```

This writes `my_image_overlay.png` (coloured, to look at) and `my_image_mask.png` (class numbers, to use in code; it
looks almost black). The first run also downloads the original SAM weights. No API key is needed.

```python
from microscopy.segment.predict import load, predict
model, classes = load("sam-vitb-soimems-trial.pt")
mask = predict(model, image, "soimems")    # image: 2-D uint16 or uint8 array; name the specimen
anchor = mask == classes["anchor"]
```

## What each file is for

| File | Used for |
|---|---|
| `segmentation/TRAINING.md` | Step-by-step: train, debug and test the full model |
| `segmentation/environment.yml` | The model software |
| `src/microscopy/segment/predict.py` | Run the model on images |
| `src/microscopy/segment/train.py` | Fine-tune SAM on one or more specimens |
| `src/microscopy/segment/evaluate.py` | Score a model on unseen seeds |
| `src/microscopy/segment/geometry.py` | Outlines in micrometres -> mask for any view |
| `src/microscopy/segment/crops.py` | Makes the training frames: crop, rotate, tilt, blur, noise |
| `src/microscopy/segment/fingers.py` | Experiment: corrects finger types by rule. Not used by `predict.py`: it hurt on noisy frames |
| `scripts/train_supervised.py` | Unattended training: restarts after a crash or freeze |
| `scripts/watch_training.sh` | Reports when an unattended run ends or needs help |
| `scripts/test_real_views.py` | Score a model on tilted soimems sandbox images |
| `scripts/scout.py`, `scripts/record_all.sh` | Record images in the sandbox from shot lists (needs an API key) |
| `scripts/fit_<specimen>.py` | Draft a geometry file by measuring edges; check the overlays by eye |
| `scripts/make_masks.py` | Turn a geometry file into masks and coloured overlays |
| `segmentation/geometry/<specimen>-<seed>.json` | Structure outlines for one seed, checked by eye |
| `segmentation/geometry/soimems-guess.json` | Rough starting positions for `fit_soimems.py` |
| `segmentation/shots/<specimen>-train.json` | Shot lists: the training recordings |
| `segmentation/shots/soimems-find.json`, `other-find.json` | Shot lists: wide views used to aim |
| `segmentation/shots/soimems-tilt-calibration.json`, `soimems-challenge-like.json` | Shot lists: tilt rule and tilt test |
| `segmentation/shots/other-charging-test.json`, `shots1-3.json` | Shot lists: charging test and first scouting |

How it was made, checks and full results: [docs/SAM_LOG.md](../docs/SAM_LOG.md).
