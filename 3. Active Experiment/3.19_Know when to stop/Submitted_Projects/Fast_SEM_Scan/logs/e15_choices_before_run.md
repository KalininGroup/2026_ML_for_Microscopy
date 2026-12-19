# E15 (post hoc): outer segmenters retrained with extra images from other microscopes; choices fixed before any E15 number

Written 2026-12-15 15:45 EST. No E15 model has been trained and no E15 number has been computed: `runs_e15/` and `results/e15_*` do not exist, and the E15 code is not written yet.

## Why, and what it is not

The challenge author wrote on Slack (15 Dec): extra images from the full dataset may be used, but every view of the held-out specimen must be kept out of training and tuning; keep the standard starter evaluation, list the extra images used, and include a result trained only on the starter's training subset for comparison. Neal approved E15 on 15 Dec.

All results so far are trained on the 48 starter images only. They stay the headline and the comparison the author asked for. E15 is a boxed add-on, post hoc: every earlier result had been seen, including all held-out errors (E1), the E12 τ sweep and every per-image error on the other microscopes (P2, E11, E12). Nothing earlier is changed or replaced.

## Extra training images

- Instruments: Helios G4 PFIB CXe and Zeiss Gemini. Detectors: BSE and SE (no InLens: the starter views are BSE and SE). 10 kV only. Both dwells (fast and slow).
- Fetched already (`results/other_sem/downloads.csv`, `data/other_sem/raw/`); nothing is downloaded. 94 images in all (PFIB 47, Zeiss 47; file 20, a PFIB SE fast image, and one Zeiss SE slow image are not in the archive), 64 / 62 / 62 per fold.
- Each fold uses only the images of its two training specimens. Never any view of the held-out specimen, from any microscope.
- **VEGA3 XMH is never trained on**, in any fold.
- Labels: each image's own mask file (carbide colour), which `results/other_sem/mask_check.md` found pixel-identical to the region's NanoLab mask; the code checks this again per image and uses the same label array (`data/processed_full`) the starter images of that region use. Frames are already registered to the NanoLab frame, so nothing is resized. Same ignore band (radius 2).

File IDs per fold (from `results/other_sem/manifest.csv`; fast = low dwell, slow = high dwell):

**outer_AsCast** (held out: AsCast; trains on Q980_0h_WC and Q980_9h_AC; 64 images)
- PFIB BSE slow: 51, 57, 87, 93, 485, 491, 521, 527
- PFIB BSE fast: 52, 58, 88, 94, 486, 492, 522, 528
- PFIB SE slow: 49, 55, 85, 91, 483, 489, 519, 525
- PFIB SE fast: 50, 56, 86, 92, 484, 490, 520, 526
- Zeiss BSE slow: 377, 383, 413, 419, 773, 779, 809, 815
- Zeiss BSE fast: 378, 384, 414, 420, 774, 780, 810, 816
- Zeiss SE slow: 375, 381, 411, 417, 771, 777, 807, 813
- Zeiss SE fast: 376, 382, 412, 418, 772, 778, 808, 814

**outer_Q980_0h_WC** (held out: Q980_0h_WC; trains on AsCast and Q980_9h_AC; 62 images)
- PFIB BSE slow: 15, 21, 87, 93, 449, 455, 521, 527
- PFIB BSE fast: 16, 22, 88, 94, 450, 456, 522, 528
- PFIB SE slow: 13, 19, 85, 91, 447, 453, 519, 525
- PFIB SE fast: 14, 86, 92, 448, 454, 520, 526
- Zeiss BSE slow: 341, 347, 413, 419, 737, 743, 809, 815
- Zeiss BSE fast: 342, 348, 414, 420, 738, 744, 810, 816
- Zeiss SE slow: 345, 411, 417, 735, 741, 807, 813
- Zeiss SE fast: 340, 346, 412, 418, 736, 742, 808, 814

**outer_Q980_9h_AC** (held out: Q980_9h_AC; trains on AsCast and Q980_0h_WC; 62 images)
- PFIB BSE slow: 15, 21, 51, 57, 449, 455, 485, 491
- PFIB BSE fast: 16, 22, 52, 58, 450, 456, 486, 492
- PFIB SE slow: 13, 19, 49, 55, 447, 453, 483, 489
- PFIB SE fast: 14, 50, 56, 448, 454, 484, 490
- Zeiss BSE slow: 341, 347, 377, 383, 737, 743, 773, 779
- Zeiss BSE fast: 342, 348, 378, 384, 738, 744, 774, 780
- Zeiss SE slow: 345, 375, 381, 735, 741, 771, 777
- Zeiss SE fast: 340, 346, 376, 382, 736, 742, 772, 778

Held-out views by specimen, never in that fold's list: AsCast 13-22, 340-348, 447-456, 735-744; Q980_0h_WC 49-58, 375-384, 483-492, 771-780; Q980_9h_AC 85-94, 411-420, 519-528, 807-816 (PFIB and Zeiss BSE/SE; plus every VEGA3 and InLens image and the starter's own views of that specimen).

## Guard

The training code builds each fold's list from the manifest and refuses (raises an error) if any image of the held-out specimen is in it, again when an image is loaded, and the final model file records the list, which the evaluation checks again before it predicts. A test shows a held-out file is refused.

## Training

- 9 outer models: 3 folds × seeds 0, 1, 2, into `runs_e15/outer_<S>/seed<k>/`. One at a time: seed 0 for the three folds, then seed 1, then seed 2. No inner models.
- Same hyperparameters as the existing outer models (`src/ours/common.py` SETTINGS, unchanged): 4000 steps, batch 8, patch 512, AdamW lr 3e-4, weight decay 1e-4, warm-up 400 steps then cosine to zero, gradient clip 12, float16 autocast, BCE + soft Dice, ignore band radius 2, scale 0.8-1.25, flips, 90-degree rotations, the same intensity jitter, z-score over a 1024 window of the same image. No validation set, no early stopping: the final-step weights are the model. Same training loop (`src/ours/train.py`, called, not copied; no file in `src/ours` is edited).
- Sampling, half starter and half extra: in each batch of 8, the 4 even-numbered samples are starter patches exactly as before (training region uniform, NanoLab view uniform), the 4 odd-numbered samples are extra patches (one of the fold's extra images, uniform), with the same crop, scale, flips, rotation, normalisation and intensity jitter. So the starter images get half as many patches as before (16,000 instead of 32,000).
- Each sample is a pure function of (seed, sample index), as before.
- Runtime, as in the runs that did not crash: threads loader with 6 workers, one training process at a time, checkpoint every 500 steps, resume from the last checkpoint after a crash. Before each run: free host RAM, commit headroom, GPU memory and disk are checked; if RAM or GPU is short, wait. Only `final.pt` is kept per run; `last.pt` is deleted when the run ends.
- Log: `logs/e15_training_log.csv`, the columns of `logs/training_log.csv` plus the number of extra images.

## Evaluation (no tuning; each table next to the starter-only numbers)

Inference exactly as before: 8 test-time transforms (4 rotations × flip), mean sigmoid map stored as float16 in memory, p > 0.5, z-score over the 1024 crop, the starter's central crop. No prediction cache is written; fractions go to CSV.

1. **E1 single-view table, 12 held-out fields**: each of the four views alone, seeds 0, 1, 2; MAE with the starter's weighting (fields within a specimen, then specimens), mean (min-max) over seeds, IoU, fields within 5 pp. Compared with `results/e1_seeds012` (starter-only fast BSE: 3.09 pp, 2.43-3.60).
2. **Other microscopes**: all 189 images, each by its own fold's E15 model, seeds 0-2, as `scripts/other_sem_eval.py` (same crop, no resizing). Tables by instrument, detector and dwell, next to `results/other_sem/roi_results.csv`.
3. **E12, the same rule and the same τ sweep** (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 pp; τ = 2.5 named): fast BSE, accept if the three seeds' range ≤ τ, else slow BSE fused per seed with `ours.fuse.fuse_views` (fast as reference), accept if the range ≤ τ, else abstain. The fused fractions come from float16 maps in memory, as E12 read them from the cache.
   - Main: the 12 held-out fields, starter weighting; an E15 equivalent of `results/e3/heldout.csv` is written under `results/e15_*` (the original is not touched).
   - Other microscopes: the 35 fast BSE images with their slow partner, plain image mean as in E12; per instrument; **VEGA3 (11 fast BSE images) reported separately as the only unseen instrument**; PFIB and Zeiss together as seen instruments on a new specimen. Also each image on its own, step 1 only (fast BSE 35, all BSE 71, all 189), as in E12.
   - Not rerun: E12's inner cross-fit rows (they need inner models, and E15 trains none).
   - Near misses (accepted, 3-5 pp) and the largest accepted error, as in E12.
4. A separate short pandas script recomputes the E12 headline (τ = 2.5 pp: wrong accepts, coverage, error, beam; other-microscope wrong accepts with VEGA3 separate) from the saved rows and checks it matches.

Everything is run once and reported whatever it shows.

## What the other-microscope test loses

PFIB and Zeiss are no longer new instruments for E15: the models have seen both (on the two training specimens). Their images are still a new specimen in every fold, because each image is predicted only by the fold that held its specimen out. Only VEGA3 stays an unseen instrument, and its test is 11 fast BSE images (23 BSE, 47 in all), all of which E12 had already scored. So the E15 other-microscope result for PFIB and Zeiss is not comparable to E11/E12 as an instrument test.

## Stop conditions

Stop and report if: training is not done by Wed 16 Dec 12:00 EST; free disk falls under 2 GB; or a run crashes a second time (one resume from its checkpoint is allowed per run). If a usage limit hits, write `logs/e15_resume_note.md` and continue after the reset.

## After the run (added 2026-12-15, after 18:00 EST)

- Code committed at 15:54:09 EST as `1097ce4`, while the first model trained; the two files that shape training (`scripts/e15_extra_images.py`, `scripts/e15_train_extra.py`) were not changed after the first run started (their SHA256 is in each run's `e15_extra.json`).
- Training: 9 runs, 15:47:52-17:45:38 EST, one at a time, 10.4-14.3 minutes each, one session each, no crash (`logs/e15_training_log.csv`, `logs/e15_queue_stdout.log`; no `e15_queue_errors.log` was written). Free disk stayed above 4.6 GB. Only `final.pt` is kept per run.
- Before any E15 model was evaluated, the evaluation code was run on the starter-only model outer_AsCast seed 0: 98 of 98 fractions equal the saved starter-only ones exactly, fusion modes identical (`results/e15_extra_images/starter_check.md`). The E12 driver, fed the starter-only inputs, reproduced all 350 saved starter-only sweep numbers.
- Evaluation at about 17:54 EST; tables written once. Afterwards only a wording fix ("1 slow scans") in `scripts/e15_summary.py`; the tables were rebuilt and no number changed. The pandas check (`results/e15_e12/check.md`) matches.
- Result in one line: fast BSE error 3.09 -> 2.13 pp; E12 at τ = 2.5 pp 0 wrong accepts, 11/12 accepted, 1.78 pp, 3.08 x beam; on the other microscopes 2 wrong accepts at every τ (one VEGA3, one Zeiss, both Q980_9h_AC_Overview_Vilella), where the starter-only models had none up to 3.0 pp. Details: `results/e15_extra_images/summary.md`.
