# Task 1.25 · WSe₂ defects from sparse scans

**Direct did not improve primary F1.** With 25% of sites observed, direct scored 0.870966 versus 0.871918 for mask-aware reconstruction. The paired difference was −0.000953, with a 95% frame bootstrap interval of [−0.004001, +0.001945]. Direct made 114 fewer false alarms and missed 103 more defects. It took 16.50 ms versus 15.79 ms at the median. No evidence of a primary speed advantage or formal equivalence.

This follow-up used a previously exposed panel. The earlier test scores were known before direct training. One seed trained each network. Acquisition and specimen IDs were unavailable, so frame independence is unverified. These are local results. No official evaluation.

## Results

Pooled precision is the share of predictions matched. Recall is the share of labels found. F1 is their harmonic mean. Localization is mean distance among matches. Time is median and 90th percentile for one 1024 × 1024 scan on a shared RTX A6000.

| Sites | Method | Precision | Recall | F1 | Error px | ms p50 / p90 |
|---|---|---:|---:|---:|---:|---:|
| 25% | direct | 0.8896 | 0.8531 | 0.870966 | 0.514 | 16.50 / 18.65 |
| 25% | aware | 0.8794 | 0.8646 | 0.871918 | 0.488 | 15.79 / 17.83 |
| 25% | recon | 0.8598 | 0.8308 | 0.845050 | 0.497 | 15.82 / 17.78 |
| 25% | classical | 0.4796 | 0.4822 | 0.480886 | 0.834 | 6.76 / 8.41 |
| 10% | direct | 0.6483 | 0.5622 | 0.602202 | 0.600 | 15.75 / 18.68 |
| 10% | aware | 0.6284 | 0.5712 | 0.598452 | 0.574 | 15.96 / 19.21 |
| 10% | recon | 0.5593 | 0.4613 | 0.505632 | 0.599 | 15.73 / 18.22 |
| 10% | classical | 0.1742 | 0.2818 | 0.215308 | 0.999 | 5.73 / 8.45 |
| 50% | direct | 0.9524 | 0.9754 | 0.963772 | 0.477 | 15.60 / 18.51 |
| 50% | aware | 0.9541 | 0.9761 | 0.964960 | 0.452 | 15.72 / 18.45 |
| 50% | recon | 0.9481 | 0.9711 | 0.959491 | 0.465 | 15.82 / 18.44 |
| 50% | classical | 0.7440 | 0.7163 | 0.729918 | 0.783 | 6.75 / 7.99 |

| Sites | Direct minus aware F1 | 95% paired interval | Frames won |
|---|---:|---:|---:|
| 25% | −0.000953 | [−0.004001, +0.001945] | 8/20 |
| 10% | +0.003750 | [+0.000022, +0.007614] | 12/20 |
| 50% | −0.001188 | [−0.002450, +0.000121] | 6/20 |

Direct narrowly led at 10%, a secondary endpoint with a lower bound very close to zero. There was no correction for multiple comparisons. Every row pools 20 frames × 3 masks and 9,000 label opportunities. Each bootstrap draw resamples 20 whole frames with replacement, keeping seeds paired across methods. Timings start with prepared sparse host values and a binary mask. Five warmup calls precede 60 measured calls per row with rotating order and explicit CUDA synchronization. See `protocol.md` for inclusions and exclusions.

## What changed

- **direct** uses standardized measurements, zero at missing sites, plus the observation mask. No intensity estimate or reconstruction loss. The decoder upsamples feature maps. The heatmap predicts centers.
- **aware** uses the same standardization and mask, with Gaussian interpolation at missing sites. This was the strongest previous method at every rate.
- **recon** uses that interpolated intensity with a constant fraction channel.
- **classical** applies fixed lattice contrast to that interpolated intensity.

Direct reused the aware architecture, initialization, crop and mask stream, optimizer, loss, batch size and 4,500 updates. Validation alone selected step 4,500 by 25% F1 (0.864532) and locked thresholds at 10%, 25% and 50% before scoring. The training range was 1–63, validation 69–82, evaluation 88–107. Guard frames were unused. All 107 image and 107 label hashes passed, with no duplicate file digests within each type. Hidden NaNs left all 180 direct GPU peak arrays unchanged. All 540 previous peak arrays reproduced exactly. The matcher uses an inclusive 4 px radius and verifies peak spacing above 8 px. Independent one-to-one assignment reproduced all 720 cases. Hillclimb independently reproduced primary F1 by maximum cardinality matching. Its zero spread on three baseline replays measures scoring repeatability only.

## Failures at 25%

Direct missed 1,322 labels and generated 953 false alarms. Aware alone found 195 labels and direct alone found 92. When at most three sites in a 5 × 5 neighborhood were measured, direct recall fell to 0.700 across 916 targets, versus 0.715 for aware and 0.743 for recon. These strata are descriptive.

- Lowest direct F1, frame 107 seed 2, 0.8078. Direct produced 28 false alarms and 21 misses. A peak near (857.5, 774.5) fell outside the 4 px radius around (861.5, 766.5).
- Largest direct deficit, frame 91 seed 2, 0.8824 versus 0.9073. Direct missed (294.5, 516.5) despite eight sampled sites in the local 5 × 5 window.

## Run locally

Open [comparison.ipynb](comparison.ipynb) to inspect the data, recompute the pooled scores and intervals from [frame counts](frames.csv), and examine failure cases. Only the live inference example needs weights. The original bundle is stored on the mini under `~/Documents/mic3-20261216-233848/125-direct/wse125-direct.zip`. Its SHA-256 is `27dc9714df9dedec8f3b8bf40b2bc3a811bd2c247d2cf075d0abbe12ceea9f40`. It includes the three trained checkpoints and the original executed notebook. Extract it into a fresh directory for inference or training.

Use a Python 3.13 environment with Jupyter. From its folder run `python3 -m pip install -r requirements.txt` and open `comparison.ipynb` in that environment. Alternatively execute it with the following command.

```sh
python3 -c "import nbformat, nbclient; nbclient.NotebookClient(nbformat.read('comparison.ipynb', as_version=4), timeout=180).execute()"
```

With checkpoints present, the notebook runs all four frozen models on a synthetic canvas by default, recomputes F1 and intervals from frame counts, and displays actual failure coordinates on generated observation masks. Set the environment variable `WSE_DATA` to a data directory containing `image/91.png` before starting the kernel for the real example. No scans or annotation files are included. The reference GPU run used PyTorch 2.12.1. CPU behavior may vary near thresholds or tied peaks.

```python
from infer import Detector
detector = Detector("direct", device="cpu")
peaks = detector(canvas, mask, 25)
```

Use a 1024 × 1024 grayscale NumPy canvas and boolean mask with exactly round(1024² × rate / 100) observed sites. Hidden values may be NaN. Output rows are x, y, raw score, with pixel centers starting at (0.5, 0.5). The other method names are aware, recon and classical. For CUDA, call `model.device_setup()` once and pass the returned device.

## Reproduce the panel

Use a fresh extracted copy for each run. Scripts write results beside the code. Point `WSE_DATA` to original image and bbox folders under one parent. Check the supplied manifests from the data root before running. For locked inference skip the training and validation commands. To train the direct arm from scratch on CUDA, include both commands. Use the same hardware and software for the closest match.

```sh
python3 check.py
python3 train.py 4500
python3 evaluate.py validate
python3 evaluate.py test
python3 replay.py "$WSE_DATA"
```

The frozen notebook uses saved aggregate evidence. Full reruns create new predictions and per-case errors. Keep the original bundle separate. The bundled frame counts, validation rows, summary, paired differences and selected failure examples are compact. The local run directory retains raw outputs, all failures, job records and Hillclimb evidence.
