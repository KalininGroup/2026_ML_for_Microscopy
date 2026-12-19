# Results

One folder per split, because scores from different splits can't be compared. Each has the hub's layout (`MH3_RESULTS`): `logbook/<track>.jsonl`, `runs/<run_id>/` (config, scores, training log; weights and prediction images stay on the hub) and `<track>_summary.json`.

| Folder | Split | Status |
|---|---|---|
| [`split_v2/`](split_v2/) | `data/splits/split_v2.json`, overlapping fields kept in one split | **current: use these numbers** |
| [`split_v1/`](split_v1/) | `data/splits/split_v1.json`, 2 val fields overlapped with train (58↔146, 26↔147) | superseded, kept for the record |

## B0, 3 seeds on the V100 (8 min each, 20 val images)

| | split_v1 | **split_v2** |
|---|---|---|
| martensite IoU | 0.800 ± 0.003 | **0.803 ± 0.001** |
| ferrite IoU | 0.922 ± 0.001 | 0.916 ± 0.001 |
| mIoU | 0.861 ± 0.002 | 0.860 ± 0.001 |
| martensite fraction error, mean abs | 1.29 ± 0.10 pp | **1.41 ± 0.20 pp** |
| martensite fraction error, signed | +0.49 ± 0.19 pp | −0.05 ± 0.09 pp |
| ferrite precision / recall | – | 0.956 / 0.957 |
| error rate within 2 px of a phase boundary | – | 0.288 ± 0.002 |
| error rate everywhere else | – | 0.026 ± 0.000 |
| share of all errors in the boundary band | – | 0.644 ± 0.001 |
| small martensite regions (< 200 px) missed | – | 85.7 ± 0.6 of 213 |
| false martensite regions | – | 164.7 ± 6.4 |

Removing the train/val overlap changed little: 4 of the 20 val fields differ between the splits, and the differences are of the size that val composition alone explains. split_v2 was rescored with T2's `src/mh3/metrics.py` (`scripts/rescore_runs.py`): every score that existed before kept its value exactly, and the ferrite, boundary and region scores were added. split_v1 has only the original scores.

## Robustness of B0: what happens when the microscope changes

`scripts/robustness.py` changes each of the 20 validation images the way an SEM image changes between sessions, lets the released B0 model (`b0-split-v2-seed0`) predict it, and scores the prediction against the unchanged expert label with the official scorer. CPU only, 4.6 minutes. Numbers: `results/split_v2/robustness_b0.json`. Figures: `figures/robustness_b0.png` (curves) and `figures/robustness_examples_b0.png` (field 101).

| Change (physical cause) | Mild | Strong | Martensite IoU (unchanged: 0.803) | Fraction error, pp (unchanged: 1.18) |
|---|---|---|---|---|
| Shot noise (shorter dwell time, lower beam current) | 200 e⁻/px | 20 e⁻/px | 0.736 → **0.110** | 3.4 → **25.0** |
| Defocus (beam not focused) | σ = 2 px | σ = 4 px | 0.790 → 0.569 | 1.7 → 9.3 |
| Magnification (other pixel size) | × 0.75 / × 1.33 | × 0.5 / × 2 | 0.796 / 0.779 → 0.752 / 0.723 | 1.5 / 2.2 → 2.3 / 4.5 |
| Contrast (detector gain) | × 0.7 / × 1.4 | × 0.5 / × 2 | 0.794 / 0.806 → 0.778 / 0.789 | 1.4 / 1.2 → 1.9 / 1.6 |
| Brightness (detector offset) | ± 30 | ± 60 | 0.795 / 0.805 → 0.771 / 0.797 | 1.4 / 1.4 → 2.3 / 1.8 |

What it shows:
- **Contrast and brightness barely matter.** Detector settings within a normal range move IoU by less than 0.03 and the fraction by less than 1.1 pp.
- **Noise is the failure mode.** Already at 50 electrons per pixel IoU falls to 0.40, and the signed fraction error goes to −16 pp: the model stops finding martensite and calls almost everything ferrite. Martensite is recognised by its fine surface relief and texture, and shot noise destroys exactly that, while a human still sees the islands (field 101 in the example figure). B0 was trained with flips only, never with noise.
- **Defocus and magnification degrade gradually.** Blur up to 2 px and pixel-size changes of ±25 % cost about 0.01–0.02 IoU; beyond that, small islands and thin martensite bands are lost.
- **Consequence:** images must be recorded at a dose and pixel size close to the training data, or the model needs noise and scale augmentation. The agents' menu had brightness and scale augmentation but no noise augmentation.

The noise is added on top of the recorded image, which already carries some noise of its own, so "electrons per pixel" is a relative dose, not the microscope's absolute one. One model (seed 0), one noise seed.
