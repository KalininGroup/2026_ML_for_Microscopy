# Where our numbers come from

| Claim | Measured result | Script | Output |
|---|---|---|---|
| Lamella, picking the proofread mask among four | 25 of 37 images, or 68%. Counting each of the 15 milling series once gives 65%, with a 95% interval of 43% to 85%. Chance is 25%. | [lamella_37.py](lamella_37.py) | [lamella_37.json](lamella_37.json) |
| Lamella, auto-accepting without review and bad masks among them | Cautious accepts 19 of 37 with 0 bad. Balanced accepts 26 with 1 bad. Lenient accepts 28 with 2 bad. | [lamella_37.py](lamella_37.py) | [lamella_37.json](lamella_37.json) |
| Vesicles, rank correlation of 8 masks per volume | 0.98 mean across 5 volumes, ranging from 0.95 to 1.00. The best mask ranks first in 4 of 5 volumes. | [volumes.py](volumes.py) | [volumes.md](volumes.md) |
| Placenta, rank correlation of 10 masks per volume | 0.96 mean across 2 volumes, scoring 0.95 and 0.96. The best mask ranks first in both. | [volumes.py](volumes.py) | [volumes.md](volumes.md) |
| Retraining on 10 selected images versus 10 random images | Error drops from 5.5% to 3.1%, compared to 3.8% for random selection. The gain over random selection is 0.7 percentage points, with a 95% interval of 0.4 to 1.0. | [retrain.py](retrain.py), [retrain_parts.py](retrain_parts.py) | [retrain.md](retrain.md), [3 and 5 images](retrain_3_and_5.md) |
| Unseen models, bad masks among accepted three-mask cases | Lamella has 50% bad, ranging from 25% to 78%. Vesicles have 22% bad, ranging from 10% to 35%. | Requires masks from models we trained, not bundled here. Measured on the prior judge version, which uses the same thresholds. | [lamella](other_models_lamella.md), [vesicles](other_models_vesicles.md) |

For volume rankings, ranges show the minimum and maximum across volumes. All other intervals are 95% bootstrap intervals obtained by resampling milling series or images.

## Run it again

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone this repository, and download the three datasets into `data/`.

```sh
mkdir -p data/fibsem data/cryoet data/placenta
for f in data.zip data.csv key.csv; do curl -L -o data/fibsem/$f "https://zenodo.org/records/24786597/files/$f?download=1"; done
curl -L -o data/cryoet.zip "https://zenodo.org/records/24830753/files/CryoET_Synaptic_Vesicle.zip?download=1"
curl -L -o data/placenta.zip "https://zenodo.org/records/24831145/files/dataset.zip?download=1"
unzip -q data/fibsem/data.zip -d data/fibsem
unzip -q data/cryoet.zip -d data/cryoet
unzip -q data/placenta.zip -d data/placenta
```

| Command | Dataset size | Runtime |
|---|---|---|
| `uv run evidence/lamella_37.py` | Lamella, 1 GB | 30 seconds |
| `uv run evidence/volumes.py` | Vesicles and placenta, 13 GB | 10 seconds |
| `uv run evidence/retrain.py` | Lamella | Several hours on a large GPU |

`lamella_37.json` is the locked evaluation run from 17 December after the judge was finalised. `lamella_37.py` reruns the same check and verifies that every number matches.

## Caveats

### The 37 held-out lamella images

- **Three early summaries used all 169 images.** On day one, before we split out the 37 images, three initial exploratory checks ran on all 169 images. We did not tune any threshold or parameter on the 37 images.
- **This split confirms performance above chance, not improvement across versions.** Our first simple image-fit check scored 64.5% across all 169 images and 58.3% on the 132 development images, so it already picked about 32 of these 37 images correctly.
- **The sample is small and skewed.** The 37 images span 15 milling series, and 9 of them belong to a single 16-bit series.
- **The bad-mask cutoff is strict.** A mask counts as bad when more than 0.4% of its pixels are wrong. None of the accepted masks exceeded 1% pixel error.
- **Most rejections were false alarms on this split.** Of the 6 rejected images, only 1 had a bad top-ranked mask.

### The 3D volumes

- **Challenge candidate masks were degraded artificially.** Partly synthetic degradations produce independent errors across masks, so agreement correlates strongly with ground truth. Real model ensembles can share systematic errors.
- **We inspected the 7 labelled volumes during development.** We chose the placenta vote threshold while viewing one of those labelled volumes.
- **Metric choice affects placenta rankings.** Our order correlates with voxel Dice overlap. Under surface-distance metrics, it still aligns with vesicles but not with placenta.

### Retraining

- **This experiment sits outside the shipped tool.** Grounded does not train models. The experiment scored single-mask outputs using the judge's single-mask checks.
- **Diverse selection beat pure worst-first selection.** The `mc_diverse_1m` strategy in [retrain.md](retrain.md) picks bad masks from distinct scenes. `mc_worst_1m` ignores scene diversity, `random` samples uniformly, `arrival` takes the first images, and `oracle` picks the truly worst masks.
- **Gains hold across multiple budgets.** Selected images beat random selection by 0.5 to 0.7 percentage points at budgets of 5, 10, 15, and 20 images. At 3 images the difference is unclear.
- **Scene diversity matters as much as error detection.** At 10 images, the truly worst masks did no better than random selection because they clustered in the same scenes.
- **An earlier smaller run had a bug.** It reported 3.4% versus 4.3% and failed one internal check. See [its output](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/shared/night2/out_closed_loop_lamella.md).
- **3D retraining checks remain inconclusive.** Preliminary runs on [vesicles](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/shared/night2/out_closed_loop_synapsenet.md) and [mitochondria](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/shared/night2/out_closed_loop_mitoem.md) pointed in the same direction without proving a gain.

### Threshold calibration data

- We calibrated lamella thresholds on the provided masks and proofread labels of the [132 development images](../shared/splits/lamella_split.json).
- We calibrated volume thresholds on pairwise agreement among the provided masks without using the published ground truth.
- We did not download or use the upstream lamella record (Zenodo 21804785), which holds the answers.

## What we tried and left out

| Method | Outcome |
|---|---|
| Small neural network trained to spot the proofread lamella mask | Scored 83% versus 60% on the provided masks, but failed to beat judge v7 on masks from 8 other models, scoring 73% versus 79% with a difference of -13 to +2 points. Read [the report](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/workspaces/will/judge100/README.md). |
| Pretrained models as a second opinion, including SAM 2, micro-sam, and DINOv2 | Did not beat simple checks on the provided masks. Read [the day-run report](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/docs/notes/2026-12-16-day-run-ml-checks.md). |
| Trained combination of 32 features | Averaged 64%, but dropped to 8% to 15% on an unseen image group. Read [the signal sweep](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/docs/notes/2026-12-15-lamella-signal-sweep.md). |
| Recalibrated thresholds for unseen models | Even for a looser 1% pixel-error target, thresholds did not hold on masks from unseen models. Read [the day-run report](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/docs/notes/2026-12-16-day-run-ml-checks.md). |
| Adapting thresholds from user decisions | Allowed uninspected bad masks to be auto-accepted under adversarial tests. Read [the attack report](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/workspaces/yoel/design-critics/attack-learn.md). |

All 219 logged experiments are listed in [experiments.json](https://github.com/will700/mic-hackathon/blob/56f86781935198a28b64c531e7f407a51c82c70c/shared/explorer/web/results/experiments.json) and displayed at [seg-explorer.vercel.app](https://seg-explorer.vercel.app).
