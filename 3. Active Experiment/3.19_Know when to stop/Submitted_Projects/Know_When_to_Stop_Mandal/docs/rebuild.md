# Rebuild from HCCI pixels

[Quick CPU replay](../README.md) · [Decision rule](method.md) · [Sources](sources.md)

The normal replay starts with saved model outputs. The optional reconstruction starts with original images and two local checkpoints. It freezes both backbones, fits the donor classifiers and computes all potential views. Replay then charges only the observations each policy requests.

## 1 · Prepare the images

Run from the repository root in an activated Python 3.13 environment. The commands below use a POSIX shell. If you already have the pinned raw selection, point `RAW` at its directory containing `Images/` and `Masks/` and skip the starter download.

```sh
python -m pip install -r requirements-models.txt
git clone https://github.com/DL4EM/michack3-reliable-sem.git starter
git -C starter checkout --detach 9521d94c5ecef9b7bf823643dae11a317b577593
(cd starter && PYTHONPATH=src python -m reliable_sem.download)
RAW=starter/data/raw
```

The downloader selects 48 observations and their annotations from [HCCI v1](https://doi.org/10.5281/zenodo.21931379). If the server does not support partial transfers, download the original ZIP from Zenodo and use the starter's `--archive` option.

```sh
(cd starter && PYTHONPATH=src python -m reliable_sem.download --archive "/absolute/path/HCCI Dataset .zip")
```

The rebuild checks the pixel hashes for each crop and compares the magenta class across all four annotation files per field. To repeat the registration test and the starter's Otsu and training-mean comparisons, run these from the project root. The starter baseline requires its processed data folder.

```sh
python -m sem319.alignment --raw "$RAW" --output runs/alignment
PYTHONPATH=starter/src python -m reliable_sem.benchmark --method otsu \
  --data starter/data/processed --output runs/starter
```

The alignment command checks offsets and statuses at 108 landmarks. Five fields fail at least one test. No image is moved. Compare `runs/starter/roi_results.csv` with [the original starter readings](../reference/starter.csv). Divide the starter's per-field `cost_proxy` by 1,048,576 to get dwell units.

## 2 · Supply the checkpoints

Obtain these files from the pinned model repositories under their respective terms. Access to the DINOv3 checkpoint may require accepting the provider's conditions. Place the files as shown below or change the paths in the next command. The encoders check the SHA-256 values before loading. No model download occurs inside the program.

| File | SHA-256 |
|---|---|
| [models/dinov3/model.safetensors](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/tree/30c1109559f65dea34316b0d4842d35c5771fe11) | `45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941` |
| [models/dinov2/model.safetensors](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |
| [models/dinov2/config.json](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) | `1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d` |

## 3 · Fit and replay

Start with the 12 centres. Set `DEVICE=mps` on an Apple Silicon Mac to match the recorded DINOv3 backend. Other choices are `cpu` and `cuda` with a compatible installation. DINOv2 runs on CPU. On macOS, set `VECLIB_MAXIMUM_THREADS=1` before starting Python because parallel reductions can swap nearly tied pixels.

```sh
export VECLIB_MAXIMUM_THREADS=1
DEVICE=cpu
python -m sem319.rebuild --raw "$RAW" --device "$DEVICE" \
  --dinov3 models/dinov3/model.safetensors --dinov2 models/dinov2 \
  --output runs/centre-maps
python -m sem319 --maps runs/centre-maps --verify
```

To encode all 588 positions, add `--full` to **both** commands. This is substantially slower than the saved-map replay. Use a new directory for the larger bank.

```sh
python -m sem319.rebuild --full --raw "$RAW" --device "$DEVICE" \
  --dinov3 models/dinov3/model.safetensors --dinov2 models/dinov2 \
  --output runs/all-maps
python -m sem319 --maps runs/all-maps --full --verify
```

The [rebuild](../sem319/rebuild.py) writes DINOv3 coefficients and scaling parameters in `heads/`, inner validation errors in `validation.csv`, numerical maps by scan and a manifest. DINOv2 fits are regenerated in memory. The three folds use the same donor assignments as the saved maps.

- [DINOv3-L/16](../sem319/models/dinov3.py) samples one labelled pixel per 16 × 16 patch with seed 17. It compares three regularisation settings by swapping the two donor specimens between training and validation. Each exposure gets a selected head and a second head fixed at C = 0.001. The pinned scikit-learn version passes a retired optimizer logging option. Only the matching `iprint` warning is filtered. Convergence checks remain active.
- [DINOv2-S/14](../sem319/models/dinov2.py) combines intermediate and final tokens. It fits fractional logistic regression to patch occupancies and uses eight nearest neighbours per donor specimen. Sampling uses seed 319.
- [Risk calibration](../sem319/uncertainty.py) uses the archived single-donor measurements in [calibration.csv](../data/calibration.csv), even with rebuilt maps. It refits the interval model separately for each held specimen. The raw rebuild regenerates the main measurement probes and score maps. It does not rerun the historical single-donor image experiments.

## Interpreting differences

The full reference check compares decisions, acquisition order, costs, numeric measurements, available mask hashes and overlaps. It accepts absolute numeric differences up to `1e-10` in area fractions and requires matching recorded mask digests. If a rebuilt decision differs, inspect `differences.csv` in the printed replay folder. Different hardware, numerical kernels or thread counts can change a boundary pixel or a decision close to the threshold. Compare the traces before attributing a difference to the policy.

The SHA-256 lists in [data](../data/checksums.json) and [reference](../reference/checksums.json) identify the bundled inputs. Store generated files under `runs/`. The code refuses to overwrite a nonempty output directory.
