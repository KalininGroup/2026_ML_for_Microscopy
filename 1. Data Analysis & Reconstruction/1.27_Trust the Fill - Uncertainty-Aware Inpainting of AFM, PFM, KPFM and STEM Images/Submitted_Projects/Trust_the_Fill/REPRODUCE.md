# Reproduce DLBlend offline

Run the commands from the repository root in a Bash shell. DLBlend uses LaMa, a residual U-Net, a conditional diffusion model and the Self-Weighted Classical Ensemble. Its outputs are a reconstructed mean and a calibrated standard deviation in the original measurement units. The repository includes the training and reconstruction code. Challenge data, pretrained and fine-tuned model checkpoints, fitted mixture parameters and prediction files are supplied separately.

## Set up the environment

The reference environment used Python 3.14 and PyTorch 2.14.1 with CUDA. Use matching PyTorch and TorchVision builds for your platform. The CPU build can run the tests and inference. Full inference is compute-intensive, especially the diffusion model's eight samples of 50 DDIM steps per case.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eval.txt
# Use the platform-specific build if your machine uses CUDA.
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-neural.txt

export WORK="$PWD/runs/dlblend"
export STARTER_ROOT="$WORK/starter"
export CHALLENGE_DATA="$WORK/challenge-data"
export CHECKPOINTS="$WORK/checkpoints"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
mkdir -p "$STARTER_ROOT/challenge" "$CHALLENGE_DATA" "$CHECKPOINTS"
```

For CUDA, select the appropriate release from the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) and use `--device cuda` in the workflow commands. For installation without internet access, download wheels for the target platform first and point pip at the wheelhouse with `--no-index --find-links`.

## Obtain the challenge inputs

Place the organizers' five `DATASET.npz` and five `DATASET_manifest.json` files in `$CHALLENGE_DATA`. The dataset names are `afm_height`, `pfm_amplitude`, `topography`, `kpfm` and `stem`. If you need the files, use the data acquisition section of the [organizers' challenge notebook](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM%2C%20PFM%2C%20KPFM%20and%20STEM%20Images/inpainting_scan_prediction.ipynb).

The equivalent download-only setup below uses the organizers' `get_data` endpoint. Skip the entire block if you already have the ten files. The repository includes the two local I/O functions needed by its prediction commands and tests. [Organizer starter kit](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM%2C%20PFM%2C%20KPFM%20and%20STEM%20Images)

```bash
curl --fail --location --output "$STARTER_ROOT/challenge/scoring_client.py" \
  'https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM%2C%20PFM%2C%20KPFM%20and%20STEM%20Images/scoring_client.py'
printf '%s  %s\n' be8cf186c395f1cfaeab469bc81a7dd29c22a18b0168c99cb6af7c71f45b5a04 \
  "$STARTER_ROOT/challenge/scoring_client.py" | sha256sum --check
python -m pip install gradio_client==2.7.2
PYTHONPATH="$STARTER_ROOT${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
import os
from challenge.scoring_client import get_data

for dataset in ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem"):
    get_data(dataset, data_dir=os.environ["CHALLENGE_DATA"])
PY
```

From here the prediction and export commands run locally. Create the grouped rotations and additional holdouts across the original 122 masked images.

```bash
python -m trustfill prepare --source "$CHALLENGE_DATA" --dataset "$WORK/dataset"
python -m pytest -q
```

The reference preparation produced 3,660 cases with manifest SHA-256 `a0640ec1005c69fac91b12fd00832fe853f8c73673457a9ff65e99d44c8b3615`. The digest includes the input file bytes, so repacking archives can change it. Match both the source data and rotation membership when using original checkpoints. The groups are operational. The 19 STEM crops came from two frames with unknown per-crop provenance, and the folds may share source frames. Some AFM and PFM dependencies may also remain.

## Use the fine-tuned checkpoints

Use trusted copies of the 15 fine-tuned checkpoints for the original rotation models. Each directory contains both `model.pt` and its `training.json` receipt. The workflow verifies the SHA-256, training image IDs and training seed for each rotation. The base seed is `152026`, and fine-tuning uses `152026 + fold`. The seeded case ID determines each inference input seed.

```text
$CHECKPOINTS/
  lama_s4000/{0,1,2,3,4}/{model.pt,training.json}
  resunet_s1000/{0,1,2,3,4}/{model.pt,training.json}
  diffusion_s5000/{0,1,2,3,4}/{model.pt,training.json}
```

The original checkpoints and receipts are held by the team. Request an authorized copy if you need that exact trained model lineage. Alternatively, rebuild the initialization and fine-tune locally using the commands below. The fitting command can regenerate the three networks' member predictions directly from the 15 checkpoints and keeps a restartable local cache under `$WORK/fit/cache`. Allow roughly 8 GB for that cache.

```bash
python -m trustfill fit --source "$CHALLENGE_DATA" --dataset "$WORK/dataset" \
  --checkpoints "$CHECKPOINTS" --output "$WORK/fit" --device cuda
python -m trustfill export --source "$CHALLENGE_DATA" --dataset "$WORK/dataset" \
  --checkpoints "$CHECKPOINTS" --fit "$WORK/fit/fit.json" \
  --output "$WORK/export" --device cuda
```

Replace `cuda` with `cpu` for the CPU build. Use a fresh export directory and optionally pass `--image IMAGE_ID` to export a single original. Each `DATASET-full.npz` contains full `<image_id>__mean` and `<image_id>__std` arrays. Each `DATASET-payload.npz` contains the corresponding missing-pixel vectors in the organizers' format. The exporter preserves observed values, sets their standard deviation to zero and checks that every gap has a finite mean and positive finite standard deviation. `export.json` records file hashes and provenance. The output stays on disk.

### What the fit reproduces

For each rotation, the three neural models are trained on the Train groups. A global four-member simplex fit on Calibration anchors six mask-specific fits. The optimization minimizes NRMSE averaged over repeats, images, and equally weighted channel/mask cells, with a ridge penalty of 0.02 toward the anchor. The classical ensemble estimates its own weights separately for each image by testing its methods on temporarily hidden measurements. The calibration split also supplies the blend residuals used to estimate distance-dependent standard deviation for the fold. `results.json` reports the fold models on their Validation splits. Its NRMSE and CRPS use the known range before the added holdout as a stand-in for the complete image range.

For the original-mask export, DLBlend averages the five vectors per mask kind and independently averages each neural member's predictions across rotations. The final standard deviation comes from pooled held-out residuals of the five individual blends. It uses channel, mask kind and Euclidean distance to measured pixels, with edges at 2, 4, 8, 16 and 32 pixels. Estimates with fewer than two groups fall back to broader bins. The final export has no independent local score. The original targets are held by the organizers.

The public source and organizer inputs specify a rebuild of the procedure. Matching the historical predictions requires the original fine-tuned model files and receipts, and either the historical member predictions or inference under the original software and GPU settings. The refitted weights and calibration may differ at floating-point precision. Retraining can change them further. A complete byte-for-byte reconstruction would require the original member prediction caches, original-mask member exports and matching artifact serialization. The public repository carries none of those artifacts.

**Reproduction check.** A clean checkout regenerated the reference manifest. With all 15 original checkpoints and the frozen blend and calibration parameters, we replayed one STEM image with missing scan lines on an RTX 3090. Measured values and standard deviations matched exactly. The largest difference in predicted means was 0.0013% of the visible range. This check covered one image, without retraining or refitting.

## Rebuild the neural checkpoints

For each architecture we pretrained two networks, one for scanning probe microscopy (SPM) and one for STEM. Our [prepared pool](pretraining/sources.json) contains **5,236 images and crops** before the [split by sample group](examples/pretrain_common.py) that reserves some for pretraining validation.

| Network | Source | Images or crops | File | License |
| --- | --- | ---: | --- | --- |
| SPM | [Moses and Reinhart, MoS₂ AFM](https://zenodo.org/records/8432222) | 262 | `MoS2_analysis_processed_data.pkl` | CC BY 4.0 |
| SPM | [Parker, Lee et al., BaSnO₃ AFM](https://zenodo.org/records/23348710) | 11 | `AFM.zip` | CC BY 4.0 |
| STEM | [Ede, Warwick STEM crops](https://zenodo.org/records/3689490) | 4,663 | `96x96_stem_crops.npy` | CC BY 4.0 |
| STEM | Simulated graphene | 300 | Generated by [our simulator](pretraining/builders.py) | Team-generated |

Place the three original Zenodo files in `$WORK/pretraining/raw/` using the listed filenames. Use the original release of the MoS₂ pickle, which the builder reads with a restricted unpickler. The simulator generates graphene images with seed 0. Visible measurements from all 19 challenge STEM tiles informed the ranges of lattice spacing and noise.

```bash
export PRETRAIN="$WORK/pretraining"
mkdir -p "$PRETRAIN/raw"
# Place the three external release files in "$PRETRAIN/raw" first.
python -m pip install -r pretraining/requirements.txt
python -m pretraining.prepare_data --root "$PRETRAIN" --all
```

If you have the team's authorized prepared bundle, use `python -m pretraining.prepare_data --root "$PRETRAIN" --archive "$PRETRAIN_ARCHIVE"` in a fresh directory instead. The importer validates the four files against their expected hashes, shapes and metadata. The raw rebuild checks shape and metadata. Its output-file checksums can differ with the compression environment.

Obtain the original big-LaMa archive and verify its SHA-256 before extracting `best.ckpt`. The converter checks the checkpoint SHA-256 prefix and extracts only generator tensors. [big-LaMa weights](https://huggingface.co/smartywu/big-lama) For residual U-Net, place the [official TorchVision ResNet-34 `IMAGENET1K_V1` weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html) in the TorchVision cache before offline pretraining. The diffusion model starts from random initialization.

```bash
curl --fail --location --output "$PRETRAIN/big-lama.zip" \
  'https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip'
printf '%s  %s\n' f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6 \
  "$PRETRAIN/big-lama.zip" | sha256sum --check
export BIG_LAMA_CKPT="$PRETRAIN/best.ckpt"
unzip -p "$PRETRAIN/big-lama.zip" big-lama/models/best.ckpt > "$BIG_LAMA_CKPT"

export TORCH_HOME="$WORK/torch"
mkdir -p "$TORCH_HOME/hub/checkpoints"
curl --fail --location --output "$TORCH_HOME/hub/checkpoints/resnet34-b627a593.pth" \
  'https://download.pytorch.org/models/resnet34-b627a593.pth'

python -m examples.lama_convert --checkpoint "$BIG_LAMA_CKPT" \
  --output "$PRETRAIN/big-lama-generator.pt"
python -m examples.lama_pretrain --data "$PRETRAIN/processed" \
  --generator "$PRETRAIN/big-lama-generator.pt" --output "$PRETRAIN/lama-pretrain.pt" \
  --steps 10000 --batch-size 8 --lr 0.0001 --workers 4 --precision float32 --device cuda
python -m examples.resunet_pretrain --data "$PRETRAIN/processed" \
  --output "$PRETRAIN/resunet-pretrain.pt" --steps 10000 --batch-size 32 --lr 0.0003 \
  --workers 8 --precision float32 --weight-decay 0.0001 --log-every 100 --checkpoint-every 1000 --device cuda
python -m examples.diffusion_pretrain --data "$PRETRAIN/processed" \
  --output "$PRETRAIN/diffusion-pretrain.pt" --steps 20000 --batch-size 32 --lr 0.0002 --workers 6 --precision float32 --device cuda
```

The U-Net pretraining settings match the original checkpoint metadata (seed 152026, SHA-256 `56daaf2a032c7e19735a498f6605218c97ceebc5244e719fe08ff744660081ee`). The other two pretraining commands follow the original job script. The fine-tuning entry point fixes the original member settings and selects the Train groups for the explicit rotation. Training loss uses only additionally held-out measured pixels. Local training snapshots are written under `runs/resume/`.

```bash
for fold in 0 1 2 3 4; do
  for pair in lama:lama unet:resunet diffusion:diffusion; do
    python -m trustfill train --source "$CHALLENGE_DATA" --dataset "$WORK/dataset" \
      --checkpoints "$CHECKPOINTS" --fold "$fold" --member "${pair%%:*}" \
      --initial "$PRETRAIN/${pair#*:}-pretrain.pt" --device cuda
  done
done
```

Then use `fit` and `export` above. A full retrain is a new run of the same method. Treat its numerical results as a new measurement.

## Third-party attribution

- The challenge starter kit and organizer client come from the Kalinin Group's *2026 ML for Microscopy* repository. The copied local I/O routines carry the organizers' MIT license. The challenge defines the six mask geometries used to generate our local holdouts. Obtain the challenge files under the organizers' terms. [Bundled organizer license](licenses/organizer-MIT.txt) [Starter repository license](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/LICENSE)
- `examples/lama_ffc.py` adapts Roman Suvorov et al.'s *Resolution-robust Large Mask Inpainting with Fourier Convolutions*. The file documents the changes and includes the Apache-2.0 attribution. The [Apache-2.0 license text](licenses/Apache-2.0.txt) applies to that adaptation. The separately obtained big-LaMa weights are marked Apache-2.0 by their distributor. [LaMa source revision](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7) · [Weight distribution](https://huggingface.co/smartywu/big-lama)
- The residual U-Net uses TorchVision's BSD-3-Clause implementation of He et al.'s ResNet-34. TorchVision's ImageNet weights initialize its encoder during pretraining. [TorchVision license](https://github.com/pytorch/vision/blob/v0.29.1/LICENSE) · [Weight documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html)
- The external microscopy data releases and their licenses are attributed in the source table above. The imports retain source and license metadata in the resulting pretraining archives.
