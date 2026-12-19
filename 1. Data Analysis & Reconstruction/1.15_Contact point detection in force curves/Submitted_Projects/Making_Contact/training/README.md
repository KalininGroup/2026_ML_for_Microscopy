# Optional model refit

The release already includes trained weights. Use this command from the repository root to train a new set from your own data. The source checkout includes the training module. Install the inference dependencies as described in the [quick start](../README.md).

## Prepare two private inputs

Keep the inputs and output folder outside the checkout. The raw acquisitions and human annotations used in the benchmark are private.

1. **Human annotations.** The data directory is searched recursively for `annotated_retract_force_curves*.csv`. Each file needs columns `curve_id`, `point_index`, `x_nm`, `force_nN` and `state`. Each curve has 306 samples in decreasing x order, numbered 1 through 306. State 0 precedes contact, 1 marks one sample and 2 follows it. Use separate files for independent readers. Identical force traces with matching axes are grouped and the contact votes are averaged. Include each reader's annotations once.
2. **Unlabeled force.** Save a floating-point NumPy `.npy` array with shape `(U, 306)` in calibrated nanonewtons, one complete retraction per row. Use the same orientation, sample spacing and calibration as the supervised data. Each row must be finite and nonflat. Raw detector counts, columns of contact estimates and approach segments must be removed or converted before training. The loader memory-maps the raw array, checks it in blocks and shuffles only the row indices. The supervised data must fit in memory.

**Exclude every supervised pixel from the raw matrix by acquisition and pixel identity before export.** The script checks for exact signal overlaps at float32 precision. It cannot detect all duplicates after a baseline correction, rounding or another calibration. Reserve independent evaluation acquisitions by excluding them from both inputs. No confidence score, AI contact estimate or sample identifier enters the training targets.

## Run from the repository root

Substitute paths to your data. Choose an output directory that does not exist.

```sh
python -m training.fit --data ../private/human --raw ../private/unlabeled_nN.npy --out ../private/refit --device cpu
python -m afm_contact --self-test --models ../private/refit
```

To train the three U-Nets on one visible GPU, replace `--device cpu` with `--device cuda:0` in the first command and use a CUDA-enabled PyTorch installation. Seeds run sequentially. The compact CNN and XGBoost use the CPU in both cases.

## Recipe and outputs

| Component | Training |
| --- | --- |
| XGBoost | 80 boosting rounds, seed 42, two threads |
| Compact CNN | 18 epochs, seed 100, batch size 64 |
| Three U-Nets | Seeds 801, 802 and 803. Each sees one shuffled pass over all eligible raw rows in batches of 128, including the final partial batch. Each then trains on the human votes for 20 epochs in batches of 96. |

Masked-force pretraining reconstructs hidden spans of the measured force. Fine-tuning transfers the stem and encoder/decoder, initializes a fresh prediction head and resets batch normalization statistics. The exact architecture and loss settings live in [pretrain.py](pretrain.py). Input ordering, hardware and package versions can affect the resulting weights even with fixed seeds.

The completed folder contains `xgb.ubj`, `cnn.pt`, `pretrained.pt`, `sha256.json` and `training.json`. The last file records counts, seeds, versions, configuration and training losses. Pass the whole folder through `--models` for inference. If a run stops before completion, use a fresh output directory for the next attempt.

## Validation boundary

This command fits deployment weights on all supplied supervised curves. Training losses do not measure generalization. The [benchmark](../docs/VALIDATION.md) used separate fits with one acquisition grid held out at a time. To evaluate another dataset this way, create fresh inputs per fold, withholding the entire evaluation acquisition from supervised learning and pretraining. Score the withheld curves only with that fold's weights, keeping repeats of any one curve in the same fold.
