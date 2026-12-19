# AI3D HR-AFM Training Handoff

## Dataset status

The current handoff contains the **384 completed samples** listed in `data/train_ai3d/manifest.csv`, covering 77 molecule IDs. The 1,000-sample generation was stopped before completion, so this is a partial dataset. Four interrupted sample directories are not listed in the manifest and are not included in the handoff archive.

The manifest is authoritative: only its sample IDs are packaged or loaded. The packaging script records the current sample and split counts in `handoff_summary.json`.

## Files and layout

The working dataset is in `data/train_ai3d/`. Each complete sample directory contains:

- `df_exp.npy`: noisy HR-AFM input, `float32`, shape `(10, 128, 128)`.
- `df_clean.npy`: clean HR-AFM input, same shape; optional alternative input.
- `atomic_disks.npy`: ASD-AFM target in `[0, 1]`, shape `(128, 128)`.
- `metadata.json`: sample and molecule IDs, SMILES, atom symbols, coordinates, charges, and array shape.
- `preview.png`: four-panel visual check; present for the 12 previewed samples.

At the dataset root:

- `config.json`: simulation preset and parameters.
- `manifest.csv`: index of all completed samples.
- `train_manifest.csv` and `val_manifest.csv`: fixed, molecule-grouped split indices.
- `handoff_summary.json`: counts, shapes, split seed, and partial/complete status.

[`data/train_ai3d_handoff.zip`](https://media.githubusercontent.com/media/Molgenesis/molgenesis-hackathon/2cf589759b96ec3c7fe8f89abf67cdcab36a2850/data/train_ai3d_handoff.zip) is a portable bundle containing those root files, the guide, and only the complete samples in the manifest. The adjacent `.sha256` file can be used to verify the archive after copying.

## Model input and target

Use `df_exp.npy` as `x` and `atomic_disks.npy` as `y`. `HRAMFDataset` normalizes `x` per sample, adds the target channel dimension, and returns:

- `x`: `(10, 128, 128)`
- `y`: `(1, 128, 128)`
- `smiles`: molecule string
- `sample_id`: sample identifier

The split is by `mol_id`, so different variants of one molecule cannot leak across train and validation. With the default split (`val_ratio=0.15`, `seed=42`), the current snapshot has 324 training samples and 60 validation samples. Random 90-degree rotations and horizontal flips are applied synchronously to input and target during training only.

```python
from torch.utils.data import DataLoader
from molgenesis.dataset import HRAMFDataset

data_dir = "data/train_ai3d"
train_data = HRAMFDataset(data_dir, split="train", val_ratio=0.15, seed=42)
val_data = HRAMFDataset(
    data_dir, split="val", val_ratio=0.15, seed=42, augment=False
)
train_loader = DataLoader(train_data, batch_size=8, shuffle=True, num_workers=0)
val_loader = DataLoader(val_data, batch_size=8, shuffle=False, num_workers=0)
```

For clean-input experiments, pass `use_clean=True` to both datasets. Keep the same split seed and ratio for reproducible membership.

## Rebuild or share the handoff

From the repository root, run:

```powershell
python scripts/prepare_ai3d_handoff.py
```

This validates sample files, writes the fixed train/validation manifests and summary, then creates the ZIP and SHA-256 checksum. After resuming simulation generation, run it again to refresh the handoff. The simulation runner skips already-completed samples and can continue into the same `data/train_ai3d/` directory.

The loader implementation is in [`src/molgenesis/dataset.py`](../src/molgenesis/dataset.py); simulator details are in [`src/molgenesis/simulation/README.md`](../src/molgenesis/simulation/README.md).
