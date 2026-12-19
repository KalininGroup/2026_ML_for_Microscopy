import csv

from molgenesis._env import configure_runtime_env

configure_runtime_env()

import numpy as np
import torch

from molgenesis.dataset import HRAMFDataset


def _write_sample(root, sample_id, mol_id):
    sample_dir = root / sample_id
    sample_dir.mkdir()
    base = np.arange(128 * 128, dtype=np.float32).reshape(128, 128)
    stack = np.stack([base + z for z in range(10)])
    np.save(sample_dir / "df_exp.npy", stack)
    np.save(sample_dir / "df_clean.npy", stack)
    np.save(sample_dir / "atomic_disks.npy", (base / base.max()).astype(np.float32))
    return {
        "sample_id": sample_id,
        "mol_id": mol_id,
        "smiles": "C",
    }


def test_dataset_splits_by_molecule_and_loads_expected_tensors(tmp_path):
    rows = []
    for mol_id in ("mol_a", "mol_b", "mol_c", "mol_d"):
        for variant in range(2):
            sample_id = f"{mol_id}_v{variant:02d}"
            rows.append(_write_sample(tmp_path, sample_id, mol_id))

    with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=["sample_id", "mol_id", "smiles"])
        writer.writeheader()
        writer.writerows(rows)

    train = HRAMFDataset(tmp_path, split="train", val_ratio=0.5, seed=7, augment=False)
    val = HRAMFDataset(tmp_path, split="val", val_ratio=0.5, seed=7, augment=False)
    train_molecules = {sample["mol_id"] for sample in train.samples}
    val_molecules = {sample["mol_id"] for sample in val.samples}
    assert train_molecules.isdisjoint(val_molecules)
    assert len(train) + len(val) == len(rows)

    item = train[0]
    assert item["x"].shape == (10, 128, 128)
    assert item["y"].shape == (1, 128, 128)
    assert item["x"].dtype == torch.float32
    assert item["x"].isfinite().all()
    assert item["y"].isfinite().all()
    assert abs(float(item["x"].mean())) < 1e-5


def test_augmentation_is_synchronized(tmp_path, monkeypatch):
    row = _write_sample(tmp_path, "mol_a_v00", "mol_a")
    with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=["sample_id", "mol_id", "smiles"])
        writer.writeheader()
        writer.writerow(row)

    choices = iter((1, 1))
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor(next(choices)))
    item = HRAMFDataset(tmp_path, split="train", augment=True)[0]
    assert torch.equal(torch.argsort(item["x"][0].flatten()), torch.argsort(item["y"][0].flatten()))
