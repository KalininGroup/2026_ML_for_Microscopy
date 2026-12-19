import csv
from pathlib import Path
from typing import Dict, List, Literal, TypedDict

from ._env import configure_runtime_env

configure_runtime_env()

import numpy as np
import torch
from torch.utils.data import Dataset


class HRAMFSample(TypedDict):
    x: torch.Tensor
    y: torch.Tensor
    smiles: str
    sample_id: str


class HRAMFDataset(Dataset[HRAMFSample]):
    """Load simulated HR-AFM stacks and ASD-AFM atomic-disk targets."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: Literal["train", "val", "all"] = "train",
        val_ratio: float = 0.15,
        seed: int = 42,
        use_clean: bool = False,
        augment: bool = True,
    ) -> None:
        if split not in {"train", "val", "all"}:
            raise ValueError("split must be 'train', 'val', or 'all'")
        if not 0.0 <= val_ratio < 1.0:
            raise ValueError("val_ratio must be in [0, 1)")

        self.dataset_dir = Path(dataset_dir)
        self.use_clean = use_clean
        self.augment = augment and split == "train"
        manifest_path = self.dataset_dir / "manifest.csv"
        with manifest_path.open("r", newline="", encoding="utf-8") as manifest_file:
            rows = list(csv.DictReader(manifest_file))
        if not rows:
            raise ValueError(f"No samples found in manifest: {manifest_path}")

        groups = sorted({row["mol_id"] for row in rows})
        if split == "all":
            selected_groups = set(groups)
        else:
            shuffled_groups = groups.copy()
            np.random.default_rng(seed).shuffle(shuffled_groups)
            if len(groups) < 2:
                n_val_groups = 0
            else:
                n_val_groups = min(len(groups) - 1, max(1, round(len(groups) * val_ratio))) if val_ratio else 0
            val_groups = set(shuffled_groups[:n_val_groups])
            selected_groups = val_groups if split == "val" else set(groups) - val_groups

        self.samples: List[Dict[str, str]] = [row for row in rows if row["mol_id"] in selected_groups]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> HRAMFSample:
        sample = self.samples[index]
        sample_dir = self.dataset_dir / sample["sample_id"]
        x_name = "df_clean.npy" if self.use_clean else "df_exp.npy"
        x = np.load(sample_dir / x_name).astype(np.float32, copy=False)
        y = np.load(sample_dir / "atomic_disks.npy").astype(np.float32, copy=False)
        if x.ndim != 3 or y.ndim != 2 or x.shape[1:] != y.shape:
            raise ValueError(
                f"Invalid sample shapes for {sample['sample_id']}: x={x.shape}, y={y.shape}"
            )
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Non-finite values in sample {sample['sample_id']}")

        x_tensor = torch.from_numpy(x)
        x_tensor = (x_tensor - x_tensor.mean()) / (x_tensor.std() + 1e-6)
        y_tensor = torch.from_numpy(y).unsqueeze(0)
        if self.augment:
            k = int(torch.randint(0, 4, ()).item())
            x_tensor = torch.rot90(x_tensor, k, dims=(-2, -1))
            y_tensor = torch.rot90(y_tensor, k, dims=(-2, -1))
            if bool(torch.randint(0, 2, ()).item()):
                x_tensor = torch.flip(x_tensor, dims=(-1,))
                y_tensor = torch.flip(y_tensor, dims=(-1,))

        return {
            "x": x_tensor,
            "y": y_tensor,
            "smiles": sample["smiles"],
            "sample_id": sample["sample_id"],
        }
