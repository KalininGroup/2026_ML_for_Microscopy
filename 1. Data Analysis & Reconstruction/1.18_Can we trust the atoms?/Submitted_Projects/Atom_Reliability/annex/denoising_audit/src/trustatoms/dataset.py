"""Dataset de la escalera de ruido (parejas ruido <-> noise-00).

Extraido de ``notebooks/01_denoising_y_auditoria.ipynb`` (celda 27).
Codigo original del equipo; sin cambios logicos.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


def normalize_percentile(image):
    lo, hi = np.percentile(image, [1, 99])
    return ((image - lo) / max(hi - lo, 1e-12)).astype(np.float32)


class Ladder30DenoiseDataset(Dataset):
    def __init__(self, df, dataset_dir, split=None, clean_level="noise-00", augment=False):
        self.dataset_dir = Path(dataset_dir)
        self.augment = augment

        if split is not None:
            df = df[df["split"] == split].copy()

        # Map each group_id to its clean reference file (e.g., "noise-00")
        clean_map = (
            df[df["noise_level"] == clean_level]
            .set_index("group_id")["file"]
            .to_dict()
        )

        # Pair all higher noise levels with the clean image from the same group_id
        noisy_df = df[df["noise_level"] != clean_level].copy()
        self.pairs = [
            (row["file"], clean_map[row["group_id"]], row["image_id"], row["noise_level"])
            for _, row in noisy_df.iterrows()
            if row["group_id"] in clean_map
        ]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        noisy_rel, clean_rel, image_id, noise_level = self.pairs[idx]

        with np.load(self.dataset_dir / noisy_rel, allow_pickle=False) as d:
            noisy = normalize_percentile(np.asarray(d["image"], dtype=np.float32))
        with np.load(self.dataset_dir / clean_rel, allow_pickle=False) as d:
            clean = normalize_percentile(np.asarray(d["image"], dtype=np.float32))

        # Random 90-degree rotations and flips during training
        if self.augment:
            k = int(torch.randint(0, 4, (1,)).item())
            noisy = np.rot90(noisy, k).copy()
            clean = np.rot90(clean, k).copy()
            if torch.rand(1).item() < 0.5:
                noisy = np.fliplr(noisy).copy()
                clean = np.fliplr(clean).copy()

        return (
            torch.from_numpy(noisy).unsqueeze(0),  # (1, H, W)
            torch.from_numpy(clean).unsqueeze(0),  # (1, H, W)
            image_id,
            noise_level,
        )