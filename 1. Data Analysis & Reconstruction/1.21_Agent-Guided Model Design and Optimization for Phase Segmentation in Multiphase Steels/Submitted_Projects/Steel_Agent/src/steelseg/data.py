import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .spec import ROOT, load_spec, read_split


def load_pair(image_id, spec=None):
    spec = spec or load_spec()
    split, n = image_id.split("_", 1)  # "val_49" -> data/processed/val/{images,masks}/49.png
    root = ROOT / spec["data"]["root"] / split
    img = np.array(Image.open(root / "images" / f"{n}.png").convert("L"), dtype=np.float32) / 255.0
    mask = np.array(Image.open(root / "masks" / f"{n}.png"), dtype=np.int64)
    return img, mask


def default_train_transform(img, mask):
    """Random flips and 90-degree rotations. Variants may replace this via model.train_transform."""
    k = random.randint(0, 3)
    img, mask = np.rot90(img, k), np.rot90(mask, k)
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


class SteelDataset(Dataset):
    def __init__(self, split, transform=None):
        self.spec = load_spec()
        self.ids = read_split(split, self.spec)
        self.transform = transform
        self.cache = {i: load_pair(i, self.spec) for i in self.ids}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img, mask = self.cache[self.ids[idx]]
        if self.transform:
            img, mask = self.transform(img, mask)
        return torch.from_numpy(np.asarray(img, np.float32))[None], torch.from_numpy(np.asarray(mask, np.int64)), self.ids[idx]
