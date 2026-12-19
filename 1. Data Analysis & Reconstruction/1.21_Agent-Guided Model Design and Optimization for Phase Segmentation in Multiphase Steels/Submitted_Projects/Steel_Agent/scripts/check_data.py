"""Data check (person B): label counts per split, martensite share, and near-duplicate crops across splits.
python scripts/check_data.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steelseg.spec import read_split  # noqa: E402

P = ROOT / "data/processed"


def load_pair(i):  # same files as steelseg.data.load_pair, without needing torch
    split, n = i.split("_", 1)
    img = np.array(Image.open(P / split / "images" / f"{n}.png"), np.float32) / 255.0
    return img, np.array(Image.open(P / split / "masks" / f"{n}.png"))

def thumb(i):
    img = Image.fromarray((load_pair(i)[0] * 255).astype(np.uint8))
    a = np.array(img.resize((32, 32)), np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def main():
    splits = {s: read_split(s) for s in ["train", "val", "test"]}
    for s, ids in splits.items():
        m = np.stack([load_pair(i)[1] for i in ids])
        lab = m != 255
        print(f"{s:5s} n={len(ids):3d}  martensite={100 * (m[lab] == 1).mean():.1f}%  ignored={100 * (~lab).mean():.2f}%")
    th = {i: thumb(i) for ids in splits.values() for i in ids}
    print("\nMost similar cross-split pairs (corr of 32x32 thumbnails; > 0.9 = look at them):")
    pairs = []
    for a in ["val", "test"]:
        for i in splits[a]:
            for j in splits["train"]:
                pairs.append((float(th[i] @ th[j] / th[i].size), f"{a}:{i}", f"train:{j}"))
    for c, i, j in sorted(pairs, reverse=True)[:10]:
        print(f"  {c:.3f}  {i}  ~  {j}")


if __name__ == "__main__":
    main()
