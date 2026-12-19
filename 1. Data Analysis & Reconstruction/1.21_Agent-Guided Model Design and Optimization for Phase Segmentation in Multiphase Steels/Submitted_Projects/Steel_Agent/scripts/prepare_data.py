"""Convert data/raw/{train,val,test} -> data/processed/{train,val,test}/{images,masks}/<n>.png (labels 0/1/255).

Images: grayscale PNG, 512x512. The raw files are 512 or 513 px per side (image and mask can differ
by 1 px), so both are cropped to the top-left 512x512.   Masks: uint8 PNG, 0 = ferrite, 1 = martensite, 255 = ignore.
The Zenodo masks are RGB with 3 colours (checked on samples 0, 130 and test 27):
    (62, 38, 168) dark blue  -> ferrite     -> 0
    (20, 190, 184) teal      -> martensite  -> 1
    (249, 251, 21) yellow    -> damage      -> 255 (ignore)   <- team decision 15 Dec, see docs/decisions.md
Any other colour is mapped to its nearest of the three and counted in the report.
Image ids used in the code: <split>_<n>, e.g. val_49 (train and test both have numbers 25..31)."""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
COLOURS = np.array([[62, 38, 168], [20, 190, 184], [249, 251, 21]])
LABELS = np.array([0, 1, 255], dtype=np.uint8)


def convert_mask(path):
    rgb = np.array(Image.open(path).convert("RGB")).astype(np.int32)
    d = ((rgb[..., None, :] - COLOURS[None, None]) ** 2).sum(-1)
    exact = (d.min(-1) == 0).mean()
    return LABELS[d.argmin(-1)], exact


def main():
    n, worst = 0, 1.0
    for folder in ["train", "val", "test"]:
        (OUT / folder / "images").mkdir(parents=True, exist_ok=True)
        (OUT / folder / "masks").mkdir(parents=True, exist_ok=True)
        for img_path in sorted((RAW / folder / "input").glob("*.png"), key=lambda p: int(p.stem)):
            mask_path = RAW / folder / "output" / img_path.name
            if not mask_path.exists():
                print("no mask for", img_path); continue
            img = np.array(Image.open(img_path).convert("L"))[:512, :512]
            mask, exact = convert_mask(mask_path)
            mask = mask[:512, :512]
            assert img.shape == (512, 512) and mask.shape == (512, 512), img_path
            Image.fromarray(img).save(OUT / folder / "images" / f"{img_path.stem}.png")
            Image.fromarray(mask).save(OUT / folder / "masks" / f"{img_path.stem}.png")
            n, worst = n + 1, min(worst, exact)
    print(f"{n} pairs written to {OUT}. Lowest share of exactly-matching mask colours: {worst:.4f}")


if __name__ == "__main__":
    main()
