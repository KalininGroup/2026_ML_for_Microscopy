"""Segment SEM images with a trained model and report phase fractions (T13).

    python scripts/predict.py --model <model_dir> --out predictions/ image1.png image2.png ...

<model_dir> holds weights.pt and config.json: a run folder from the hub, or an
unpacked weights release. Writes, per image, <name>_labels.png (0 ferrite /
1 martensite), <name>_phases.png (in the dataset's mask colours), and
fractions.csv with the martensite and ferrite area fraction of every image.
Runs on CPU unless --device cuda is given.
"""

import argparse
import csv
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mh3.predict import colourise, load_model, phase_fractions, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", nargs="+", help="SEM images (PNG, JPEG, TIFF, ...)")
    ap.add_argument("--model", required=True, help="folder with weights.pt and config.json")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, cfg = load_model(args.model, args.device)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for path in args.images:
        labels = predict(model, cfg, path)
        name = os.path.splitext(os.path.basename(path))[0]
        Image.fromarray(labels).save(os.path.join(args.out, f"{name}_labels.png"))
        Image.fromarray(colourise(labels)).save(os.path.join(args.out, f"{name}_phases.png"))
        frac = phase_fractions(labels)
        rows.append({"image": os.path.basename(path), "martensite_fraction": round(frac["martensite"], 4),
                     "ferrite_fraction": round(frac["ferrite"], 4)})
        print(f"{name}: martensite {100 * frac['martensite']:.1f}%, ferrite {100 * frac['ferrite']:.1f}%")
    with open(os.path.join(args.out, "fractions.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} predictions to {args.out}/")


if __name__ == "__main__":
    main()
