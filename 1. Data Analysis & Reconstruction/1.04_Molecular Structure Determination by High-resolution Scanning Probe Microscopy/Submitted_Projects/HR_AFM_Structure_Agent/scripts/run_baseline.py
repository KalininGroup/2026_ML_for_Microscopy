"""Segment every image in a folder and write a CSV of molecule descriptors + overlays.

    python scripts/run_baseline.py data/raw results/baseline
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.color import label2rgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hrafm.io import list_images, load_image  # noqa: E402
from hrafm.analysis import preprocess, segment  # noqa: E402


def main(src: str, out: str) -> None:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    files = list_images(src)
    if not files:
        sys.exit(f"No images found in {src}. See data/README.md.")
    for f in files:
        img = preprocess(load_image(f))
        labels, mols = segment(img)
        for m in mols:
            rows.append({"file": f.name, **m.to_dict()})
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(img, cmap="gray"); ax[0].set_title(f.name)
        ax[1].imshow(label2rgb(labels, image=img, alpha=0.3, bg_label=0))
        for m in mols:
            ax[1].text(m.bbox[1], m.bbox[0], f"{m.id}:{m.label}", color="yellow", fontsize=7)
        for a in ax:
            a.axis("off")
        fig.savefig(out_dir / f"{f.stem}_overlay.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "molecules.csv", index=False)
    print(f"{len(files)} images, {len(df)} molecules -> {out_dir}")
    if len(df):
        print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw",
         sys.argv[2] if len(sys.argv) > 2 else "results/baseline")
