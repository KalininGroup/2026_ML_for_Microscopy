"""Tip-height study on a height stack (default: the PTCDA Z0..Z14 series).

    python scripts/run_distance.py                       # label-free scores only (no API needed)
    python scripts/run_distance.py --claude              # also ask Claude far/ideal/close per image

Writes results/distance/<folder>_distance.csv and a contact sheet PNG.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from hrafm.io import list_images, load_image  # noqa: E402
from hrafm.distance import sharpness, z_index, judge_with_claude  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default="data/raw/HRAFM-exp-images/PTCDA")
ap.add_argument("--claude", action="store_true", help="ask Claude far/ideal/close (uses the fast model)")
ap.add_argument("--model", default=None, help="override the model for this run")
ap.add_argument("--out", default="results/distance")
a = ap.parse_args()

files = list_images(a.folder)
if not files:
    sys.exit(f"No images in {a.folder}")
files.sort(key=lambda p: (z_index(p) is None, z_index(p) or 0, p.name))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

rows, imgs = [], []
for f in files:
    img = load_image(f); imgs.append(img)
    row = {"file": f.name, "z": z_index(f), **sharpness(img)}
    if a.claude:
        row.update({f"claude_{k}": v for k, v in judge_with_claude(img, a.model).items()})
    rows.append(row)
    print(json.dumps(row))

df = pd.DataFrame(rows)
df["rank_sharpness"] = df["hf_ratio"].rank(ascending=False).astype(int)
df.to_csv(out / f"{Path(a.folder).name}_distance.csv", index=False)
best = df.loc[df["hf_ratio"].idxmax()]
print(f"\nSharpest image (label-free): {best['file']} (z index {best['z']})")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
n = len(imgs); cols = min(5, n); rws = (n + cols - 1) // cols
fig, axs = plt.subplots(rws, cols, figsize=(3 * cols, 3.2 * rws), squeeze=False)
for ax in axs.flat:
    ax.axis("off")
for ax, img, r in zip(axs.flat, imgs, rows):
    ax.imshow(img, cmap="gray")
    t = f"Z{r['z']}  hf={r['hf_ratio']:.3f}"
    if a.claude and "claude_distance" in r:
        t += f"\n{r['claude_distance']} ({r.get('claude_z_step_pm')} pm)"
    ax.set_title(t, fontsize=8)
fig.savefig(out / f"{Path(a.folder).name}_contact_sheet.png", dpi=90, bbox_inches="tight")
print("contact sheet:", out / f"{Path(a.folder).name}_contact_sheet.png")
