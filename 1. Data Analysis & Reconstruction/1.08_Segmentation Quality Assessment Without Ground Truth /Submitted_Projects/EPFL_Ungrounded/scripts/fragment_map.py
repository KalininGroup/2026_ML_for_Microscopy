"""Error map of small fragments and holes for one 3D prediction (hack.features.structure.fragment_map).

Writes `results/<user>/errormaps/fragments/<volume>_pred_<id>.tif` (float32, same shape as the prediction,
0 = confident, fragments `1 - size / small`, holes 1) and a PNG next to it: the image, the prediction and
the map on the slice with the most flagged voxels, and the flagged voxels per slice.

Usage:
    uv run python scripts/fragment_map.py --dataset cryoet --volume CryoET008 --pred 106
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from hack.common import paths
from hack.common.roi import DATASETS, load_roi
from hack.features.structure import fragment_map

SMALL = {"cryoet": 500, "placenta": 1000}  # as in scripts/compute_features.py


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--volume", required=True)
    ap.add_argument("--pred", type=int, required=True)
    args = ap.parse_args()

    roi = load_roi(args.dataset, args.volume)
    mask = roi.prediction(args.pred)
    emap = fragment_map(mask, SMALL[args.dataset])
    out = paths.results("errormaps", "fragments", f"{args.volume}_pred_{args.pred}.tif")
    tifffile.imwrite(out, emap)

    per_slice = (emap > 0).sum(axis=(1, 2))
    z = int(per_slice.argmax())
    img = np.asarray(roi.image()[z], dtype=np.float32)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.5), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title(f"image, slice {z}")
    ax[1].imshow(mask[z], cmap="gray")
    ax[1].set_title(f"prediction {args.pred}")
    ax[2].imshow(img, cmap="gray")
    ax[2].imshow(np.ma.masked_equal(emap[z], 0), cmap="autumn_r", vmin=0, vmax=1)
    ax[2].set_title("flagged: fragments and holes")
    for a in ax[:3]:
        a.axis("off")
    ax[3].plot(per_slice)
    ax[3].set_xlabel("slice")
    ax[3].set_ylabel("flagged voxels")
    ax[3].set_title("flagged voxels per slice")
    fig.suptitle(f"{args.dataset} {args.volume} pred {args.pred}: {int((emap > 0).sum())} flagged voxels")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=110)
    print(f"-> {out} and {out.with_suffix('.png').name}")


if __name__ == "__main__":
    main()
