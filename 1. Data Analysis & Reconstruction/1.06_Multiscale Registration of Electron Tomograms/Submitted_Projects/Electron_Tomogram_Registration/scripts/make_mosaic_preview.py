"""Preview PNG of the exported mosaic: medium-mag slab with the placed high-mag tomograms pasted in."""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from scipy.ndimage import gaussian_filter

ap = argparse.ArgumentParser()
ap.add_argument("--aligned", required=True, help="export_aligned.py output folder")
ap.add_argument("--z", type=int, nargs=2, default=[8, 28])
args = ap.parse_args()

with mrcfile.mmap(f"{args.aligned}/mosaic_low_frame.mrc", permissive=True) as m:
    img = np.asarray(m.data[args.z[0]:args.z[1]], dtype=np.float32).mean(0)
with mrcfile.mmap(f"{args.aligned}/mosaic_labels.mrc", permissive=True) as m:
    lab = np.asarray(m.data[args.z[0]:args.z[1]]).max(0)

img = img - gaussian_filter(img, 40)
lo, hi = np.percentile(img, [1, 99])
fig, axs = plt.subplots(1, 2, figsize=(15.4, 8.14), dpi=100)
for ax in axs:
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    ax.set_axis_off()
for v in np.unique(lab):
    if v > 0:
        axs[1].contour(lab == v, levels=[0.5], colors="#F47230", linewidths=1.2)
axs[0].set_title(f"Mosaic: medium-mag slab (z {args.z[0]}–{args.z[1]}) with high-mag tomograms pasted in", loc="left", fontsize=12)
import json, re  # noqa: E401
_t = json.load(open(f"{args.aligned}/transforms.json"))
_t = _t.get("tomograms", _t) if isinstance(_t, dict) else _t
_out = sorted(re.search(r"ts_(\d+)", k).group(1) for k, v in (_t.items() if isinstance(_t, dict) else [])
              if isinstance(v, dict) and v.get("reliability") == "unreliable" and re.search(r"ts_(\d+)", k))
_note = f" (unreliable {', '.join(_out)} left out)" if _out else ""
axs[1].set_title("Same, with pasted regions outlined" + _note, loc="left", fontsize=12)
fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.02)
fig.savefig(f"{args.aligned}/mosaic_preview.png")
print("wrote", f"{args.aligned}/mosaic_preview.png", "labels:", int((np.unique(lab) > 0).sum()))
