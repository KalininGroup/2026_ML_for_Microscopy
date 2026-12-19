"""Post hoc full-image diagnostics only; not detector input or parameter selection."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

root = Path(__file__).resolve().parent
out = root / "results" / "label_diagnosis"
out.mkdir(parents=True, exist_ok=True)
rows = []
patch_groups = {"blue": [], "green": [], "bright_peaks": []}
for image_id in ["1", "2", "3"]:
    image = np.array(Image.open(root / "data" / f"atomic_defects__WSe2__image__{image_id}.png"))/255
    palette = np.array(Image.open(root / "data" / f"atomic_defects__WSe2__label__{image_id}.png"))
    boxes = np.loadtxt(root / "data" / f"atomic_defects__WSe2__bbox__{image_id}.txt", ndmin=2)
    points = np.round(boxes[:, [2, 1]] * image.shape - 0.5).astype(int)
    contrast = image - gaussian_filter(image, 4)
    peaks = (image == maximum_filter(image, size=9)) & (image > np.quantile(image, .95))
    groups = {"all_boxes": points, "bright_peaks": np.argwhere(peaks)}
    for color, channel in [("blue", 2), ("green", 1)]:
        keep = palette[points[:, 0], points[:, 1], channel] == 255
        groups[color] = points[keep]
    for group_name, positions in groups.items():
        center_intensity = image[positions[:, 0], positions[:, 1]]
        center_contrast = contrast[positions[:, 0], positions[:, 1]]
        rows.append(dict(image_id=image_id, group=group_name, points=len(positions),
            median_intensity=float(np.median(center_intensity)),
            median_signed_contrast=float(np.median(center_contrast)),
            fraction_positive_contrast=float(np.mean(center_contrast > 0)),
            fraction_above_old_threshold=float(np.mean(center_contrast >= .22))))
        if group_name in patch_groups:
            for cy, cx in positions:
                if 12 <= cy < 1012 and 12 <= cx < 1012:
                    patch_groups[group_name].append(image[cy-12:cy+13, cx-12:cx+13])
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
for ax, group_name in zip(axes, patch_groups):
    patches = np.array(patch_groups[group_name])
    mean_patch = patches.mean(axis=0)
    ax.imshow(mean_patch, cmap="gray", vmin=.1, vmax=.8, extent=[-12.5, 12.5, 12.5, -12.5])
    ax.plot(0, 0, "+", color="red")
    display_name = {"blue": "Blue sites", "green": "Green sites", "bright_peaks": "Normal bright peaks"}[group_name]
    ax.set_title(f"{display_name} (n={len(patches)})")
fig.suptitle("Post hoc full-data diagnostic; palette subtype meanings unverified")
fig.tight_layout()
fig.savefig(out / "centered_patch_means.png", dpi=160)
plt.close(fig)
with (out / "intensity_profiles.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
