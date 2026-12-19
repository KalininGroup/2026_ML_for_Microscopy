"""Visualisation for microscopy: overlays, montages, measurement plots.

The goal is figures a microscopist can read without knowing the model:
the raw image, the predicted instances, and optionally the ground truth,
side by side.
"""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
from skimage import segmentation


def to_rgb(image):
    """Convert (H, W) grayscale or (H, W, 3) RGB to float RGB in [0, 1]."""
    x = np.asarray(image, dtype=np.float32)
    if x.ndim == 2:
        x = np.clip(x, 0.0, 1.0)
        return np.stack([x, x, x], axis=-1)
    if x.ndim == 3 and x.shape[-1] == 3:
        return np.clip(x, 0.0, 1.0)
    raise ValueError(f"expected (H,W) or (H,W,3), got {x.shape}")


def _label_colors(n, seed=0):
    """n visually distinct colours from golden-ratio-spaced hues."""
    rng = np.random.default_rng(seed)
    offset = float(rng.random())
    hues = (np.arange(n) * 0.61803398875 + offset) % 1.0
    return np.array([colorsys.hsv_to_rgb(h, 0.85, 1.0) for h in hues], dtype=np.float32)


def overlay_mask(image, mask, color=(1.0, 0.0, 0.0), alpha=0.4):
    """Tint a binary mask onto the image."""
    rgb = to_rgb(image)
    m = np.asarray(mask).astype(bool)
    out = rgb.copy()
    out[m] = (1.0 - alpha) * out[m] + alpha * np.asarray(color, dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def overlay_labels(image, labels, alpha=0.4, seed=0):
    """Tint every instance with its own colour."""
    rgb = to_rgb(image)
    labels = np.asarray(labels)
    n = int(labels.max())
    if n == 0:
        return rgb

    palette = np.vstack([np.zeros((1, 3), np.float32), _label_colors(n, seed)])
    mask = labels > 0
    out = rgb.copy()
    out[mask] = (1.0 - alpha) * out[mask] + alpha * palette[labels[mask]]
    return np.clip(out, 0.0, 1.0)


def overlay_contours(image, mask, color=(1.0, 0.0, 0.0)):
    """Draw object boundaries instead of filling them."""
    rgb = to_rgb(image)
    boundaries = segmentation.find_boundaries(np.asarray(mask).astype(bool), mode="outer")
    out = rgb.copy()
    out[boundaries] = np.asarray(color, dtype=np.float32)
    return out


def montage(images, cols=None, pad=4, fill=0.0):
    """Lay images out in a grid (useful for slice / sample galleries)."""
    panels = [to_rgb(im) for im in images]
    n = len(panels)
    height = max(p.shape[0] for p in panels)
    width = max(p.shape[1] for p in panels)
    cols = cols or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    canvas = np.full(
        (rows * height + (rows + 1) * pad, cols * width + (cols + 1) * pad, 3),
        fill,
        dtype=np.float32,
    )
    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        y = pad + r * (height + pad)
        x = pad + c * (width + pad)
        canvas[y:y + panel.shape[0], x:x + panel.shape[1]] = panel

    return canvas


def comparison(image, pred_labels, true_labels=None, alpha=0.4, seed=0):
    """Raw image | prediction | ground truth, horizontally concatenated."""
    panels = [to_rgb(image), overlay_labels(image, pred_labels, alpha, seed)]
    if true_labels is not None:
        panels.append(overlay_labels(image, true_labels, alpha, seed))
    return np.concatenate(panels, axis=1)


def save_image(path, image):
    """Save a float RGB image (matplotlib handles PNG/JPEG/TIFF)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0))


def plot_area_hist(areas, path, bins=30):
    """Histogram of object areas — the first quantitative sanity check."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    areas = np.asarray(areas, dtype=float)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(areas, bins=bins)
    ax.set_xlabel("area (px)")
    ax.set_ylabel("count")
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    from skimage.draw import disk

    rng = np.random.default_rng(0)
    image = np.clip(rng.normal(0.15, 0.05, (256, 256)), 0.0, 1.0).astype(np.float32)
    labels = np.zeros((256, 256), dtype=np.int32)
    for index, (cy, cx, radius) in enumerate([(80, 90, 14), (170, 160, 10)], start=1):
        rr, cc = disk((cy, cx), radius, shape=labels.shape)
        image[rr, cc] = 0.9
        labels[rr, cc] = index

    out = Path("outputs/figures")
    save_image(out / "viz_smoke.png", comparison(image, labels, labels))
    plot_area_hist([615, 314], out / "viz_area_hist.png")
    print("wrote", out)