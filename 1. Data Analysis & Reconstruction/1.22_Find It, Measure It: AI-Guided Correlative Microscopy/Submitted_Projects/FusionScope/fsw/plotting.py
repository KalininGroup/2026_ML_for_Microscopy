"""Small plotting helpers (matplotlib, Agg)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def show(ax, img, title="", cmap="gray", pct=(1, 99), extent=None, cbar=False, label=None, vmin=None, vmax=None):
    a = np.asarray(img, float)
    fin = np.isfinite(a)
    if vmin is None or vmax is None:
        lo, hi = np.percentile(a[fin], pct) if fin.any() else (0, 1)
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        if label:
            cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    return im


def scalebar(ax, px_um, length_um, color="w", loc=(0.05, 0.05), shape=None):
    if shape is None:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        W = abs(x1 - x0)
        H = abs(y1 - y0)
    else:
        H, W = shape
    L = length_um / px_um
    x = loc[0] * W
    y = (1 - loc[1]) * H
    ax.plot([x, x + L], [y, y], color=color, lw=3)
    ax.text(x + L / 2, y - 0.02 * H, f"{length_um:g} µm", color=color, ha="center", va="bottom", fontsize=8)


def save(fig, path, dpi=110):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return super().default(o)


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        clean = json.loads(json.dumps(obj, cls=NpEncoder), parse_constant=lambda _: None)
        json.dump(clean, f, indent=2, allow_nan=False)
