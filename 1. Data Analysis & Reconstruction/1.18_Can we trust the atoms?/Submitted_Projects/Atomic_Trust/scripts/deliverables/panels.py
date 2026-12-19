"""Panels for the deck and the write-up.

* illustration: a small synthetic lattice (clean, noisy, smoothed) with the starter detector's output. It is an
  explanatory drawing made here, not a result of the pipeline, and is labelled as such.
* hero: a real ParticleLocSeg experimental image when data/prepared/experimental exists, else the illustration.
* *_body: the method figures without their own title, for slides that already have one.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NAVY = "#0B1F3A"
MUTED = "#5B6B7F"
REF, DET, BAD = "#3BC9DB", "#FFD43B", "#FF6B6B"

for f in ("/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "axes.titleweight": "semibold",
                     "axes.titlesize": 13, "axes.titlecolor": NAVY})


def _lattice(n=90, a=9.0, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    ref, img = [], np.zeros((n, n))
    for i in range(1, int(n / a)):
        for j in range(1, int(n / a)):
            x, y = j * a + 0.6 * (i % 2), i * a
            amp = 0.35 if (i, j) in {(3, 4), (6, 7), (8, 3)} else 1.0  # three weak columns
            ref.append((x, y))
            img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2))
    return img, np.array(ref), rng


def illustration(out: Path) -> Path:
    from atoms_challenge.baseline import predict
    from atoms_challenge.metrics import localization_metrics
    clean, ref, rng = _lattice()
    noisy = clean + rng.normal(0, 0.32, clean.shape)
    panels = [("Clean scene (reference)", clean, 0.0), ("Noisy raw image", noisy, 0.0),
              ("After Gaussian smoothing", noisy, 2.0)]
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.5), dpi=200)
    for ax, (title, img, sigma) in zip(axs, panels):
        xy = predict(img, sigma, 4, 0.25)["xy"]
        m = localization_metrics(xy, ref, 2.0)
        ax.imshow(img if sigma == 0 else __import__("scipy.ndimage").ndimage.gaussian_filter(img, sigma),
                  cmap="gray")
        ax.scatter(ref[:, 0], ref[:, 1], s=70, facecolors="none", edgecolors=REF, linewidths=1.3)
        if len(xy):
            ax.scatter(xy[:, 0], xy[:, 1], s=12, c=DET, marker="+", linewidths=1.2)
        d = np.hypot(*(ref[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)).min(1) if len(xy) else np.full(len(ref), 9e9)
        lost = ref[d > 2.0]
        ax.scatter(lost[:, 0], lost[:, 1], s=150, facecolors="none", edgecolors=BAD, linewidths=2.2)
        ax.set_title(title)
        ax.text(0.02, 0.02, f"F1 {m['f1']:.2f}   matched error {m['mean_error_px'] or 0:.2f} px",
                transform=ax.transAxes, color="white", fontsize=10,
                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=3))
        ax.set_axis_off()
    fig.text(0.5, 0.015, "Illustration on a toy lattice (not a result): cyan circles = reference columns, "
             "yellow + = starter detector, red = missed column. Three columns are weak on purpose.", ha="center", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def hero(out: Path, data: Path) -> tuple[Path, str]:
    d = data / "prepared" / "experimental"
    if (d / "manifest.csv").exists():
        from atoms_challenge.data import read_manifest, read_sample
        rows = read_manifest(d)
        img, xy = read_sample(d, rows[0])
        fig = plt.figure(figsize=(6, 6), dpi=220)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, cmap="gray")
        ax.scatter(xy[:, 0], xy[:, 1], s=18, facecolors="none", edgecolors=REF, linewidths=0.8)
        ax.set_axis_off()
        fig.savefig(out)
        plt.close(fig)
        return out, "Experimental STEM image (ParticleLocSeg) with its reference columns"
    from scipy.ndimage import gaussian_filter
    from atoms_challenge.baseline import predict
    clean, ref, rng = _lattice()
    noisy = clean + rng.normal(0, 0.32, clean.shape)
    n = noisy.shape[1]
    half = n // 2
    smooth = gaussian_filter(noisy, 2.0)
    show = np.concatenate([(noisy - noisy.mean()) / noisy.std(), (smooth - smooth.mean()) / smooth.std()], axis=1)
    show = np.concatenate([show[:, :half], show[:, n + half:]], axis=1)
    fig = plt.figure(figsize=(6, 6), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(show, cmap="gray", vmin=-2, vmax=3)
    for img, sigma, side in ((noisy, 0.0, 0), (noisy, 2.0, 1)):
        xy = predict(img, sigma, 4, 0.25)["xy"]
        keep = (ref[:, 0] < half) if side == 0 else (ref[:, 0] >= half)
        r = ref[keep]
        d = np.hypot(*(r[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)).min(1) if len(xy) else np.full(len(r), 9e9)
        ax.scatter(r[:, 0], r[:, 1], s=150, facecolors="none", edgecolors=REF, linewidths=1.3)
        lost = r[d > 2.0]
        ax.scatter(lost[:, 0], lost[:, 1], s=260, facecolors="none", edgecolors=BAD, linewidths=2.6)
    ax.axvline(half - 0.5, color="white", lw=2)
    for x, t in ((half * 0.5, "raw"), (half * 1.5, "smoothed")):
        ax.text(x, 3, t, color="white", ha="center", va="top", fontsize=15, fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=3))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_axis_off()
    fig.savefig(out)
    plt.close(fig)
    return out, "Toy lattice, raw | smoothed: cyan = reference, red = missed (illustration)"


def body(src: Path, out: Path, top_frac: float) -> Path:
    im = Image.open(src).convert("RGB")
    w, h = im.size
    im.crop((0, int(h * top_frac), w, h)).save(out)
    return out


def build(out_dir: Path, method_figs: dict[str, Path], data: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, cap = hero(out_dir / "hero.png", data)
    return {"illustration": illustration(out_dir / "enhancement_illustration.png"), "hero": h, "hero_caption": cap,
            "pipeline_body": body(method_figs["trust118_pipeline"], out_dir / "pipeline_body.png", 165 / 880),
            "trust_body": body(method_figs["trust118_trust_layer"], out_dir / "trust_body.png", 140 / 880),
            "pipeline": method_figs["trust118_pipeline"], "trust": method_figs["trust118_trust_layer"]}


# ------------------------------------------------------------------ result panels (from the run's tables)
NAMES = {"raw": "raw", "gauss": "Gaussian", "median": "median", "tv": "total variation", "wavelet": "wavelet",
         "nlm": "non-local means", "bm3d": "BM3D", "unet_n2v": "Noise2Void U-Net", "unet_sbd": "supervised U-Net"}
C_GREEN, C_RED, C_ORANGE, C_BLUE, C_GREY = "#2F9E44", "#E03131", "#F08C00", "#1F7AE0", "#ADB5BD"


def _clean(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#C9D3DF")
    ax.tick_params(colors=MUTED, length=3)


def attribution(N, out: Path) -> Path | None:
    rows = N.get("attribution_pct")
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: r["rescued"] - r["destroyed"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=220)
    ax.barh(y + 0.2, [r["rescued"] for r in rows], 0.38, color=C_GREEN, label="rescued (missed on raw, found after)")
    ax.barh(y - 0.2, [-r["destroyed"] for r in rows], 0.38, color=C_RED, label="destroyed (found on raw, lost after)")
    for i, r in enumerate(rows):
        if r["invented"] >= 1:
            ax.text(r["rescued"] + 0.25, i + 0.2, f"+{r['invented']:.1f} % invented", va="center", fontsize=8.5,
                    color=C_ORANGE, fontweight="bold")
    ax.axvline(0, color=NAVY, lw=0.8)
    ax.set_yticks(y, [NAMES[r["method"]] for r in rows])
    ax.set_xlabel("percent of reference columns (detector v1)", color=MUTED)
    ax.set_xlim(-8, 10)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=8.5, frameon=False)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def crlb(N, out: Path) -> Path | None:
    rows = N.get("crlb")
    if not rows:
        return None
    import pandas as pd
    df = pd.DataFrame(rows)
    order = [("raw", C_GREY), ("bm3d", "#868E96"), ("gauss", C_ORANGE), ("unet_n2v", "#74C0FC"),
             ("unet_sbd", C_BLUE)]
    levels = sorted(df.level.unique())
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=220)
    w = 0.16
    for k, (m, c) in enumerate(order):
        sub = df[df.method == m].set_index("level").reindex(levels)
        ax.bar(np.arange(len(levels)) + (k - 2) * w, sub.sd_over_crlb, w * 0.92, color=c, label=NAMES[m])
    ax.axhline(1, color=NAVY, lw=1.2, ls="--")
    ax.text(-0.45, 1.08, "Cramér-Rao bound", color=NAVY, fontsize=9, ha="left",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xticks(range(len(levels)), [f"noise level {int(v)}" for v in levels])
    ax.set_ylabel("position spread / bound", color=MUTED)
    ax.legend(fontsize=8.5, frameon=False, ncol=3, loc="upper right")
    ax.set_ylim(0, 3.9)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def transfer(N, out: Path) -> Path | None:
    rows = [r for r in N.get("exp_tracks") or [] if r["f1_05"] is not None]
    if not rows:
        return None
    lab = {("raw", "v1"): "raw + v1", ("unet_sbd", "v1"): "supervised U-Net + v1", ("gauss", "v1"): "Gaussian + v1",
           ("raw", "plseg"): "ParticleLocSeg (raw)", ("raw", "heat"): "heatmap U-Nets (raw)"}
    names = [lab.get((r["method"], r["detector"]), f"{r['method']} + {r['detector']}") for r in rows]
    cols = [C_GREY, C_BLUE, C_ORANGE, "#6741D9", "#9775FA"][:len(rows)]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.9), dpi=220, sharey=True)
    for ax, key, title, lim in ((axs[0], "f1", "F1 at 2 px (official)", (0.85, 1.0)),
                                (axs[1], "f1_05", "F1 at 0.5 px (strict)", (0.5, 1.0))):
        v = [r[key] for r in rows]
        ax.barh(range(len(rows)), v, color=cols)
        for i, x in enumerate(v):
            ax.text(x + (lim[1] - lim[0]) * 0.01, i, f"{x:.3f}", va="center", fontsize=9, color=NAVY)
        ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.12)
        ax.set_title(title, fontsize=11)
        _clean(ax)
    axs[0].set_yticks(range(len(rows)), names)
    axs[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def results_panels(N, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = {"attribution": attribution(N, out_dir / "attribution.png"), "crlb": crlb(N, out_dir / "crlb.png"),
         "transfer": transfer(N, out_dir / "transfer.png")}
    return {k: v for k, v in p.items() if v is not None}
