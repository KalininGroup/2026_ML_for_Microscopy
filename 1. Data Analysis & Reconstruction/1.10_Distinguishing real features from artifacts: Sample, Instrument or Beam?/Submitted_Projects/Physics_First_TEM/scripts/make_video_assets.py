"""Video assets: an animation of one simulated series per class (our own TEM-view digital-twin series, not the
challenge data, which may not be redistributed) and a still for the slides.

    python scripts/make_video_assets.py   (-> figures/series_animation.gif, .mp4, figures/series_still.png)

Top row: the raw frame (counts, contrast-stretched). Bottom row: the Poisson z-map of the difference to the previous
frame after undoing the logged stage move (Gaussian-smoothed, sigma 2 px, so structure stands out from shot noise).
Simulated with TEM-view (https://github.com/Advanced-EM/TEM-view, (c) 2026 Roberto dos Reis), pinned commit 54f8bba.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sib.features import extract  # noqa: E402

FIG = ROOT / "figures"
INK, INK2 = "#191919", "#666666"
SET = ROOT / "sim_data" / "v2"


def pick_beam_bio():
    rows = [json.loads(l) for f in SET.glob("manifest_w*.jsonl") for l in open(f)]
    rows = [r for r in rows if "error" not in r and r["specimen"] == "bio" and r["label"] == "beam"]
    return max(rows, key=lambda r: r["visibility"])["name"]


def load(name):
    man = {}
    for f in SET.glob("manifest_w*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("name") == name:
                man = r
    d = np.load(SET / "series" / f"{name}.npz")
    meta = {k: man[k] for k in ("specimen", "kV", "pixel_A", "frame_interval_s", "dose_rate", "counts_per_px")}
    meta["case"] = name
    f = d["frames"].astype(float)
    _, aux = extract(f, d["stage_nm"], meta, return_aux=True)
    from sib.registration import fshift
    sh = np.asarray(aux["shifts"])
    reg = [f[0]] + [fshift(f[k], *sh[k]) for k in range(1, 5)]
    m = int(np.ceil(np.abs(sh).max())) + 2  # common overlap of all frames with frame 0
    z, chi = [np.zeros_like(f[0])], [1.0]
    for k in range(1, 5):
        a, b = np.clip(reg[k], 0, None), np.clip(reg[0], 0, None)
        zz = (a - b) / np.sqrt(a + b + 1)
        zz[:m], zz[-m:], zz[:, :m], zz[:, -m:] = 0, 0, 0, 0
        chi.append(float(np.mean(zz[m:-m, m:-m] ** 2)))
        z.append(gaussian_filter(zz, 2) * 4 * np.sqrt(np.pi) / 2)  # sigma-2 smoothing, rescaled to ~unit noise
    disp = [gaussian_filter(x, 0.8) for x in f]
    return disp, z, chi


def main():
    series = [("sample", "s-01341", "only the logged stage moves"),
              ("instrument", "s-00807", "astigmatism step at frame 2"),
              ("beam", pick_beam_bio(), "radiolysis, grows with dose")]
    data = [load(n) for _, n, _ in series]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, ax = plt.subplots(2, 3, figsize=(9, 6.4), facecolor="white")
    ims = []
    chis = []
    for j, ((lab, name, desc), (f, z, chi)) in enumerate(zip(series, data)):
        lo, hi = np.percentile(f, [1, 99])
        ims.append((ax[0, j].imshow(f[0], cmap="gray", vmin=lo, vmax=hi),
                    ax[1, j].imshow(z[0], cmap="RdBu_r", vmin=-4, vmax=4)))
        chis.append(ax[1, j].text(0.03, 0.04, "", transform=ax[1, j].transAxes, fontsize=10, color=INK,
                                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.85)))
        ax[0, j].set_title(f"{lab}\n{desc}", fontsize=11, loc="left")
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    ax[0, 0].set_ylabel("frame (counts)", fontsize=10, color=INK2)
    ax[1, 0].set_ylabel("change vs frame 0\n(stage move undone, noise units)", fontsize=10, color=INK2)
    txt = fig.text(0.5, 0.035, "", ha="center", fontsize=12, color=INK)
    fig.text(0.99, 0.008, "Apoferritin in ice, 300 kV. Simulated with TEM-view (R. dos Reis); our digital-twin series.",
             ha="right", fontsize=7.5, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.08, wspace=0.05, hspace=0.08)

    def frame(k):
        for (im0, im1), (f, z, chi), t in zip(ims, data, chis):
            im0.set_data(f[k]); im1.set_data(z[k])
            t.set_text(f"chi2/px vs frame 0: {chi[k]:.2f}" if k else "reference frame")
        txt.set_text(f"frame {k}  ·  t = {2 * k} s" + ("" if k else "  (reference)"))
        return [x for p in ims for x in p] + [txt] + chis

    seq = [0, 1, 2, 3, 4, 4]
    anim = animation.FuncAnimation(fig, frame, frames=seq, interval=900, blit=False)
    anim.save(FIG / "series_animation.gif", writer=animation.PillowWriter(fps=1.1), dpi=90)
    anim.save(FIG / "series_animation.mp4", writer=animation.FFMpegWriter(fps=1.1, bitrate=1800), dpi=150)
    frame(4)
    fig.savefig(FIG / "series_still.png", dpi=150)
    print("series:", [n for _, n, _ in series])


if __name__ == "__main__":
    main()
