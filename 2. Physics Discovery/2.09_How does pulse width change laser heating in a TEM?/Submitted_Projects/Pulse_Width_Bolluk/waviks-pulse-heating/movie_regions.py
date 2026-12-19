"""One labelled region per movie at 9.2 mW (report Fig. 4).

    python movie_regions.py                          # figure and numbers from the cached frames and table
    python movie_regions.py --movies S1.mp4 S2.mp4   # re-measure every frame of movie S2 first (needs opencv)

S1 (graphene): spacing of the upright layers, from a line profile averaged over frames 76-80.
S2 (MoSe2): strength of 0.25 nm lattice fringes turned about 12 degrees away from the substrate lattice, frame by frame.
            Such fringes cannot come from the MoSe2 substrate, whose own fringes are present before any laser power.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent
FR, OUT = ROOT / "data" / "frames", ROOT / "outputs"
NM1, NM2 = 5 / 168.5, 10 / 169.0                     # nm per pixel from the scale bars in the movies
BOX1, BOX2 = (478, 204, 110, 92), (282, 274, 56, 56)  # x, y, width, height (px)
LINE1 = (538, 248, 117.0)                            # centre x, y (px) and angle (deg) of the S1 profile
SUB_ANGLE, DOM_ANGLE = 108.4, 98.8                   # nearest substrate fringe direction; search direction (+-5 deg)
TABLE = OUT / "s2_domain_strength.csv"


def frames(movie):
    return [np.asarray(Image.open(FR / f"{movie}_frame{i:03d}.png").convert("L"), float) for i in range(76, 81)]


def line_profile(im, L=120, W=30):
    cx, cy, ang = LINE1; a = np.deg2rad(ang)
    s, w = np.arange(-L / 2, L / 2, 0.5), np.arange(-W / 2, W / 2 + 0.5)
    z = map_coordinates(im, [cy + s[:, None] * np.sin(a) + w * np.cos(a), cx + s[:, None] * np.cos(a) - w * np.sin(a)], order=1).mean(1)
    return s * NM1, gaussian_filter1d(z, 2)


def layer_spacing():
    fr = frames("S1"); s, z = line_profile(np.mean(fr, 0)); k = find_peaks(z, prominence=6)[0][-4:]
    single = []
    for im in fr:
        _, zi = line_profile(im); ki = find_peaks(zi, prominence=6)[0]
        single.append(np.mean(np.diff(s[[ki[np.argmin(abs(ki - j))] for j in k]])))
    return s, z, k, np.diff(s[k]), single


def spectrum(im, box, N=256):
    x, y, n, _ = box; w = np.hanning(n); z = im[y:y + n, x:x + n]
    P = np.abs(np.fft.fft2((z - z.mean()) * np.outer(w, w), (N, N))) ** 2
    f = np.fft.fftfreq(N, NM2); X, Y = np.meshgrid(f, f)
    return P, np.hypot(X, Y), np.degrees(np.arctan2(Y, X)) % 180


def fringe(im, box=BOX2, angle=DOM_ANGLE, tol=5.0):
    """Strongest 0.245-0.275 nm fringe within tol of angle: (strength over median background, spacing nm, angle deg)."""
    P, r, a = spectrum(im, box); ring = (r > 1 / .32) & (r < 1 / .24)
    m = (r > 1 / .275) & (r < 1 / .245) & (np.abs((a - angle + 90) % 180 - 90) < tol); j = np.argmax(np.where(m, P, 0))
    return P.flat[j] / np.median(P[ring]), 1 / r.flat[j], a.flat[j]


def measure(path_s2):
    import cv2
    cap, im = cv2.VideoCapture(str(path_s2)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        im.append(f[..., 1].astype(float))
    m = pd.read_csv(ROOT / "data" / "movie-frame-pulse-map.csv"); pw = m[m.movie_id == "S2"].set_index("frame_index_0_based").power_label_mW
    d = pd.DataFrame([dict(frame=i, power_mW=pw[i], strength=v[0], spacing_nm=v[1], angle_deg=v[2]) for i, v in ((i, fringe(f)) for i, f in enumerate(im))])
    null = [fringe(im[0], (x, y, 56, 56))[0] for x in range(0, 620, 28) for y in range(50, 540, 28)]
    d["zero_mW_max_any_box"] = max(null); d["zero_mW_boxes"] = len(null)
    d.to_csv(TABLE, index=False)


def figure(path, ranges=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(TABLE); s, z, k, gaps, single = layer_spacing(); f1, f2 = frames("S1"), frames("S2")
    OR, BL, GR = "#d9822b", "#1b6ca8", "#6B6B6B"
    fig = plt.figure(figsize=(7.2, 1.95)); h_ = 1.60 / 1.95                      # three square pictures and one plot, equal heights
    ax = [fig.add_axes([x0, 0.0, 1.60 / 7.2, h_]) for x0 in (0.0, 0.243, 0.486)] + [fig.add_axes([0.765, 0.21, 0.235, h_ - 0.21])]
    for a, im, bx, lab, ttl, ha in ((ax[0], f1[2], BOX1, "upright layers", "Movie S1, graphene", "center"), (ax[2], f2[2], BOX2, "rotated domain", "Movie S2, MoSe₂", "center")):
        x, y, w, h = bx; a.imshow(im, cmap="gray"); a.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#FFD400", lw=1.4))
        a.text(min(x + w / 2, 515), y + h + 14, lab, ha=ha, va="top", fontsize=7, bbox=dict(fc="#FFD400", ec="none", pad=1.2)); a.set_title("    " + ttl, loc="left", fontsize=8)
    x, y, w, h = BOX1; p = 10; m = np.mean(f1, 0)
    ax[1].imshow(m, cmap="gray", vmin=np.percentile(m, 1), vmax=np.percentile(m, 99), interpolation="bicubic"); ax[1].set(xlim=(x - p, x + w + p), ylim=(y + h + 19, y - 19))
    cx, cy, ang = LINE1; a_ = np.deg2rad(ang)
    ax[1].plot(cx + s[k] / NM1 * np.cos(a_), cy + s[k] / NM1 * np.sin(a_), "-o", color=OR, lw=1, ms=3.5)
    ax[1].text(0.97, 0.04, f"{gaps.mean():.2f} nm spacing", transform=ax[1].transAxes, ha="right", va="bottom", fontsize=7, bbox=dict(fc="white", ec="none", pad=1.2)); ax[1].set_title("    Layers, enlarged", loc="left", fontsize=8)
    for a in ax[:3]:
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    g = d[d.power_mW > 0].groupby("power_mW").strength.median(); top = g.max() * 1.22
    a = ax[3]; a.axvspan(9.0, 9.4, color="#FFE36E", lw=0); a.plot(g.index, g.values, "-o", color=BL, lw=1.2, ms=3)
    a.axhline(d.zero_mW_max_any_box.iloc[0], color=GR, lw=0.8, ls="--"); a.text(0.3, d.zero_mW_max_any_box.iloc[0] + top * .02, "max at 0 mW", fontsize=6.5, color=GR)
    a.text(9.6, top * 0.97, "9.2 mW", fontsize=7, va="top"); a.set(xlim=(0, 16), ylim=(0, top)); a.set_xlabel("laser power (mW)", fontsize=8); a.set_title("Rotated-fringe strength", loc="left", fontsize=8)
    a.tick_params(labelsize=7); a.spines[["top", "right"]].set_visible(False)
    for a, l in zip(ax, "abcd"):
        b_ = a.get_position(); fig.text(b_.x0 - (0.035 if l == "d" else 0), 1.0, l, fontweight="bold", fontsize=9, va="top")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def main(movies=None):
    if movies:
        measure(movies[1])
    _, _, _, gaps, single = layer_spacing(); d = pd.read_csv(TABLE).set_index("frame"); q = d.loc[76:80]
    r = dict(S1_gaps_nm=np.round(gaps, 2).tolist(), S1_mean_nm=round(gaps.mean(), 2), S1_single_frames_nm=[round(min(single), 2), round(max(single), 2)],
             S2_spacing_nm=round(q.spacing_nm.median(), 2), S2_rotation_deg=round(SUB_ANGLE - q.angle_deg.median(), 0),
             S2_strength_9p2mW=[round(q.strength.min()), round(q.strength.max())], S2_strength_0mW_same_box=round(d.strength.iloc[0]),
             S2_max_0mW_any_box=round(d.zero_mW_max_any_box.iloc[0]), S2_boxes=int(d.zero_mW_boxes.iloc[0]))
    pd.Series(r).to_csv(OUT / "movie_regions.csv", header=["value"]); print(pd.Series(r).to_string())
    figure(OUT / "rep_fig4_movies.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--movies", nargs=2, metavar=("S1", "S2")); main(ap.parse_args().movies)
