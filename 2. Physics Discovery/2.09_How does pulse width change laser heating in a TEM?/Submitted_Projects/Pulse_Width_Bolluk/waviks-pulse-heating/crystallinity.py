"""Measure the film's stage in every frame of the two supplementary movies.

For each frame:
  cryst_frac  fraction of 3.8 nm tiles whose local FFT shows a lattice spot well above the ring average
              at the same spatial frequency (spot / ring-mean ratio). Bands: WSe2/MoSe2 in-plane d100
              (0.24-0.34 nm) and, on graphene, the vertical-layer fringes (0.55-0.90 nm). The threshold is the
              99th percentile of all tiles in the frames below 6 mW, where the paper reports no change, so the
              amorphous film scores about 1 % by construction.
  eta         Otsu bimodality of the frame smoothed at 0.5 nm (between-class / total variance). A continuous
              film gives about 0.6; separated islands and bare substrate push it up. Used as a dewetting flag.
The per-frame table is written to data/crystallinity_per_frame.csv so the model runs without the movies.

    python crystallinity.py --s1 path/to/nn1c00571_si_002.mp4 --s2 path/to/nn1c00571_si_003.mp4
Needs ffmpeg and scikit-image only for this step.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
SCALE = {"S1": 0.0298, "S2": 0.0592}          # nm/px from the scale bars (movie_frames.py)
TILE = {"S1": 128, "S2": 64}                   # 3.8 nm tiles in both movies
BANDS = {"S1": [(0.24, 0.34), (0.55, 0.90)], "S2": [(0.24, 0.34)]}
ROI = (slice(70, 600), slice(20, 660))         # skips the power label (top right) and scale bar (bottom left)
BASELINE_BELOW_mW = 6.0                        # paper: first nanocrystals appear from 6 mW


def spot_scores(img, movie):
    T = TILE[movie]; st = T // 2; w = np.outer(np.hanning(T), np.hanning(T))
    f = np.fft.fftfreq(T, d=SCALE[movie]); FX, FY = np.meshgrid(f, f); R = np.hypot(FX, FY)
    rb = np.round(R / (f[1] - f[0])).astype(int)
    band = np.zeros_like(R, bool)
    for dmin, dmax in BANDS[movie]:
        band |= (R >= 1 / dmax) & (R <= 1 / dmin)
    a = img[ROI]; out = []
    for y in range(0, a.shape[0] - T + 1, st):
        for x in range(0, a.shape[1] - T + 1, st):
            t = a[y:y + T, x:x + T]; t = (t - t.mean()) * w
            P = np.abs(np.fft.fft2(t)) ** 2
            P = np.fft.ifftshift(ndi.uniform_filter(np.fft.fftshift(P), 3, mode="wrap"))
            ring = ndi.mean(P, rb, index=np.arange(rb.max() + 1))
            out.append((P / ring[rb])[band].max())
    return np.array(out)


def otsu_eta(img, movie):
    from skimage.filters import threshold_otsu
    sm = ndi.gaussian_filter(img[ROI], 0.5 / SCALE[movie])
    hi = sm > threshold_otsu(sm); w1 = hi.mean()
    return w1 * (1 - w1) * (sm[hi].mean() - sm[~hi].mean()) ** 2 / sm.var()


def analyse(paths):
    fmap = pd.read_csv(HERE / "data" / "movie-frame-pulse-map.csv")
    rows = []
    for movie, mp4 in paths.items():
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vsync", "0", f"{tmp}/f%03d.png"], check=True)
            files = sorted(Path(tmp).glob("f*.png"))
            imgs = [np.asarray(Image.open(p).convert("L"), float) for p in files]
        m = fmap[fmap.movie_id == movie].set_index("frame_index_0_based")
        scores = [spot_scores(im, movie) for im in imgs]
        base = [s for i, s in enumerate(scores) if m.loc[i, "power_label_mW"] < BASELINE_BELOW_mW]
        thr = np.percentile(np.concatenate(base), 99)
        for i, (im, s) in enumerate(zip(imgs, scores)):
            rows.append(dict(movie=movie, frame=i, power_mW=m.loc[i, "power_label_mW"], cryst_frac=(s > thr).mean(),
                             spot_median=np.median(s), eta=otsu_eta(im, movie), threshold=thr))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "data" / "crystallinity_per_frame.csv", index=False)
    return out


def stage_table(per_frame=None):
    """Per power step: mean crystalline fraction, baseline-corrected and normalised, and a dewetting flag."""
    d = per_frame if per_frame is not None else pd.read_csv(HERE / "data" / "crystallinity_per_frame.csv")
    rows = []
    for movie, x in d.groupby("movie"):
        base = x[x.power_mW < BASELINE_BELOW_mW]
        eta_thr = base.eta.mean() + 4 * base.eta.std()
        g = x.groupby("power_mW").agg(cryst=("cryst_frac", "mean"), cryst_sd=("cryst_frac", "std"), eta=("eta", "mean")).reset_index()
        g["cryst_corr"] = ((g.cryst - base.cryst_frac.mean()) / (1 - base.cryst_frac.mean())).clip(lower=0)
        g["dewetted"] = g.eta > eta_thr
        first_dw = g.loc[g.dewetted & (g.power_mW >= BASELINE_BELOW_mW), "power_mW"].min()
        pre = g[g.power_mW < (first_dw if np.isfinite(first_dw) else 1e9)]
        plateau = pre.cryst_corr.rolling(3, center=True, min_periods=1).mean().max()
        g["cryst_norm"] = (g.cryst_corr / plateau).clip(upper=1.0)
        # the lattice signal falls once the film breaks up, before the bimodality flag trips
        peak_p = pre.loc[pre.cryst_corr.rolling(3, center=True, min_periods=1).mean().idxmax(), "power_mW"]
        g["movie"], g["eta_threshold"], g["dewet_flag_from_mW"], g["plateau_raw"], g["cryst_peak_mW"] = movie, eta_thr, first_dw, plateau, peak_p
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", required=True); ap.add_argument("--s2", required=True)
    a = ap.parse_args()
    analyse({"S1": a.s1, "S2": a.s2})
    print(stage_table().round(3).to_string(index=False))
