"""Frames at 9.2 mW from Movies S1 (graphene) and S2 (MoSe2): scale, labelled region, spacing.

Cached frames are in data/frames/. To extract them again from the movies
(CC BY-NC 4.0, Liu et al., ACS Nano 2021; figshare files 27830016 and 27830019):

    python movie_frames.py --movie-s1 nn1c00571_si_002.mp4 --movie-s2 nn1c00571_si_003.mp4
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "data" / "frames"
FRAMES_9P2 = range(76, 81)                   # zero-based frames at 9.2 mW in both movies (frame map)
BAR_NM = {"S1": 5.0, "S2": 10.0}             # scale-bar labels burned into each movie


def extract(movie: Path, tag: str, frames=FRAMES_9P2):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found; use the cached frames in data/frames/")
    FRAMES.mkdir(parents=True, exist_ok=True)
    for i in frames:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(movie), "-vf", f"select=eq(n\\,{i}),format=gray",
                        "-frames:v", "1", str(FRAMES / f"{tag}_frame{i:03d}.png")], check=True)


def load(tag, i=78):
    return np.asarray(Image.open(FRAMES / f"{tag}_frame{i:03d}.png").convert("L"), float)


def bar_length_px(img):
    """Longest run of near-white pixels in the bottom-left corner (the scale bar)."""
    H, W = img.shape; sub = img[int(.85 * H):, :int(.4 * W)] > 235; best = 0
    for row in sub:
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(int), [0]])))
        if len(edges):
            best = max(best, int(np.max(edges[1::2] - edges[0::2])))
    return best


def nm_per_px(tag):
    return BAR_NM[tag] / np.median([bar_length_px(load(tag, i)) for i in FRAMES_9P2])


def _power(c):
    n = c.shape[0]; w = np.outer(np.hanning(n), np.hanning(n))
    return np.abs(np.fft.fftshift(np.fft.fft2((c - c.mean()) * w))) ** 2


def find_layer_fringes(img, scale, d_lo=0.55, d_hi=0.9, win=64, step=8, margin=40):
    """Scan 64 px windows for the strongest periodicity between d_lo and d_hi nm."""
    ky, kx = np.indices((win, win)) - win // 2; kr = np.hypot(kx, ky)
    d = np.where(kr > 0, win / np.maximum(kr, 1e-9) * scale, 99); band = (d > d_lo) & (d < d_hi)
    best = (0, 0, 0)
    for y in range(margin, img.shape[0] - win - margin, step):
        for x in range(margin, img.shape[1] - win - margin, step):
            P = _power(img[y:y + win, x:x + win]); s = P[band].max() / P[kr > 3].mean()
            if s > best[0]:
                best = (s, y + win // 2, x + win // 2)
    return best[1], best[2]


def fringe_spacing(img, scale, cy, cx, W=96, d_lo=0.55, d_hi=0.9, half_len=40, half_width=7):
    """Spacing from the local FFT peak (sub-pixel centroid) and from a line profile across the fringes."""
    c = img[cy - W // 2:cy + W // 2, cx - W // 2:cx + W // 2]; P = _power(c)
    ky, kx = np.indices(P.shape) - W // 2; kr = np.hypot(kx, ky)
    d = np.where(kr > 0, W / np.maximum(kr, 1e-9) * scale, 99)
    iy, ix = np.unravel_index(np.where((d > d_lo) & (d < d_hi), P, 0).argmax(), P.shape)
    sl = (slice(iy - 1, iy + 2), slice(ix - 1, ix + 2)); w = P[sl]
    kyc, kxc = (ky[sl] * w).sum() / w.sum(), (kx[sl] * w).sum() / w.sum()
    d_fft = W / np.hypot(kyc, kxc) * scale; ang = np.arctan2(kyc, kxc)
    u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]]); s = np.arange(-half_len, half_len + 1)
    prof = np.mean([ndi.map_coordinates(img, [cy + s * u[1] + t * v[1], cx + s * u[0] + t * v[0]], order=1)
                    for t in range(-half_width, half_width + 1)], axis=0)
    sm = ndi.gaussian_filter1d(prof, 1.5)
    mins = [i for i in range(1, len(sm) - 1) if sm[i] < sm[i - 1] and sm[i] < sm[i + 1] and sm[i] < sm.mean()]
    pos = s[mins] * scale
    return dict(d_fft_nm=float(d_fft), angle_rad=float(ang), profile_nm=s * scale, profile=prof,
                minima_nm=pos, spacings_nm=np.diff(pos), line=(u, v, half_len, half_width))


def lattice_fft(img, scale, y0=150, x0=250, n=384, k_min=20):
    """Strongest lattice spots in a central region (avoids the bright label and dark particles)."""
    P = _power(img[y0:y0 + n, x0:x0 + n]); ky, kx = np.indices(P.shape) - n // 2; kr = np.hypot(kx, ky)
    Pm = np.where((kr > k_min) & (kr < n // 2 - 30), P, 0)
    iy, ix = np.unravel_index(Pm.argmax(), P.shape)
    sl = (slice(iy - 1, iy + 2), slice(ix - 1, ix + 2)); w = P[sl]
    kyc, kxc = (ky[sl] * w).sum() / w.sum(), (kx[sl] * w).sum() / w.sum()
    return dict(P=P, n=n, box=(x0, y0, n), d_nm=float(n / np.hypot(kyc, kxc) * scale),
                angle_deg=float(np.degrees(np.arctan2(kyc, kxc))), k=(kyc, kxc))


def analyse():
    out = {}
    s1, sc1 = load("S1"), nm_per_px("S1")
    cy, cx = find_layer_fringes(s1, sc1)
    out["S1"] = dict(img=s1, scale=sc1, centre=(cy, cx), **fringe_spacing(s1, sc1, cy, cx))
    s2, sc2 = load("S2"), nm_per_px("S2")
    out["S2"] = dict(img=s2, scale=sc2, **lattice_fft(s2, sc2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--movie-s1", type=Path); ap.add_argument("--movie-s2", type=Path)
    a = ap.parse_args()
    if a.movie_s1: extract(a.movie_s1, "S1")
    if a.movie_s2: extract(a.movie_s2, "S2")
    r = analyse()
    print(f"S1 graphene: {r['S1']['scale']:.4f} nm/px; layer fringes at (x, y) = {r['S1']['centre'][::-1]}: "
          f"FFT {r['S1']['d_fft_nm']:.2f} nm, line-profile spacings {np.round(r['S1']['spacings_nm'], 2)} nm")
    print(f"S2 MoSe2: {r['S2']['scale']:.4f} nm/px; strongest lattice spot d = {r['S2']['d_nm']:.3f} nm")
