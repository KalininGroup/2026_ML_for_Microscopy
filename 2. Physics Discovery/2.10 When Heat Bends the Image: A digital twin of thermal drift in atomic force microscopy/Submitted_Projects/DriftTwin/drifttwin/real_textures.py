"""Reference strips on measured AFM data: seven pairs of consecutive frames from the unDrift paper's
supporting information (Dickbreder et al. 2023, Beilstein J. Nanotechnol. 14:101, files S2, S4, S5):
six calcite (10.4)-water pairs (dynamic AFM, Bruker Nanoscope V, 15 nm, 512 px) and one CaF2(111) UHV
pair (Omicron Matrix, 7 nm, 500 px). Atomic-resolution, lattice-periodic textures: the hard case.

The data are not redistributed. Download 2190-4286-14-101-S2.zip, -S4.zip and -S5.zip from the journal,
unzip them into one folder, and run
    python -m drifttwin.real_textures <folder>
(needs `pip install gwyfile`; files are found by name anywhere below <folder> and checked by sha256).

What it asks, with the same strip machinery as strips.py (row-centred SSD, uniqueness margin, lock range):
 1. uniqueness and lock range of every 8-row strip of frame 1: on an atomic lattice the nearest repeat is
    one lattice spacing, so a match can never prove absolute return beyond half a spacing;
 2. frame 2 strips registered against frame 1 with a +-32 px search: do the strips agree on one drift?
 3. imposed shifts: frame-2 strips translated by known sub-pixel amounts (uniform +-1.5 px); recovered
    increment vs truth, for strips that pass the uniqueness check and for random strips.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

ROWS = 8
PAIRS = [  # (name, frame 1, frame 2, sha256 prefix 1, sha256 prefix 2)
    ("S2 calcite fig2", "04140920.001.gwy", "04140920.002.gwy", "10d9410cdf2d", "d1fcefb51dc0"),
    ("S4 calcite fig4ef", "04141104.003.gwy", "04141105.001.gwy", "afeb51810f16", "cf788ec27307"),
    ("S4 calcite fig4jk", "04051044.001.gwy", "04051044.002.gwy", "cc29c9089f20", "3af27d04a9e7"),
    ("S4 CaF2 fig4ab", "20220721-111033_CaF2 H2O--2_4.Z_mtrx.gwy", "20220721-111033_CaF2 H2O--2_5.Z_mtrx.gwy",
     "bf1bbfb8e17c", "259adbbc5ca0"),
    ("S5 calcite 0916", "04140916.001.gwy", "04140916.002.gwy", "05904e657ca2", "961edb67acce"),
    ("S5 calcite 1110", "04141110.001.gwy", "04141110.002.gwy", "57231e818a51", "cfb296af2059"),
    ("S5 calcite 1310", "04141310.001.gwy", "04141310.002.gwy", "a3b0ed361737", "3377e477cefe"),
]


def _rc(a):
    return a - a.mean(axis=-1, keepdims=True)


def load_one(folder, name, sha):
    import gwyfile
    hits = list(Path(folder).rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    p = hits[0]
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if not h.startswith(sha):
        raise ValueError(f"{name}: unexpected checksum {h}")
    ch = gwyfile.util.get_datafields(gwyfile.load(str(p)))
    key = "Height" if "Height" in ch else [k for k in ch if "Trace" in k and "Retrace" not in k][0]
    f = ch[key]
    return f.data * 1e9, f.xreal * 1e9 / f.data.shape[1]


def preprocess(h, crop=256, sigma_lo=1.5, sigma_bg=25.0):
    """Cubic line detrend, then band-pass (Gaussian 1.5 px minus Gaussian 25 px) so the atomic lattice
    (~17-27 px here) is kept while line noise and slow background are removed; central crop."""
    x = np.arange(h.shape[1])
    h = h - np.array([np.polyval(np.polyfit(x, r, 3), x) for r in h])
    h = gaussian_filter(h, sigma_lo) - gaussian_filter(h, sigma_bg)
    a = (h.shape[0] - crop) // 2
    return h[a:a + crop, a:a + crop]


def noise_sigma(img):
    """Pixel noise from the finest scale (difference to a 1-px Gaussian smooth), robust MAD."""
    d = img - gaussian_filter(img, 1.0)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) * 1.6)


def ssd_map(S, T, r0, wide, m):
    n = T.shape[1]; M = np.full((2 * wide + 1, 2 * wide + 1), np.inf)
    Sc = _rc(S[:, m:n - m])
    for sy in range(-wide, wide + 1):
        if r0 + sy < 0 or r0 + sy + ROWS > T.shape[0]:
            continue
        rows = _rc(T[r0 + sy:r0 + sy + ROWS])
        for sx in range(-wide, wide + 1):
            M[sy + wide, sx + wide] = np.sum((Sc - _rc(rows[:, m + sx:n - m + sx])) ** 2)
    return M


def refine(S, T, r0, sy, sx, m, step=0.25, reach=1.0):
    n = T.shape[1]; cols = np.arange(m, n - m); Sc = _rc(S[:, m:n - m])
    g = np.arange(-reach, reach + 1e-9, step); best = (np.inf, 0, 0)
    for dy in g:
        rr = (r0 + sy + dy + np.arange(ROWS))[:, None] * np.ones((1, len(cols)))
        for dx in g:
            cc = (cols + sx + dx)[None, :] * np.ones((ROWS, 1))
            v = np.sum((Sc - _rc(map_coordinates(T, [rr, cc], order=3, mode="nearest"))) ** 2)
            if v < best[0]:
                best = (v, sy + dy, sx + dx)
    return best


def strip_props(T, r0, sig, wide=24, m=34):
    """Local uniqueness margin (shifts 2..6 px) and lock range (nearest other position within +-wide px
    matching within margin 2x the self-match), from the template alone."""
    S = T[r0:r0 + ROWS]
    M = ssd_map(S, T, r0, wide, m)
    noise = _rc(S[:, m:T.shape[1] - m]).size * 2 * sig ** 2
    c = wide
    loc = M[c - 6:c + 7, c - 6:c + 7].copy(); loc[4:9, 4:9] = np.inf
    margin = float(loc.min() / noise)
    yy, xx = np.mgrid[-wide:wide + 1, -wide:wide + 1]
    r = np.hypot(yy, xx)
    cand = np.where((r >= 3) & (M / noise < 2.0 + 1.0), r, np.inf)   # within ~1 noise-SSD of a perfect match
    return margin, float(cand.min())


def run_pair(h1, h2, px, rng, thr=7.05, shifts_per_strip=4):
    """Per strip: wide-search registration of frame 2 against frame 1, imposed sub-pixel shifts on top of
    that match (recovered within 1 px?), and the uniqueness margin relative to the measured mismatch."""
    T, F2 = preprocess(h1), preprocess(h2)
    sig = noise_sigma(T)
    starts = np.arange(32, T.shape[0] - ROWS - 32, 8)
    rows = []
    for r0 in starts:
        M = ssd_map(F2[r0:r0 + ROWS], T, r0, 32, 42)
        iy, ix = np.unravel_index(np.argmin(M), M.shape)
        best, sy, sx = refine(F2[r0:r0 + ROWS], T, r0, iy - 32, ix - 32, 42)
        # uniqueness margin with the measured mismatch as the noise floor: how much worse does the
        # template match itself 2-6 px away than the second frame matches it at the best position?
        n_pix = _rc(F2[r0:r0 + ROWS, 42:F2.shape[1] - 42]).size
        mg, lk = strip_props(T, r0, np.sqrt(best / (2 * n_pix)), m=34)
        ok = 0; ok_same = 0
        n = F2.shape[1]
        for _ in range(shifts_per_strip):   # control: same frame, known shift (scene unchanged)
            d = rng.uniform(-1.5, 1.5, 2)
            rr = (r0 + np.arange(ROWS) + d[1])[:, None] * np.ones((1, n))
            cc = (np.arange(n) + d[0])[None, :] * np.ones((ROWS, 1))
            S = map_coordinates(T, [rr, cc], order=1, mode="nearest")
            _, sy2, sx2 = refine(S, T, r0, 0, 0, 42, reach=3.0, step=0.25)
            ok_same += int(np.hypot(sx2 - d[0], sy2 - d[1]) < 1.0)
        for _ in range(shifts_per_strip):
            d = rng.uniform(-1.5, 1.5, 2)
            rr = (r0 + np.arange(ROWS) + d[1])[:, None] * np.ones((1, n))   # strip(i, j) = F2(i + dy, j + dx)
            cc = (np.arange(n) + d[0])[None, :] * np.ones((ROWS, 1))
            S = map_coordinates(F2, [rr, cc], order=1, mode="nearest")
            _, sy2, sx2 = refine(S, T, r0, round(sy), round(sx), 42, reach=3.0, step=0.25)
            ok += int(np.hypot(sx2 - sx - d[0], sy2 - sy - d[1]) < 1.0)
        rows.append(dict(r0=int(r0), margin=mg, lock_px=lk, sx_px=sx, sy_px=sy, imposed_ok=ok, imposed_n=shifts_per_strip, same_frame_ok=ok_same,
                         passes_guard=bool(mg > thr)))
    E = np.array([[r["sx_px"], r["sy_px"]] for r in rows]); med = np.median(E, 0)
    for r, e in zip(rows, E):
        r["agrees_with_median_1px"] = bool(np.hypot(*(e - med)) < 1.0)
    return dict(pixel_nm=px, noise_sigma_nm=sig, n_strips=len(rows),
                strips_passing_guard=int(sum(r["passes_guard"] for r in rows)),
                strips_agreeing_on_one_drift=int(sum(r["agrees_with_median_1px"] for r in rows)),
                imposed_ok=int(sum(r["imposed_ok"] for r in rows)), same_frame_ok=int(sum(r["same_frame_ok"] for r in rows)), imposed_n=int(sum(r["imposed_n"] for r in rows)),
                median_lock_range_px=float(np.median([r["lock_px"] for r in rows])), strips=rows)


def run(folder, seed=0):
    rng = np.random.default_rng(seed); out = {}
    for name, f1, f2, s1, s2 in PAIRS:
        try:
            (h1, px), (h2, _) = load_one(folder, f1, s1), load_one(folder, f2, s2)
        except (FileNotFoundError, ValueError) as e:
            out[name] = {"error": str(e)}; continue
        out[name] = run_pair(h1, h2, px, rng)
    allr = [r for v in out.values() if "strips" in v for r in v["strips"]]
    g = [r for r in allr if r["passes_guard"]]; ng = [r for r in allr if not r["passes_guard"]]
    out["_total"] = dict(pairs=sum("strips" in v for v in out.values()), strips=len(allr), passing_guard=len(g),
                         imposed_ok_passing=f"{sum(r['imposed_ok'] for r in g)}/{sum(r['imposed_n'] for r in g)}",
                         imposed_ok_failing=f"{sum(r['imposed_ok'] for r in ng)}/{sum(r['imposed_n'] for r in ng)}",
                         same_frame_ok=f"{sum(r['same_frame_ok'] for r in allr)}/{sum(r['imposed_n'] for r in allr)}",
                         median_margin=float(np.median([r['margin'] for r in allr])) if allr else None,
                         agreeing=f"{sum(r['agrees_with_median_1px'] for r in allr)}/{len(allr)}")
    return out


def figure(folder, out_png):
    """Fig. 13: one measured calcite frame, a strip, and its match map against the next frame."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    name, f1, f2, s1, s2 = PAIRS[0]
    (h1, px), (h2, _) = load_one(folder, f1, s1), load_one(folder, f2, s2)
    T, F2 = preprocess(h1), preprocess(h2); r0 = 120
    M = ssd_map(F2[r0:r0 + ROWS], T, r0, 16, 42)
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.5), gridspec_kw=dict(width_ratios=[1, 1.05]))
    e = T.shape[1] * px
    ax[0].imshow(T, cmap="afmhot", origin="lower", extent=[0, e, 0, e]); ax[0].grid(False)
    ax[0].axhspan(r0 * px, (r0 + ROWS) * px, color="#00b894", alpha=0.7, lw=0)
    ax[0].set_xlabel("nm"); ax[0].set_ylabel("nm")
    ax[0].set_title(f"unDrift {name}: 8-line strip on frame 1", loc="left", fontsize=8.5)
    im = ax[1].imshow(np.log10(M / M.min()), origin="lower", cmap="viridis", extent=[-16.5, 16.5, -16.5, 16.5])
    ax[1].grid(False); ax[1].set_xlabel("x shift (px)"); ax[1].set_ylabel("y shift (px)")
    ax[1].set_title("Mismatch vs frame 2 (log10, dark = good match):\nseveral near-equal minima, no unique match",
                    loc="left", fontsize=8.5)
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--figure":
        figure(sys.argv[1], Path(__file__).resolve().parent.parent / "figures" / "fig13_real_lattice_strip.png"); sys.exit()
    o = run(sys.argv[1])
    root = Path(__file__).resolve().parent.parent
    (root / "outputs" / "real_textures.json").write_text(json.dumps(o, indent=1, default=float))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "strips"}) for k, v in o.items()}, indent=1, default=float))
