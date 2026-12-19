"""S2 depth from focus: a focus stack in, an all-in-focus image, a working-distance map and a height map out.

Input is a frame-set folder in the INTERFACES.md format:
    <set>/meta.json            (frames[i]["wd_mm"], and the other fields)
    <set>/frames/000.png ...   (8-bit grayscale, one image per working distance)

Output (in --out):
    all_in_focus.png           each pixel taken from the frame where it is sharpest (not smoothed)
    all_in_focus_stretched.png the same, contrast stretched to 0..255 for viewing only
    wd_mm.npy / .png / _preview.png      working distance per pixel in mm (the focus plane, as SmartSEM reports it)
    height_um.npy / .png / _preview.png  height per pixel in um (relative; the global offset is arbitrary and not scored)
    result.json                settings, ranges, and the error against truth if --truth is given

Steps
    1. Focus energy per frame: (Gaussian sigma 1) minus (Gaussian sigma 2), squared, averaged over a 15 px window.
    2. Per pixel, the frame with the highest energy, refined to a sub-frame height with a Gaussian (log-parabola)
       fit through the 3 values around the peak.
    3. Confidence = peak energy / that pixel's 10th percentile energy.
    4. Height map smoothed with a confidence-weighted, edge-aware sparse least squares fit at 1/4 resolution
       (lam 20, sigma_i 50, cpow 1), guided by the all-in-focus image. Only the height and WD maps are smoothed.

Needs: numpy, scipy, pillow, opencv-python, matplotlib. No microscope.
    python s2_reconstruct.py <set_folder> --out <out_folder> [--truth <set_folder>/truth/height_um.npz]

Numbers from this method on S2-a seed 3 are development numbers (tuned on that seed), not held-out results.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter


def load_set(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    entries = sorted(meta["frames"], key=lambda e: e["wd_mm"])          # ascending WD = descending height
    frames = np.array([np.array(Image.open(folder / e["file"])) for e in entries])
    wd_mm = np.array([e["wd_mm"] for e in entries], np.float64)
    return frames, wd_mm, meta


def focus_energy(frames, sigma=1.0, window=15):
    """Band-pass (difference of Gaussians) energy, averaged over a window. One map per frame."""
    out = []
    for f in frames.astype(np.float32):
        bp = gaussian_filter(f, sigma) - gaussian_filter(f, 2 * sigma)
        out.append(uniform_filter(bp ** 2, window))
    return np.array(out)


def peak_gauss(E, H):
    """Per-pixel peak height. Gaussian (log-parabola) fit through the 3 values around the maximum.
    H must be evenly spaced and decreasing. Returns (height, index of the best frame)."""
    N = len(H)
    k = E.argmax(0)
    kc = np.clip(k, 1, N - 2)
    ii, jj = np.indices(k.shape)
    a, b, c = (np.log(E[kc + d, ii, jj] + 1e-6) for d in (-1, 0, 1))
    den = a - 2 * b + c
    ok = den < -1e-9
    off = np.where(ok, 0.5 * (a - c) / np.where(ok, den, 1), 0.0)
    return H[kc] + np.clip(off, -1, 1) * (H[1] - H[0]), k


def smooth_edge(h, conf, guide, lam=20.0, sig_i=50.0, ds=4, cpow=1.0, cclip=4.0):
    """Confidence-weighted, image-guided smoothing of a height map, solved at 1/ds resolution.
    Minimise  sum c (x - h)^2 + lam * sum w_ij (x_i - x_j)^2,  w_ij = exp(-(guide_i - guide_j)^2 / sig_i^2)."""
    import cv2
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    Hh, W = h.shape
    hh, ww = Hh // ds, W // ds
    down = lambda a: cv2.resize(a.astype(np.float32), (ww, hh), interpolation=cv2.INTER_AREA).astype(np.float64)
    h_, c_, g_ = down(h), down(conf), down(guide)
    c_ = np.clip(c_ / (np.median(c_) + 1e-9), 0, cclip) ** cpow + 1e-3
    n = hh * ww
    idx = np.arange(n).reshape(hh, ww)
    r, cl, v = [], [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = idx[: hh - dy, : ww - dx].ravel()
        b = idx[dy:, dx:].ravel()
        d = (g_[: hh - dy, : ww - dx] - g_[dy:, dx:]).ravel()
        w = lam * np.exp(-(d / sig_i) ** 2)
        r += [a, b, a, b]
        cl += [a, b, b, a]
        v += [w, w, -w, -w]
    L = sp.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cl))), shape=(n, n)).tocsr()
    x = spl.spsolve((L + sp.diags(c_.ravel())).tocsc(), (c_ * h_).ravel()).reshape(hh, ww)
    return cv2.resize(x.astype(np.float32), (W, Hh), interpolation=cv2.INTER_LINEAR)


def reconstruct(frames, wd_mm, smooth=True):
    """frames: (N, H, W) uint8 sorted by ascending WD. Returns image, wd_mm map, height_um map, confidence."""
    wd_ref = float(wd_mm.max())                                   # height 0 = the lowest focus plane
    heights = (wd_ref - wd_mm) * 1e3                              # um, descending
    E = focus_energy(frames)
    h, k = peak_gauss(E, heights)
    conf = E.max(0) / (np.percentile(E, 10, axis=0) + 1e-6)
    image = np.take_along_axis(frames, k[None], 0)[0]             # raw picks, never smoothed
    if smooth:
        guide = gaussian_filter(image.astype(np.float32), 1.5)
        h = smooth_edge(h, conf, guide)
    wd_map = (wd_ref - h * 1e-3).astype(np.float32)               # mm
    return image, wd_map, h.astype(np.float32), conf


def stretch(img, lo_pct=0.5, hi_pct=99.8):
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    return np.round(255 * np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)).astype(np.uint8)


def save_maps(out, image, wd_map, height):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out / "all_in_focus.png")
    Image.fromarray(stretch(image)).save(out / "all_in_focus_stretched.png")
    info = {}
    for name, arr, unit in (("wd_mm", wd_map, "mm"), ("height_um", height, "um")):
        np.save(out / (name + ".npy"), arr)
        lo, hi = float(arr.min()), float(arr.max())
        Image.fromarray(np.round((arr - lo) / max(hi - lo, 1e-12) * 65535).astype(np.uint16)).save(out / (name + ".png"))
        plt.imsave(out / (name + "_preview.png"), arr, cmap="viridis", vmin=lo, vmax=hi)
        info[name] = dict(unit=unit, min=lo, max=hi, mean=float(arr.mean()), decode="value = min + png16/65535*(max-min)")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="frame-set folder (meta.json + frames/)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--truth", help="optional truth/height_um.npz (practice seeds only), for the error report")
    ap.add_argument("--no-smooth", action="store_true", help="skip the edge-aware smoothing of the height map")
    a = ap.parse_args()

    frames, wd_mm, meta = load_set(a.folder)
    print("%d frames, %s, WD %.4f..%.4f mm" % (len(frames), frames.shape[1:], wd_mm.min(), wd_mm.max()))
    image, wd_map, height, conf = reconstruct(frames, wd_mm, smooth=not a.no_smooth)
    out = Path(a.out)
    info = save_maps(out, image, wd_map, height)
    doc = dict(source=str(a.folder), task=meta.get("task"), seed=meta.get("seed"), n_frames=len(frames),
               method="DoG(1.0, 15) energy, Gaussian peak fit, edge-aware smoothing (lam 20, sigma_i 50, cpow 1)"
                      if not a.no_smooth else "DoG(1.0, 15) energy, Gaussian peak fit, no smoothing", maps=info)
    if a.truth:
        t = np.load(a.truth)["height_um"].astype(np.float64)
        err = (height - height.mean()) - (t - t.mean())
        doc["height_rms_nm_vs_truth"] = float(np.sqrt((err ** 2).mean()) * 1e3)
        print("height RMS vs truth (mean removed): %.0f nm" % doc["height_rms_nm_vs_truth"])
    (out / "result.json").write_text(json.dumps(doc, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
