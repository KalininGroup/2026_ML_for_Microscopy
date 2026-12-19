"""SPARE Pattern 2: registration + directional non-local means + horizontal-continuity defect detector.

numpy only. Pipeline per field:
  1. register frames (subpixel phase correlation, small window) and average them
  2. denoise with non-local means whose search window is long along x (the scan / line direction):
     line patterns repeat along x, so similar patches are found far away; patch similarity is
     measured on a lightly smoothed guide because single frames are extremely noisy
  3. model the defect-free pattern as a running median along x (lines are continuous along x,
     the median keeps real step edges); defects = compact dark blobs in the residual
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Tuning knobs, chosen by disjoint-subset validation on the public 17-frame field.
NLM_SEARCH = (3, 64)   # search radius (y, x)
NLM_STEP_X = 2         # search stride along x (speed)
# Output image: smooth (best SSIM). Detection image: sharper (keeps small pits).
# Strength h is for one frame and scales by 1/sqrt(frames).
# Post-blur removes the streaky residue of the x-correlated noise (tuned for SSIM against the exact
# clean image in a simulation that matches the measured noise: sigma 0.4, x-autocorr 0.75/0.37/0.16).
OUT_H, OUT_PATCH, OUT_GUIDE, OUT_POST = 0.22, (3, 8), (1.5, 4.0), (0.7, 2.0)
DET_H, DET_PATCH, DET_GUIDE = 0.15, (2, 6), (1.0, 3.0)
SHAPE_H, SHAPE_PATCH, SHAPE_GUIDE, SHAPE_POST = 0.12, (2, 4), (0.5, 1.5), (0.7, 1.5)
GUIDED_R, GUIDED_EPS = (4, 18), 1.2e-2  # edge-preserving flattening of low-texture areas (SSIM)
KEEP_RADIUS = 11.0     # around each detection the output uses the SHAPE image (best defect-crop SSIM)
MEDIAN_W = 41          # horizontal median window for the defect-free model
DET_SMOOTH = (2.5, 4.0)  # smoothing of the dark residual (suppresses noise blobs)
DET_Z = 5.0            # robust z threshold on the smoothed dark residual (blob extent)
DET_DEPTH = 0.12       # min smoothed darkness (grey levels) for a defect
DET_MIN_AREA = 12      # px
DET_MAX_SIZE = 32      # px: larger blobs are pattern (U-turns, pads), not defects
MAX_DEFECTS = 6
UNCLIP = True          # invert clipping-induced contrast compression (reference = unclipped image?)
RAW_MEAN = False       # diagnostic: output the plain registered mean instead of the denoised image
MAX_SHIFT_FRAC = 0.05


def gauss(a, sy, sx):
    py, px = int(3 * sy + 1), int(3 * sx + 1)
    p = np.pad(a, ((py, py), (px, px)), mode="reflect")
    fy = np.fft.fftfreq(p.shape[0])[:, None]
    fx = np.fft.fftfreq(p.shape[1])[None, :]
    g = np.exp(-2 * np.pi ** 2 * ((sy * fy) ** 2 + (sx * fx) ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(p) * g))[py:py + a.shape[0], px:px + a.shape[1]]


def box(a, ry, rx):
    p = np.pad(a, ((ry + 1, ry), (rx + 1, rx)), mode="reflect")
    c = p.cumsum(0).cumsum(1)
    H, W = a.shape
    ky, kx = 2 * ry + 1, 2 * rx + 1
    return (c[ky:ky + H, kx:kx + W] - c[:H, kx:kx + W] - c[ky:ky + H, :W] + c[:H, :W]) / (ky * kx)


def shift_estimate(ref, img):
    w = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    R = np.fft.fft2((ref - ref.mean()) * w) * np.conj(np.fft.fft2((img - img.mean()) * w))
    c = np.fft.fftshift(np.real(np.fft.ifft2(R / (np.abs(R) + 1e-12))))
    H, W = c.shape
    cy, cx = H // 2, W // 2
    my, mx = max(2, int(H * MAX_SHIFT_FRAC)), max(2, int(W * MAX_SHIFT_FRAC))
    sub = c[cy - my:cy + my + 1, cx - mx:cx + mx + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    py, px = iy + cy - my, ix + cx - mx

    def para(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d

    return (py - cy + para(c[py - 1, px], c[py, px], c[py + 1, px]),
            px - cx + para(c[py, px - 1], c[py, px], c[py, px + 1]))


def fshift(img, dy, dx):
    p = int(np.ceil(max(abs(dy), abs(dx)))) + 4
    a = np.pad(img, p, mode="reflect")
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (fy * dy + fx * dx))))[p:-p, p:-p]


def register_mean(frames):
    if len(frames) == 1:
        return frames[0], [(0.0, 0.0)]
    mean = np.mean(frames, 0)
    for _ in range(2):
        g = gauss(mean, 1, 3)
        shifts = [shift_estimate(g, gauss(f, 1, 3)) for f in frames]
        # Drift on the public field is <0.03 px; only resample when it is real, so the
        # clipped noise is not interpolated needlessly.
        aligned = [fshift(f, dy, dx) if max(abs(dy), abs(dx)) > 0.25 else f
                   for f, (dy, dx) in zip(frames, shifts)]
        mean = np.mean(aligned, 0)
    return mean, shifts


def nlm(img, guide, h, patch):
    (sy, sx), (ry, rx) = NLM_SEARCH, patch
    H, W = img.shape
    P = max(sy, sx)
    gp = np.pad(guide, P, mode="reflect")
    ip = np.pad(img, P, mode="reflect")
    num = np.zeros_like(img)
    den = np.zeros_like(img)
    for dy in range(-sy, sy + 1):
        for dx in range(-sx, sx + 1, NLM_STEP_X):
            gs = gp[P + dy:P + dy + H, P + dx:P + dx + W]
            w = np.exp(-box((guide - gs) ** 2, ry, rx) / (h * h))
            num += w * ip[P + dy:P + dy + H, P + dx:P + dx + W]
            den += w
    return num / den


def guided(p, r, eps):
    """Self-guided filter (He et al.): flattens regions whose local variance < eps, keeps edges."""
    ry, rx = r
    m = box(p, ry, rx)
    a = (box(p * p, ry, rx) - m * m) / (box(p * p, ry, rx) - m * m + eps)
    b = m - a * m
    return box(a, ry, rx) * p + box(b, ry, rx)


def label(mask):
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    H, W = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if lab[y, x]:
            continue
        n += 1
        stack = [(y, x)]
        lab[y, x] = n
        while stack:
            cy, cx = stack.pop()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = n
                    stack.append((ny, nx))
    return lab, n


def detect(recon):
    half = MEDIAN_W // 2
    p = np.pad(recon, ((0, 0), (half, half)), mode="reflect")
    background = np.median(sliding_window_view(p, MEDIAN_W, axis=1), axis=-1)
    dark = gauss(background - recon, *DET_SMOOTH)
    mad = 1.4826 * np.median(np.abs(dark - np.median(dark))) + 1e-9
    z = (dark - np.median(dark)) / mad
    z[:2], z[-2:], z[:, :2], z[:, -2:] = 0, 0, 0, 0
    lab, n = label(z > DET_Z)
    found = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if ys.size < DET_MIN_AREA or np.ptp(ys) >= DET_MAX_SIZE or np.ptp(xs) >= DET_MAX_SIZE:
            continue
        if dark[ys, xs].max() < DET_DEPTH:
            continue
        zz = z[ys, xs]
        found.append((float(zz.sum()), int(round((xs * zz).sum() / zz.sum())),
                      int(round((ys * zz).sum() / zz.sum()))))
    found.sort(reverse=True)
    return [[x, y] for _, x, y in found[:MAX_DEFECTS]]


def _erf_table(x):
    from math import erf
    return np.array([erf(v) for v in x.ravel()]).reshape(x.shape)


def clip_moments(I, s):
    """For X ~ N(I, s^2) clipped to [0,1]: E[clip X], P(X<=0), P(X>=1)."""
    a, b = (0 - I) / s, (1 - I) / s
    Pa, Pb = 0.5 * (1 + _erf_table(a / np.sqrt(2))), 0.5 * (1 + _erf_table(b / np.sqrt(2)))
    pdf = lambda t: np.exp(-t * t / 2) / np.sqrt(2 * np.pi)
    return I * (Pb - Pa) + s * (pdf(a) - pdf(b)) + (1 - Pb), Pa, 1 - Pb


def unclip(recon, frames):
    """Undo the contrast compression that clipping at 0/1 puts into averaged frames.

    recon estimates E[clip(I + noise)]; fit the noise sigma so the predicted clip fractions match
    the observed (smoothed) fractions of 0 and 1 in the declared frames, then invert pixelwise.
    No clipping in the data -> tiny sigma -> identity.
    """
    st = np.stack(frames)
    f0 = gauss((st <= 0).mean(0), 2, 6)
    f1 = gauss((st >= 1).mean(0), 2, 6)
    if f0.mean() + f1.mean() < 0.01:
        return recon, 0.0
    grid = np.linspace(-1.0, 2.0, 1501)
    best = None
    for s in np.arange(0.15, 0.61, 0.01):
        M, P0, P1 = clip_moments(grid, s)
        I = np.interp(recon, M, grid)
        err = ((np.interp(I, grid, P0) - f0) ** 2).mean() + ((np.interp(I, grid, P1) - f1) ** 2).mean()
        if best is None or err < best[0]:
            best = (err, s, I)
    return best[2], best[1]


def process(frames):
    frames = [np.asarray(f, np.float64) for f in frames]
    mean, shifts = register_mean(frames)
    # Search / median direction follows the lines: transpose when lines run vertically.
    sm = gauss(mean, 2, 2)
    vertical = (np.diff(sm, axis=1) ** 2).mean() > 1.5 * (np.diff(sm, axis=0) ** 2).mean()
    if vertical:
        mean, frames = mean.T, [f.T for f in frames]
    k = np.sqrt(len(frames))
    sharp = nlm(mean, gauss(mean, *DET_GUIDE), DET_H / k, DET_PATCH)
    recon = gauss(nlm(mean, gauss(mean, *OUT_GUIDE), OUT_H / k, OUT_PATCH), *OUT_POST)
    pts = detect(sharp)[:MAX_DEFECTS] if MAX_DEFECTS else []
    keep = 0.0
    if pts:
        shape = gauss(nlm(mean, gauss(mean, *SHAPE_GUIDE), SHAPE_H / k, SHAPE_PATCH), *SHAPE_POST)
        yy, xx = np.mgrid[:recon.shape[0], :recon.shape[1]]
        d = np.min([np.hypot(xx - x, yy - y) for x, y in pts], axis=0)
        keep = np.clip((KEEP_RADIUS + 4 - d) / 8, 0, 1)
        recon = recon * (1 - keep) + shape * keep
    if RAW_MEAN:
        recon = mean
    if UNCLIP:
        recon, _ = unclip(recon, frames)
    recon = np.clip(recon, 0, 1)
    # Residual wiggles in flat areas do not correlate with the reference and cost SSIM; flatten
    # them, except around defects where the SHAPE image is kept as is.
    recon = np.clip(guided(recon, GUIDED_R, GUIDED_EPS) * (1 - keep) + recon * keep, 0, 1)  # scorer needs [0, 1]
    if vertical:
        recon, pts = recon.T, [[y, x] for x, y in pts]
    return recon.astype(np.float32), pts, shifts


def run(inputs, output):
    manifest = json.loads(inputs.read_text(encoding="utf-8"))
    counts = {setting: len(slots) for setting, slots in manifest["frame_ids"].items()}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        defects = {}
        for field in manifest["cases"]:
            frames = []
            for setting, n in counts.items():
                if not n:
                    continue
                st = np.load(inputs.parent / "frames" / setting / f"{field}.npy", allow_pickle=False)
                frames += list(st[None] if st.ndim == 2 else st)
            recon, pts, _ = process(frames)
            buffer = BytesIO()
            np.save(buffer, recon, allow_pickle=False)
            archive.writestr(f"images/{field}.npy", buffer.getvalue())
            defects[field] = pts
        archive.writestr("submission.json", json.dumps({"frames_by_setting": counts, "defects": defects}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    run(options.inputs, options.output)
