"""SPARE: drift-corrected weighted fusion + periodic-lattice prior + residual defect detection.

numpy only. Pipeline per field:
  1. register every frame (subpixel phase correlation, small-shift window) to an iterated mean
  2. map each frame's grey scale onto the reference setting by a linear fit, weight by 1/noise^2
  3. split fused image into periodic lattice (strong FFT peaks) + residual
  4. reconstruction = lattice + Wiener-filtered residual, kept only around detected anomalies
  5. defects = blobs in the smoothed residual above a robust z threshold
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

# Tuning knobs (calibrate on the sample / disjoint subsets).
MAX_SHIFT_FRAC = 0.15   # drift search window as fraction of image size
PEAK_K = 8.0            # FFT peak must exceed K x local-median magnitude to count as lattice
PEAK_DILATE = 1         # keep +-N bins around each lattice peak (slow distortions)
DET_SIGMA = 2.0         # smoothing (px) of residual before detection
DET_Z = 8.0             # robust z threshold for a defect
DET_MIN_AREA = 10       # px above threshold
MAX_DEFECTS = 3         # per field; extra predictions are false positives
GATE_Z = 3.0            # residual kept where z exceeds this (grown by GATE_GROW px)
GATE_GROW = 3.0
REF_SETTING = None      # grey scale to output in; None = highest-voltage setting supplied


# ---------- small numpy helpers ----------

def gauss(img, sigma):
    if sigma <= 0:
        return img
    p = int(3 * sigma + 1)
    a = np.pad(img, p, mode="reflect")
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * g))[p:-p, p:-p]


def noise_sigma(img):
    """Noise std from the 4-neighbour Laplacian (robust MAD), assumes white noise."""
    lap = 4 * img[1:-1, 1:-1] - img[:-2, 1:-1] - img[2:, 1:-1] - img[1:-1, :-2] - img[1:-1, 2:]
    return 1.4826 * np.median(np.abs(lap - np.median(lap))) / np.sqrt(20.0)


def window(shape):
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))


def shift_estimate(ref, img, max_frac=MAX_SHIFT_FRAC):
    """Subpixel (dy, dx) such that shifting img by it aligns it to ref."""
    w = window(ref.shape)
    A = np.fft.fft2((ref - ref.mean()) * w)
    B = np.fft.fft2((img - img.mean()) * w)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    c = np.fft.fftshift(np.real(np.fft.ifft2(R)))
    H, W = c.shape
    cy, cx = H // 2, W // 2
    my, mx = max(2, int(H * max_frac)), max(2, int(W * max_frac))
    sub = c[cy - my:cy + my + 1, cx - mx:cx + mx + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    py, px = iy + cy - my, ix + cx - mx

    def para(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d

    dy = para(c[py - 1, px], c[py, px], c[(py + 1) % H, px]) if 0 < py else 0.0
    dx = para(c[py, px - 1], c[py, px], c[py, (px + 1) % W]) if 0 < px else 0.0
    return py - cy + dy, px - cx + dx


def fshift(img, dy, dx):
    """Subpixel shift with reflect padding to limit wrap-around artefacts."""
    p = int(np.ceil(max(abs(dy), abs(dx)))) + 4
    a = np.pad(img, p, mode="reflect")
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    out = np.real(np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (fy * dy + fx * dx))))
    return out[p:-p, p:-p]


# ---------- pipeline ----------

def fuse(frames, settings, ref_setting):
    """frames: list of 2D arrays; settings: parallel list of setting names."""
    frames = [f.astype(np.float64) for f in frames]
    # Grey-scale: linear fit of each frame onto the ref-setting mean (done before alignment on
    # global stats, refined after alignment).
    ref_idx = [i for i, s in enumerate(settings) if s == ref_setting]
    target = np.mean([frames[i] for i in ref_idx], axis=0)
    aligned = list(frames)
    shifts = [(0.0, 0.0)] * len(frames)
    for _ in range(3):
        # Contrast-normalise for registration so mixed voltages align on structure, not grey level.
        norm = [(f - f.mean()) / (f.std() + 1e-12) for f in frames]
        mean = np.mean([(a - a.mean()) / (a.std() + 1e-12) for a in aligned], axis=0)
        shifts = [shift_estimate(gauss(mean, 1), gauss(n, 1)) for n in norm]
        aligned = [fshift(f, dy, dx) for f, (dy, dx) in zip(frames, shifts)]
    # Linear grey-scale mapping onto the aligned reference-setting mean.
    target = np.mean([aligned[i] for i in ref_idx], axis=0)
    ts = gauss(target, 1.5)
    mapped, weights = [], []
    for a in aligned:
        X = np.stack([gauss(a, 1.5).ravel(), np.ones(a.size)], 1)
        coef, *_ = np.linalg.lstsq(X, ts.ravel(), rcond=None)
        m = a * coef[0] + coef[1]
        mapped.append(m)
        weights.append(1.0 / max(noise_sigma(m), 1e-9) ** 2)
    w = np.array(weights) / np.sum(weights)
    fused = np.tensordot(w, np.stack(mapped), axes=1)
    return fused, shifts, w


def lattice(img):
    """Periodic part of img: keep DC + strong isolated FFT peaks."""
    m = img.mean()
    F = np.fft.fft2(img - m)
    mag = np.abs(F)
    # local median background of the magnitude spectrum via log-domain gaussian
    bg = np.exp(gauss(np.log(mag + 1e-9), 4))
    peaks = mag > PEAK_K * bg
    peaks[0, 0] = False
    if PEAK_DILATE:
        d = peaks.copy()
        for sy in range(-PEAK_DILATE, PEAK_DILATE + 1):
            for sx in range(-PEAK_DILATE, PEAK_DILATE + 1):
                d |= np.roll(peaks, (sy, sx), (0, 1))
        peaks = d
    return m + np.real(np.fft.ifft2(F * peaks)), int(peaks.sum())


def wiener(res, sigma_n):
    """Fourier Wiener filter for white noise of std sigma_n, signal PSD estimated from res."""
    p = 8
    a = np.pad(res, p, mode="reflect")
    F = np.fft.fft2(a)
    P = np.abs(F) ** 2
    Ps = gauss(np.fft.fftshift(P), 2)          # smoothed periodogram
    Ps = np.fft.ifftshift(Ps)
    N = sigma_n ** 2 * a.size
    H = np.clip(Ps - N, 0, None) / (Ps + 1e-12)
    return np.real(np.fft.ifft2(F * H))[p:-p, p:-p]


def label(mask):
    """4-connected component labelling, numpy + python flood fill (masks are sparse)."""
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


def detect(residual, border=4):
    s = gauss(residual, DET_SIGMA)
    med = np.median(s)
    mad = 1.4826 * np.median(np.abs(s - med)) + 1e-12
    z = np.abs(s - med) / mad
    z[:border], z[-border:], z[:, :border], z[:, -border:] = 0, 0, 0, 0
    lab, n = label(z > DET_Z)
    found = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if ys.size < DET_MIN_AREA:
            continue
        zz = z[ys, xs]
        # z-weighted centroid: stable centre of the defect blob
        cy = float((ys * zz).sum() / zz.sum())
        cx = float((xs * zz).sum() / zz.sum())
        found.append((float(zz.max()) * ys.size, int(round(cx)), int(round(cy))))
    found.sort(reverse=True)
    return [[x, y] for _, x, y in found[:MAX_DEFECTS]], z


def process(frames, settings, ref_setting):
    fused, shifts, w = fuse(frames, settings, ref_setting)
    lat, npk = lattice(fused)
    res = fused - lat
    sig = noise_sigma(fused)
    wres = wiener(res, sig)
    defects, z = detect(wres)
    # Keep the residual only around anomalies: elsewhere the data shows it is pure noise
    # (11-frame residual std matches the expected noise of the mean). Clean field -> pure lattice.
    # ponytail: assumes no non-periodic texture; drop the gate if a field has real texture.
    mask = np.clip(gauss((z > GATE_Z).astype(float), GATE_GROW) * 3, 0, 1) if defects else 0.0
    recon = lat + wres * mask
    return recon.astype(np.float32), defects, {"shifts": shifts, "weights": w.tolist(),
                                               "lattice_peaks": npk, "noise": sig}


def voltage_key(s):
    digits = "".join(ch for ch in s if ch.isdigit() or ch == ".")
    v = float(digits) if digits else 0.0
    return v * (1000 if "k" in s.lower() else 1)


def run(inputs, output, debug=False):
    manifest = json.loads(inputs.read_text(encoding="utf-8"))
    counts = {setting: len(slots) for setting, slots in manifest["frame_ids"].items()}
    settings_present = [s for s, c in counts.items() if c]
    ref_setting = REF_SETTING if REF_SETTING in settings_present else max(settings_present, key=voltage_key)
    info = {}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        defects = {}
        for field in manifest["cases"]:
            frames, settings = [], []
            for setting in settings_present:
                st = np.load(inputs.parent / "frames" / setting / f"{field}.npy", allow_pickle=False)
                st = st[None] if st.ndim == 2 else st
                frames += list(st)
                settings += [setting] * len(st)
            recon, pts, meta = process(frames, settings, ref_setting)
            buffer = BytesIO()
            np.save(buffer, recon, allow_pickle=False)
            archive.writestr(f"images/{field}.npy", buffer.getvalue())
            defects[field] = pts
            info[field] = meta
        archive.writestr("submission.json", json.dumps({"frames_by_setting": counts, "defects": defects}))
    if debug:
        print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--debug", action="store_true")
    options = parser.parse_args()
    run(options.inputs, options.output, options.debug)
