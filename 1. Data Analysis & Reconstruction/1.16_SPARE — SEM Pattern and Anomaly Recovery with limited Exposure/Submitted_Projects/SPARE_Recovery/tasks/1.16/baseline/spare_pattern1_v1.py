"""SPARE: rebuild a striped film from very few SEM frames and point at its defects.

Everything is estimated from the declared frames only. No image, stripe shape or
defect position is stored in this file.
1. Average the declared frames, weighted by their noise.
2. Find the stripe period and direction from the frame's own repeats.
3. Stripe shape = robust average over all repeats (hundreds of copies per pixel).
4. What is left over is smoothed; only blobs far above the noise are kept (defects).
5. Output = stripes + defects.
"""
import argparse, json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np

Z_LIMIT = 6.0      # blob must be this many noise widths high
SMOOTH = (1.0, 1.5, 2.2)


def noise_sigma(im):
    """Noise from second differences along the direction that changes least."""
    best = np.inf
    for ax in (0, 1):
        d = np.diff(im, 2, axis=ax) / np.sqrt(6.0)
        best = min(best, 1.4826 * np.median(np.abs(d - np.median(d))))
    return max(float(best), 1e-6)


def blur(im, s):
    r = int(np.ceil(4 * s)); x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * s * s)); k /= k.sum()
    p = np.pad(im, r, mode="reflect")
    p = np.apply_along_axis(np.convolve, 0, p, k, "valid")
    return np.apply_along_axis(np.convolve, 1, p, k, "valid"), float((k ** 2).sum())


def stripe_profile(line_im, period, w):
    """Periodic 1-D profile as a short Fourier series, robust weights w."""
    n = line_im.shape[1]; x = np.arange(n); h = int(min(4, period // 2))
    A = [np.ones(n)]
    for k in range(1, h + 1):
        A.append(np.cos(2 * np.pi * k * x / period))
        if not (abs(2 * k - period) < 1e-6): A.append(np.sin(2 * np.pi * k * x / period))
    A = np.stack(A, 1); cw = w.sum(0); cy = (w * line_im).sum(0)
    c = np.linalg.lstsq(A * np.sqrt(cw + 1e-9)[:, None], cy / np.sqrt(cw + 1e-9), rcond=None)[0]
    f = A @ c
    return f, float((w * (line_im - f[None]) ** 2).sum())


def background(im, sig):
    """Pick direction and period by residual; returns the stripe image."""
    best = None
    for tr in (False, True):
        g = im.T if tr else im; w = np.ones_like(g); n = g.shape[1]
        prof = g.mean(0) - g.mean(); F = np.abs(np.fft.rfft(prof * np.hanning(n), 16 * n)) ** 2
        fr = np.fft.rfftfreq(16 * n); ok = (fr > 2.5 / n) & (fr < 0.34)
        f0 = fr[ok][np.argmax(F[ok])]
        ps = 1 / np.linspace(f0 - 0.4 / n, f0 + 0.4 / n, 161)
        e = [stripe_profile(g, p, w)[1] for p in ps]; p = ps[int(np.argmin(e))]
        if best is None or min(e) < best[0]: best = (min(e), tr, p)
    _, tr, p = best; g = im.T if tr else im; w = np.ones_like(g)
    for _ in range(6):
        f, _e = stripe_profile(g, p, w); r, _ = blur(g - f[None], 1.2)
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = (np.abs(r) < 3.5 * s).astype(float)
    b = np.repeat(f[None], g.shape[0], 0)
    return (b.T if tr else b), p, tr


def defects_of(res, sig):
    """Multi-scale blob test. Returns defect picture and one point per blob."""
    zmax = np.zeros_like(res)
    for s in SMOOTH:
        b, k2 = blur(res, s); zmax = np.maximum(zmax, np.abs(b) / (sig * k2))
    h, wd = res.shape; seen = np.zeros(res.shape, bool); pts = []; keep = np.zeros(res.shape)
    low = zmax > 2.5; sm, _ = blur(res, 0.8)
    for y, x in zip(*np.unravel_index(np.argsort(-zmax, axis=None), res.shape)):
        if zmax[y, x] < Z_LIMIT: break
        if seen[y, x]: continue
        st = [(y, x)]; seen[y, x] = True; m = []
        while st:
            a, c = st.pop(); m.append((a, c))
            for da in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    u, v = a + da, c + dc
                    if 0 <= u < h and 0 <= v < wd and low[u, v] and not seen[u, v]:
                        seen[u, v] = True; st.append((u, v))
        m = np.array(m); q = np.abs(sm[m[:, 0], m[:, 1]]); q = np.where(q > 0.4 * q.max(), q, 0)
        pts.append([int(round((q * m[:, 1]).sum() / q.sum())), int(round((q * m[:, 0]).sum() / q.sum()))])
        keep[m[:, 0], m[:, 1]] = 1
    soft = np.clip(blur(keep, 1.0)[0] * 1.5, 0, 1) if pts else keep
    return sm * soft, pts, float(zmax.max())


def reconstruct(stacks):
    num = den = 0.0
    for s in stacks:
        for f in np.asarray(s, np.float64):
            v = noise_sigma(f) ** 2; num = num + f / v; den += 1 / v
    im = num / den; sig = noise_sigma(im)
    b, p, tr = background(im, sig); d, pts, z = defects_of(im - b, sig)
    return np.clip(b + d, 0, 1).astype(np.float32), pts, dict(period=p, transposed=tr, sigma=sig, z=z)


def run(inputs, output):
    man = json.loads(inputs.read_text(encoding="utf-8"))
    counts = {s: len(v) for s, v in man["frame_ids"].items()}; defects = {}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as zf:
        for field in man["cases"]:
            st = [np.load(inputs.parent / "frames" / s / f"{field}.npy", allow_pickle=False) for s in counts if counts[s]]
            rec, defects[field], info = reconstruct(st); print(field, info, defects[field])
            b = BytesIO(); np.save(b, rec, allow_pickle=False); zf.writestr(f"images/{field}.npy", b.getvalue())
        zf.writestr("submission.json", json.dumps({"frames_by_setting": counts, "defects": defects}))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--inputs", type=Path, required=True); a.add_argument("--output", type=Path, required=True)
    o = a.parse_args(); run(o.inputs, o.output)
