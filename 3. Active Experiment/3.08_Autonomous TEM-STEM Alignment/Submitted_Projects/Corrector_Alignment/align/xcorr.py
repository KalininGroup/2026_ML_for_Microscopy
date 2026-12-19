# Shift of each virtual BF image against a reference, by normalized correlation over the overlap at every
# integer shift within +-R, then a parabola through the peak. Windowed FFT correlation was tried first
# (exp38): on 64x64 images of a few blobs the Hann window and wrap-around pulled the peak off by several px
# (a pure 30 nm defocus read back as 11 nm); the overlap correlation peaks at 0.98+ on the same data.
import numpy as np, torch

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def overlap_corr(V, ref, R):
    """(n, 2R+1, 2R+1) normalized correlation of V[k] shifted by (dy, dx) against ref."""
    V = torch.as_tensor(V, dtype=torch.float32, device=dev); ref = torch.as_tensor(ref, dtype=torch.float32, device=dev)
    n, h, w = V.shape
    out = torch.zeros((n, 2 * R + 1, 2 * R + 1), device=dev)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            a = V[:, max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            b = ref[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
            a = a - a.mean((1, 2), keepdim=True); b = b - b.mean()
            out[:, dy + R, dx + R] = (a * b).sum((1, 2)) / (a.square().sum((1, 2)).sqrt() * b.square().sum().sqrt() + 1e-12)
    return out.cpu().numpy()


def peak(c):
    """Subpixel (dy, dx) and height of the peak of one correlation surface; R is the center index."""
    R = c.shape[0] // 2
    m = np.unravel_index(np.argmax(c), c.shape)
    if 0 in m or c.shape[0] - 1 in m:
        # peak on the search edge: the true shift is outside, so the value is clipped. exp39 lost two draws
        # to this (shifts pinned at 16 px fed straight into the fit); height 0 removes the pixel from the fit
        return float(m[0] - R), float(m[1] - R), 0.0
    def para(v, i):
        return 0.5 * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2 * v[i] + v[i + 1]) if 0 < i < len(v) - 1 else 0.0
    return m[0] + para(c[:, m[1]], m[0]) - R, m[1] + para(c[m[0], :], m[1]) - R, float(c[m])


def shift_image(v, s):
    """v moved by -s (so a feature at p + s lands at p), Fourier interpolation."""
    from scipy.ndimage import fourier_shift
    return np.real(np.fft.ifft2(fourier_shift(np.fft.fft2(v), -np.asarray(s))))


def shifts(V, R, iters=4, n0=None):
    """Shift (dy, dx) of each V[k] (sorted by |theta|) and peak height: V[k](p + s_k) ~ ref(p)."""
    ref = V[:n0 or max(3, len(V) // 20)].mean(0)
    for _ in range(iters):
        c = overlap_corr(V, ref, R)
        pk = np.array([peak(ci) for ci in c])
        sh, q = pk[:, :2], pk[:, 2]
        ref = np.mean([shift_image(V[k], sh[k]) for k in range(len(V))], 0)
    return sh, q, ref
