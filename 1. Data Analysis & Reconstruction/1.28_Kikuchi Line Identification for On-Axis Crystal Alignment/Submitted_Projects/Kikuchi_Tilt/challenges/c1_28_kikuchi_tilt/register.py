"""Tilt from one pattern: the whole band star is registered (masked normalised correlation) to a reference star.

The reference starts from the single most symmetric frame, whose pole is found by convergence (pole.py), and is then the mean of
the other registered frames (the frame under test never enters its own reference). Pole position -> (alpha, beta) is one affine map,
evaluated leaving one tilt setting out."""
import sys
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, shift as move
from data import frames
from pole import flatten, find

N, REACH = 512, 170
fft, ifft = (lambda a: np.fft.rfft2(a, (2 * N, 2 * N))), (lambda a: np.fft.irfft2(a, (2 * N, 2 * N)))


def prepare(img):
    d, w, b = flatten(img); d = gaussian_filter(d, 1.)
    y, x = np.indices(d.shape); r = np.hypot(y - b[1], x - b[0])
    lim = 47 if gaussian_filter(img, 2)[(r > 62) & (r < 75)].mean() < 12 else 150          # selected-area aperture in: only its inside
    m = w * (r < lim) * ((r < 24) | ((r > 41) & (lim > 50)) | ((r > 37) & (r < 46)))         # skip the edge of the direct disc
    sd = np.sqrt((d * d * m).sum() / m.sum()); return np.clip(d / sd, -2, 2), m, np.array(b), lim < 100


def ncc(d, m, T, M):
    """Correlation for every shift of (T, M) over (d, m). Shifts are circular indices."""
    FT, FM, FD, Fm = np.conj(fft(T * M)), np.conj(fft(M)), fft(d * m), fft(m)
    n = ifft(Fm * FM) + 1e-6
    a, b = ifft(FD * FM) / n, ifft(Fm * FT) / n
    c = ifft(fft(d * m) * FT) / n - a * b
    va = ifft(fft(d * d * m) * FM) / n - a * a; vb = ifft(Fm * np.conj(fft(T * T * M))) / n - b * b
    z = c / np.sqrt(np.maximum(va, 1e-3) * np.maximum(vb, 1e-3)); z = z * np.sqrt(np.clip(n / n.max(), 0, 1))
    k = np.r_[0:REACH, 2 * N - REACH:2 * N]; z = np.fft.fftshift(z[np.ix_(k, k)]); return z


def locate(d, m, T, M, pt):
    z = ncc(d, m, T, M); i, j = np.unravel_index(z.argmax(), z.shape)
    q = z[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]; s = [0., 0.]
    if q.shape == (3, 3):
        s = [(q[2, 1] - q[0, 1]) / 2 / max(2 * q[1, 1] - q[2, 1] - q[0, 1], 1e-6), (q[1, 2] - q[1, 0]) / 2 / max(2 * q[1, 1] - q[1, 2] - q[1, 0], 1e-6)]
    y, x = np.indices(z.shape); far = np.hypot(y - i, x - j) > 15
    return pt + [j + np.clip(s[1], -.5, .5) - REACH, i + np.clip(s[0], -.5, .5) - REACH], z.max(), z.max() / z[far].max()


def reference(P, poles, use, at):
    num, den = np.zeros((N, N)), np.zeros((N, N))
    for k in use:
        d, m = P[k][:2]; v = (at - poles[k])[::-1]
        num += move(d * m, v, order=1); den += move(m, v, order=1)
    return num / (den + .3), np.sqrt(den)


if __name__ == "__main__":
    F = frames("../../data/1.28"); P = [prepare(f["img"]) for f in F]; ap = np.array([p[3] for p in P])
    ref = max((k for k in range(len(F)) if not ap[k]), key=lambda k: find(F[k]["img"], 60)[3] if k in (0, 10, 11, 14, 15) else 0)
    at = find(F[ref]["img"], 60)[0]; print("reference", F[ref]["name"], "pole", at)
    T, M = P[ref][:2]; R = [locate(*p[:2], T, M, at) for p in P]
    for it in range(3):
        poles = [r[0] for r in R]
        new = []
        for k in range(len(F)):
            use = [j for j in range(len(F)) if not ap[j] and R[j][2] > 1.25 and F[j]["tilt"] != F[k]["tilt"]]
            new.append(locate(*P[k][:2], *reference(P, poles, use, at), at))
        R = new
    pole = np.array([r[0] - p[2] for r, p in zip(R, P)]); conf = np.array([r[2] for r in R]); cc = np.array([r[1] for r in R])
    tilt = np.array([f["tilt"] or (np.nan, np.nan) for f in F])
    ok = np.isfinite(tilt[:, 0]); A = np.c_[pole, np.ones(len(F))]
    inl = ok & ~ap
    for _ in range(10):                                                                     # robust affine fit
        W, *_ = np.linalg.lstsq(A[inl], tilt[inl], rcond=None); e = np.linalg.norm(A @ W - tilt, axis=1); s = np.median(e[ok & ~ap]) * 1.48
        inl = ok & ~ap & (e < max(4 * s, .15))
    print("degrees per pixel", np.round(W[:2], 4).tolist(), "zone axis at alpha, beta", np.round(W[2], 2))
    for k, f in enumerate(F):
        keep = inl & ~(np.abs(tilt - tilt[k]).sum(1) < 1e-6); Wk, *_ = np.linalg.lstsq(A[keep], tilt[keep], rcond=None); p = A[k] @ Wk
        f["pred"] = p; print(f["name"][:9], "aperture" if ap[k] else "        ", f["tilt"], "->", np.round(p, 2), "err %.2f" % np.linalg.norm(p - tilt[k]), "pole", np.round(pole[k], 1), "ncc %.2f ratio %.2f" % (cc[k], conf[k]), "" if inl[k] or ap[k] else "OUTLIER")
    e = np.array([np.linalg.norm(f["pred"] - t) for f, t in zip(F, tilt)]); print("full frames: median error %.3f deg, consistent %d/%d" % (np.nanmedian(e[ok & ~ap]), inl.sum(), (ok & ~ap).sum()), "| aperture frames median %.2f" % np.nanmedian(e[ap]))
    tiles = []
    for k, f in enumerate(F):
        y = cv2.cvtColor(np.clip(P[k][0] * 60 + 128, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); cv2.circle(y, tuple(int(a) for a in np.round(R[k][0])), 7, (0, 0, 255), 2)
        y = y[96:416, 96:416].copy(); cv2.putText(y, str(f["tilt"]), (4, 20), 0, .6, (0, 255, 255), 2); tiles.append(y)
    while len(tiles) % 7: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite("../../outputs/1.28/registered.png", np.vstack([np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)]))
