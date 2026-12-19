"""Were the images made by a program, and what do the two label colours mean? python check_data.py WORKERS  -> text on the screen
1. Lattice of every image: pitch, direction, number of sites. A simulation repeats them exactly; a recorded series rarely does.
2. Checkerboard: power of the pattern that changes sign at every pixel, against its neighbours in the Fourier transform. Neural image generators leave it; a detector does not.
3. Seams: step of brightness across rows and columns 256, 512 and 768, against all other rows and columns. A network that works on 256 x 256 tiles leaves them.
4. Depth of the shadow (1 = typical) and nearest atom, for each label colour, on completely read images."""
import sys
import numpy as np
from multiprocessing import Pool
from PIL import Image
from scan import *


def seams(I):
    """Mean step of brightness (two cells after minus two cells before) at every row and every column, in segments of 64 pixels."""
    S = np.full((2, N), np.nan); w = 28
    for a, A in enumerate((I, I.T)): c = np.vstack([np.zeros((1, 16)), np.cumsum(A.reshape(N, 16, 64).mean(2), 0)]); k = np.arange(w, N - w); S[a, k] = np.abs(c[k + w] - 2 * c[k] + c[k - w]).mean(1) / w
    return S


def one(i):
    I, d = load(i); F = np.abs(np.fft.fft2(I - I.mean())) ** 2; h = N // 2; near = np.r_[F[h-12:h-2, h-12:h-2].ravel(), F[h+3:h+13, h+3:h+13].ravel()]
    x, a, e, l, s = detect(I, np.ones((N, N), bool), PAR); w = sites(s["G"], s["u"], s["w"]); col = np.array(Image.open(D / f"label/{i}.png").convert("RGB")); q = np.clip(d.round().astype(int), 0, N - 1); green = col[q[:, 0], q[:, 1], 1] > 128
    (ds, k), (dw, _) = cKDTree(x).query(d), cKDTree(w).query(d); g = np.sort(np.linalg.norm(s["G"], axis=1)); return F[h, h] / np.median(near), 1 / g[0], 1 / g[1], np.degrees(np.arctan2(*s["G"][0])) % 60, len(x), green, ds, dw, a[k], seams(I)


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as p: R = p.map(one, range(1, 108), chunksize=1)
    A = np.array([r[:5] for r in R]); print("images", len(R)); print("pitch of the rows, pixels: %.3f to %.3f; direction, distance from a multiple of 30 degrees: %.3f to %.3f; selenium sites per image: %s" % (A[:, 1:3].min(), A[:, 1:3].max(), np.abs((A[:, 3] + 15) % 30 - 15).min(), np.abs((A[:, 3] + 15) % 30 - 15).max(), np.unique(A[:, 4].astype(int)).tolist()))
    print("checkerboard power against its neighbours: median %.0f, smallest %.1f" % (np.median(A[:, 0]), A[:, 0].min()))
    S = np.mean([r[9] for r in R], 0); t = np.array([256, 512, 768]); far = [k for k in range(28, N - 28) if np.abs(t - k).min() > 30]
    print("step of brightness at rows 256, 512, 768: %s, other rows %.2f to %.2f; at columns: %s, other columns %.2f to %.2f" % (S[0, t].round(2).tolist(), S[0, far].min(), S[0, far].max(), S[1, t].round(2).tolist(), S[1, far].min(), S[1, far].max()))
    g, ds, dw, a = (np.concatenate([r[k] for r in R]) for k in range(5, 9))
    for name, m in (("blue", ~g), ("green", g)): se, w = m & (ds <= 5), m & (dw <= 5); print(f"{name}: {m.sum()} defects; on selenium {se.sum()}, depth median {np.median(a[se]):.2f}, 5-95 % {np.quantile(a[se], [.05, .95]).round(2).tolist()}; on tungsten {w.sum()}; elsewhere {(m & (ds > 5) & (dw > 5)).sum()}")
