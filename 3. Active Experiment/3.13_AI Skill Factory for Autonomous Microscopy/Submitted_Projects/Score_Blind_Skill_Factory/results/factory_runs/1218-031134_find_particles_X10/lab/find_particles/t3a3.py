import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
PIX = 2.936


def feat(a):
    a = np.asarray(a, float)
    bg = ndi.gaussian_filter(a, 25, mode="nearest")
    c = a / bg - 1.0
    sm = ndi.gaussian_filter(c, 1.2)
    s = 1.4826 * np.median(np.abs(sm - np.median(sm)))
    f = np.clip(-sm / s - 2.0, 0, 10.0)
    return f


def xcorr(ref, mov, pred=None, search=None):
    """shift (dx, dy) in px: feature at x in mov appears at x+shift in ref. normalised cross-correlation via FFT
    with overlap normalisation."""
    h, w = ref.shape
    H, W = 2 * h, 2 * w
    r = ref - ref.mean(); m = mov - mov.mean()
    rp = np.zeros((H, W)); mp = np.zeros((H, W)); op = np.zeros((H, W)); op2 = np.zeros((H, W))
    rp[:h, :w] = r; mp[:h, :w] = m
    ones = np.ones((h, w))
    F = np.fft.rfft2
    I = lambda x: np.fft.irfft2(x, s=(H, W))
    # cross-correlation: C[s] = sum_x ref(x+s) mov(x)
    C = I(F(rp) * np.conj(F(mp)))
    # overlap counts and local sums for normalisation
    on = np.zeros((H, W)); on[:h, :w] = 1
    N = I(F(on) * np.conj(F(on)))
    sr = I(F(rp) * np.conj(F(on)))        # sum of ref over overlap region for shift s (the ref part)
    sm_ = I(F(on) * np.conj(F(mp)))
    rr = I(F(rp ** 2) * np.conj(F(on)))
    mm = I(F(on) * np.conj(F(mp ** 2)))
    num = C - sr * sm_ / np.maximum(N, 1)
    den = np.sqrt(np.maximum(rr - sr ** 2 / np.maximum(N, 1), 1e-9) * np.maximum(mm - sm_ ** 2 / np.maximum(N, 1), 1e-9))
    ncc = num / den
    ncc[N < 0.1 * h * w] = -1
    # shifts index: C[s] with s in [-(w-1), w-1]; wrap negative
    return ncc


def best_shift(ref, mov):
    ncc = xcorr(ref, mov)
    H, W = ncc.shape
    iy, ix = np.unravel_index(np.argmax(ncc), ncc.shape)
    sc = ncc[iy, ix]
    dy = iy if iy < H // 2 else iy - H
    dx = ix if ix < W // 2 else ix - W
    # second best away from the peak
    n2 = ncc.copy()
    n2[max(0, iy - 8):iy + 9, max(0, ix - 8):ix + 9] = -1
    n2[(iy - 8) % H:(iy + 9) % H or None, :] = n2[(iy - 8) % H:(iy + 9) % H or None, :]
    return dx, dy, sc


if __name__ == "__main__":
    ref = feat(np.load(LAB + "t3e1_ref.npy"))
    truth = {(1000, 0): (816.6, -0.0098), (0, 1000): (27.99, 731.3), (-1000, 0): (-688.8, -25.4), (0, -1000): (187.1, -579.1), (1500, 1500): (1358.2, 1283.4)}
    for k, (tx, ty) in truth.items():
        mv = feat(np.load(LAB + "t3e1_%d_%d.npy" % k))
        dx, dy, sc = best_shift(ref, mv)
        print(k, "true centre shift px", round(tx / PIX, 1), round(ty / PIX, 1), " found shift px", dx, dy, "score", round(float(sc), 3))
