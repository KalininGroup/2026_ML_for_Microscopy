# Sawada segments on the Bertoni et al. 2023 test set (simulated by their code, labeled, one image each).
# 300 kV, image spans +-40 mrad on 1024 px, C1 about -2 um. one image can't fix the specimen scale s, so the fit
# gives c/s for every term and the ratio to C1 is scale-free; the scale comes from the labeled C1 (the defocus an
# operator sets). their network's predictions (pred_redux) are the comparison.
import sys; sys.path.insert(0, "align")
import numpy as np, sawada as S
from scipy.linalg import sqrtm

d = "data/bertoni_7858424/"
img = np.load(d + "img_redux.npy", mmap_mode="r", allow_pickle=False)
par = np.load(d + "par_redux.npy", allow_pickle=False)
ab = np.load(d + "ab.npy", allow_pickle=False)
pred = np.load(d + "pred_redux.npy", allow_pickle=False)
true = par * ab
N, PX = 1024, 80e-3 / 1024

# our terms C1, A1x, A1y, B2x, B2y, A2x, A2y, C3, A3x, A3y from their columns (B2 = C21/3)
IDX = [0, 3, 14, 4, 15, 5, 16, 1, 7, 18]
SC = np.array([1, 1, 1, 1 / 3, 1 / 3, 1, 1, 1, 1, 1])
# their network's 8 outputs: C10, C30, C12a, C21a, C23a, C12b, C21b, C23b
PIDX = {0: 0, 7: 1, 1: 2, 3: 3, 5: 4, 2: 5, 4: 6, 6: 7}
NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]


def measure(im, half=64, step=32, rfit=12, rmax=0.9):
    th, G = [], []
    for j in range(half, N - half, step):
        for i in range(half, N - half, step):
            tx, ty = ((i + 0.5) / N * 2 - 1) * 40e-3, ((j + 0.5) / N * 2 - 1) * 40e-3
            if np.hypot(tx, ty) > rmax * 40e-3:
                continue
            Q = S.seg_Q(im[j - half:j + half, i - half:i + half].astype(float), rfit)
            if Q is None:
                continue
            h = sqrtm(Q).real / PX
            th.append((tx, ty)); G.append((h[0, 0], h[0, 1], h[1, 1]))
    th, G = np.array(th), -np.array(G)     # C1 < 0, so H is negative definite
    Hk = S.hess(th[:, 0], th[:, 1])
    A = np.concatenate([Hk[0], Hk[1], Hk[2]])
    b = np.concatenate([G[:, 0], G[:, 1], G[:, 2]])
    u = np.ones(len(b))
    for _ in range(6):
        p, *_ = np.linalg.lstsq(A * u[:, None], b * u, rcond=None)
        r = np.abs(A @ p - b)
        s = 1.4826 * np.median(r) + 1e-12
        u = np.sqrt(np.minimum(1, 2 * s / (r + 1e-12)))
    return p / p[0]       # ratios c_k / C1


if __name__ == "__main__":
    ours, theirs, tr = [], [], []
    for n in range(len(img)):
        t = true[n, IDX] * SC
        r = measure(np.array(img[n], dtype=float))
        ours.append(r * t[0])
        tr.append(t)
        pp = pred[n] * ab[[0, 1, 3, 4, 5, 14, 15, 16]]
        theirs.append([pp[PIDX[k]] * (1 / 3 if k in (3, 4) else 1) if k in PIDX else np.nan for k in range(10)])
    ours, theirs, tr = np.array(ours), np.array(theirs), np.array(tr)
    print("term   true rms   our rms error   network rms error   (nm, C3 and A3 in um)")
    for k in range(1, 10):
        f = 1e6 if k >= 7 else 1e9
        e1 = np.sqrt(np.mean((ours[:, k] - tr[:, k])**2)) * f
        e2 = np.sqrt(np.nanmean((theirs[:, k] - tr[:, k])**2)) * f if k in PIDX else np.nan
        print(f"{NAMES[k]:4s} {np.sqrt(np.mean(tr[:, k]**2)) * f:9.2f} {e1:14.2f} {e2:16.2f}")
    np.save("align/results/exp14_ours.npy", ours)
