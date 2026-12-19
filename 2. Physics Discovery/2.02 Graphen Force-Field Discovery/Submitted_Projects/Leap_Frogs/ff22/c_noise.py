"""Noise reference for Task B: frame-to-frame displacement of pristine-like C atoms, measured with exactly the Si pipeline
(si_refine.py): Gaussian refinement on the raw image, registration to frame 0, local median shift of C atoms 2.2-8 Å around.
C atoms far from Si do not jump at 100 kV (E_max 20.1 eV < E_d 21 eV), so this is the empirical noise distribution
(localisation + registration) for the Si mixture model. Output c_noise.npz: frame, dx, dy, d (Å), d_si (Å to nearest Si)."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from common import load, PX
from si_refine_lib import fit_blob, local_shift

N_PER_FRAME = int(__import__("os").environ.get("NPF", 200)); RMIN_SI = 5.0  # Å from any Si
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]; rng = np.random.default_rng(0)
NF = int(__import__("os").environ.get("NFRAMES", len(F)))
def refined(img, t, i):  # refined, registered position (Å) of atom i in frame t, or None
    res = fit_blob(img, F[t][i, :2])
    return None if res is None or res[0] is None else np.r_[res[0] * PX, 1] @ to0[t]
out = []
for t in range(NF - 1):
    img0, img1 = gaussian_filter(S[t], 0.7), gaussian_filter(S[t + 1], 0.7)
    si = R[t][cls[t] == 1]; tsi = cKDTree(si) if len(si) else None
    cand = []
    for i in np.where(cls[t] == 0)[0]:
        nb = [j for j in trees[t].query_ball_point(R[t][i], 2.0) if j != i]
        dsi = tsi.query(R[t][i])[0] if tsi else 99.0
        if len(nb) == 3 and all(cls[t][j] == 0 for j in nb) and dsi > RMIN_SI and len(trees[t].query_ball_point(R[t][i], 3.2)) >= 10:
            cand.append((i, dsi))
    for n in rng.permutation(len(cand))[:N_PER_FRAME]:
        i, dsi = cand[n]; p = refined(img0, t, i)
        if p is None: continue
        sh = local_shift(R, cls, trees, t, p)
        if sh is None: continue
        dd, j = trees[t + 1].query(p + sh)
        if dd > 1.0 or cls[t + 1][j] != 0: continue
        q = refined(img1, t + 1, j)
        if q is None: continue
        dx, dy = q - (p + sh); out.append((t, dx, dy, np.hypot(dx, dy), dsi))
    print(t, len(out), flush=True)
a = np.array(out)
np.savez_compressed("c_noise.npz", frame=a[:, 0].astype(int), dx=a[:, 1], dy=a[:, 2], d=a[:, 3], d_si=a[:, 4])
sx = np.sqrt(np.mean(np.r_[a[:, 1], a[:, 2]] ** 2)); q = np.percentile(a[:, 3], [50, 90, 99, 99.9])
print(f"n={len(a)}  sigma per coordinate (rms) {sx:.3f} Å; Rayleigh median would be {1.1774*sx:.3f} Å")
print("d percentiles 50/90/99/99.9:", q.round(3), " frac > 0.5 Å: %.4f, > 1.1 Å: %.4f" % ((a[:, 3] > 0.5).mean(), (a[:, 3] > 1.1).mean()))
