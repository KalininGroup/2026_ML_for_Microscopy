import importlib.util, json, math, sys
import numpy as np
from scipy import ndimage as ndi
import warnings
warnings.filterwarnings("ignore")
from factory.twin import bench

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sk = bench()
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])
px = 2.936
seed = int(sys.argv[1])
lo, hi, asp = {327: (10.0, 30.0, (1.0, 1.6)), 51: (20.0, 60.0, (1.0, 1.6))}[seed]
rng = np.random.default_rng(seed)
c0 = np.array([rng.uniform(-2e-6, 2e-6) * 1e9, rng.uniform(-2e-6, 2e-6) * 1e9])
parts_d = sk._particles("MgO_Au_ZnO_powder", c0[0] - 3500, c0[1] - 3500, c0[0] + 3500, c0[1] + 3500)
P = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], sk._aspect(p)] for p in parts_d])
n = 1024


def centre_of(d):
    r, valid = mod._flat(d, px)
    rs = ndi.gaussian_filter(r, 6.0 / px)
    # render particles (all, weighted by size) about guess centre c0; search shift by FFT correlation
    off = (A @ (P[:, :2] - c0).T).T
    col = off[:, 0] / px + (n - 1) / 2
    row = off[:, 1] / px + (n - 1) / 2
    M = 2 * n
    img = np.zeros((M, M))
    ci = np.rint(col + n // 2).astype(int)
    ri = np.rint(row + n // 2).astype(int)
    ok = (ci >= 0) & (ci < M) & (ri >= 0) & (ri < M)
    np.add.at(img, (ri[ok], ci[ok]), 1.0)
    img = ndi.gaussian_filter(img, 2.0)
    big = np.zeros((M, M)); big[n // 2:n // 2 + n, n // 2:n // 2 + n] = -rs * valid
    cc = np.fft.irfft2(np.fft.rfft2(big) * np.conj(np.fft.rfft2(img)), s=(M, M))
    sh = lambda i: i if i < M // 2 else i - M
    # restrict |shift| <= 250 px
    idx = np.arange(M); s_ = np.where(idx < M // 2, idx, idx - M)
    mask = (np.abs(s_)[:, None] <= 250) & (np.abs(s_)[None, :] <= 250)
    cc = np.where(mask, cc, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(cc)), cc.shape)
    return sh(ix), sh(iy)


def evaluate(d, label, lo_, hi_, asp_, margin=30):
    sx, sy = centre_of(d)
    off = (A @ (P[:, :2] - c0).T).T
    col = off[:, 0] / px + (n - 1) / 2 + sx
    row = off[:, 1] / px + (n - 1) / 2 + sy
    inside = (col > margin) & (col < n - margin) & (row > margin) & (row < n - margin)
    want = inside & (P[:, 2] >= lo_) & (P[:, 2] <= hi_) & (P[:, 3] >= asp_[0]) & (P[:, 3] <= asp_[1])
    wi = np.where(want)[0]
    found = mod._detect(d, px, lo_, hi_, asp_, {})
    F = [f for f in found if margin < f[0] < n - margin and margin < f[1] < n - margin]
    used = set(); tp = 0
    degs = []
    for f in F:
        for j in wi:
            if j not in used and math.hypot((col[j] - f[0]) * px, (row[j] - f[1]) * px) <= 0.5 * P[j, 2] + 5:
                used.add(j); tp += 1; degs.append((f[2], P[j, 2])); break
    pr = tp / max(len(F), 1); rc = tp / max(len(wi), 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-9)
    print("%-22s shift (%d,%d) want %3d found %3d tp %3d  P %.2f R %.2f F1 %.2f" % (label, sx, sy, len(wi), len(F), tp, pr, rc, f1))
    return col, row, F, degs



d = np.load(LAB + 'F_s%d_dz-1500.npy' % seed)
sx, sy = centre_of(d)
off = (A @ (P[:, :2] - c0).T).T
col = off[:, 0] / px + (n - 1) / 2 + sx
row = off[:, 1] / px + (n - 1) / 2 + sy
r, valid = mod._flat(d, px)
s_ = max(0.8, mod._smooth_nm(lo) / px)
rs = ndi.gaussian_filter(r, s_)
sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid])))
z = rs / sig
ncell = valid.sum() / (4 * math.pi * s_ * s_)
print("zreq", mod._zmin_req(ncell), "sig", sig)
r1 = ndi.gaussian_filter(r, max(1.0, 2.0 / px))
rows = []
for j in range(len(P)):
    if not (60 < col[j] < n - 60 and 60 < row[j] < n - 60): continue
    if not (lo <= P[j, 2] <= hi and asp[0] <= P[j, 3] <= asp[1]): continue
    ys, xs = int(round(row[j])), int(round(col[j]))
    zz = z[ys - 3:ys + 4, xs - 3:xs + 4]
    iy, ix = np.unravel_index(np.argmin(zz), zz.shape)
    sz = mod._size_radial(r1, px, xs - 3 + ix, ys - 3 + iy, hi)
    rows.append((P[j, 2], zz.min(), sz if sz is not None else -1))
R = np.array(rows)
print("n wanted in image", len(R))
print("frac z<-zreq %.2f ; frac size None %.2f" % (np.mean(R[:, 1] < -mod._zmin_req(ncell)), np.mean(R[:, 2] < 0)))
for a, b in ((10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 90)):
    q = (R[:, 0] >= a) & (R[:, 0] < b)
    if q.any():
        ok = R[q & (R[:, 2] > 0)]
        print("true %2d-%2d n %3d  median z %.1f  frac z<-zreq %.2f  size median %.1f  frac size>=lo %.2f" % (a, b, q.sum(), np.median(R[q, 1]), np.mean(R[q, 1] < -mod._zmin_req(ncell)), np.median(ok[:, 2]) if len(ok) else -1, np.mean(ok[:, 2] >= lo) if len(ok) else -1))
