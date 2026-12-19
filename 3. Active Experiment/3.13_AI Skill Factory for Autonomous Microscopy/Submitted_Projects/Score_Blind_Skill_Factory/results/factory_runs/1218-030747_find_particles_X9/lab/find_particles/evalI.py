import importlib.util, json, math, sys
import numpy as np
from scipy import ndimage as ndi
import warnings
warnings.filterwarnings("ignore")
from factory.twin import bench

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sk = bench()
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try2/skill.py")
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
found = mod._detect(d, px, lo, 4000.0, (0.0, 100.0), {})

from skimage import measure
r, valid = mod._flat(d, px)
def size2(cx, cy, sig_nm):
    r1 = ndi.gaussian_filter(r, sig_nm / px)
    r2 = ndi.gaussian_filter(r, 2.0 / px * 1.5)
    x0, y0 = int(round(cx)), int(round(cy))
    w = int(60 / px)
    ys, xs = slice(max(y0 - w, 0), y0 + w + 1), slice(max(x0 - w, 0), x0 + w + 1)
    sub1, sub2 = r1[ys, xs], r2[ys, xs]
    yy, xx = np.mgrid[ys.start:ys.start + sub1.shape[0], xs.start:xs.start + sub1.shape[1]]
    near = np.hypot(yy - cy, xx - cx) <= 5.0 / px
    if not near.any(): return None
    depth = sub2[near].min()
    if depth >= 0: return None
    lab = measure.label(sub1 < 0.5 * depth, connectivity=1)
    l = lab[near & (lab > 0)]
    if l.size == 0: return None
    k = np.bincount(l).argmax()
    A_ = (lab == k).sum() * px * px
    return 1.05 * math.sqrt(4 * A_ / math.pi)
for sig_nm in (1.5, 2.5):
    rows = []
    for f in found:
        dd = np.hypot((col - f[0]) * px, (row - f[1]) * px)
        j = int(np.argmin(dd))
        if dd[j] <= 0.5 * P[j, 2] + 5:
            s2 = size2(f[0], f[1], sig_nm)
            if s2 is not None:
                rows.append((P[j, 2], s2, P[j, 3], f[3]))
    R = np.array(rows)
    print('--- second-stage size, sigma %.1f nm, n %d' % (sig_nm, len(R)))
    for a, b in ((0, 6), (6, 8), (8, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 200)):
        q = (R[:, 0] >= a) & (R[:, 0] < b)
        if q.any():
            print('true deq %3d-%3d: n %3d measured median %5.1f  (p10 %5.1f p90 %5.1f)' % (a, b, q.sum(), np.median(R[q, 1]), np.percentile(R[q, 1], 10), np.percentile(R[q, 1], 90)))
