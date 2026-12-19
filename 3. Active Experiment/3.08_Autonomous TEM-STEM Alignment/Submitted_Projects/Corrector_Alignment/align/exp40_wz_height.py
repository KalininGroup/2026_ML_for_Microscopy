# exp40: local defocus over the Weizmann scan, parallax per tile. exp37 found one quadrant ~9 nm lower in C1
# in both files; if that is the specimen (double-layer foil at two heights), a finer map should follow the
# foil edges seen in the corrected image, not the quadrant grid. Scan rotation fixed at the full-field value.
# usage: python align/exp40_wz_height.py <.prz> NT
import sys; sys.path.insert(0, "align")
import numpy as np, xcorr, measure as M
import exp37_wz_parallax as X

NT = int(sys.argv[2]); T = X.S // NT
B = X.binned()
m = np.asarray(B[80:120:4, 80:120:4]).sum((0, 1))
y, x = np.indices(m.shape); wd = m > 0.5 * m.max()
cen = ((x[wd].mean() + 0.5) * X.BIN - 0.5, (y[wd].mean() + 0.5) * X.BIN - 0.5); rad = np.sqrt(wd.sum() / np.pi) * X.BIN
rot = np.radians(267.08 if not X.tag else 267.84)
cfull = np.load(f"align/results/exp37_coeffs_mirror0{X.tag}.npy")[0]


def fit_c1(sh, th, w):
    """Local C1 only (plus the two offsets), the other terms held at the full-field fit: the 10-term fit
    on 25x25 tiles gave C1 from -25 to 70 nm and the two files disagreed tile by tile."""
    Q = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    s = Q @ (sh[:, ::-1].T * X.STEP)
    G = M.grad(th[:, 0], th[:, 1]); n = len(th)
    rest = np.concatenate([G[0][:, 1:] @ cfull[1:], G[1][:, 1:] @ cfull[1:]])
    A = np.zeros((2 * n, 3)); A[:n, 0] = G[0][:, 0]; A[n:, 0] = G[1][:, 0]; A[:n, 1] = 1; A[n:, 2] = 1
    b = np.concatenate([s[0], s[1]]) - rest; ww = np.sqrt(np.concatenate([w, w])); u = np.ones(len(b))
    for _ in range(6):
        cc, *_ = np.linalg.lstsq(A * (ww * np.sqrt(u))[:, None], b * ww * np.sqrt(u), rcond=None)
        r = np.abs(A @ cc - b); sc = 1.4826 * np.median(r) + 1e-12; u = np.minimum(1, 2 * sc / (r + 1e-12))
    c = cfull.copy(); c[0] = cc[0]
    return c, float(sc)


C1 = np.zeros((NT, NT)); A1 = np.zeros((NT, NT)); rms = np.zeros((NT, NT)); res = []
for i in range(NT):
    for j in range(NT):
        V, th = X.virtual(B, cen, rad, slice(i * T, (i + 1) * T), slice(j * T, (j + 1) * T))
        sh, q, _ = xcorr.shifts(V, 10)
        c, r = fit_c1(sh, th, np.clip(q, 0, None))
        C1[i, j] = c[0] / 10; A1[i, j] = M.to_ab(c)["A1"]; rms[i, j] = r; res.append(c)
        print(f"tile {i},{j}: C1 {C1[i, j]:6.2f} nm  A1 {A1[i, j]:5.2f} nm  rms {r:.2f} A  match {np.median(q):.2f}", flush=True)
np.savez(f"align/results/exp40_height{NT}{X.tag}.npz", C1=C1, A1=A1, rms=rms, c=np.array(res))
print("C1 map (nm):"); print(np.round(C1, 1))
