# exp37: aberrations of the real Themis from the whole 4D-STEM scan at once (parallax / tilt-corrected BF,
# the ptychography-family method of py4DSTEM's "parallax" reconstruction).
# Every detector pixel theta is a bright-field image of the specimen, shifted by grad W(theta) / scan step.
# exp34 measured shadow shifts between neighbouring frames over a 6x6 block of positions; here each shift is
# read from a 200x200 image, so the full scan (40000 frames) feeds every number. The shift does not depend
# on the source size (a finite source blurs each virtual image, it does not move it), which is the same
# commuting argument that made probe shifts survive a real gun in exp33.
# Same geometry as exp34: detector frame is the reference, scan -> detector is a rotation Q (one value for
# the instrument), coefficients from linear least squares on M.grad.
# usage: python align/exp37_wz_parallax.py <.prz>
import sys, os, zipfile, struct, ast
sys.path.insert(0, "align")
import numpy as np, measure as M, xcorr
from scipy.ndimage import gaussian_filter

path = sys.argv[1]
z = zipfile.ZipFile(path); info = z.getinfo("data.npy")
with open(path, "rb") as f:
    f.seek(info.header_offset); h = f.read(30); n, e = struct.unpack("<HH", h[26:30])
    start = info.header_offset + 30 + n + e; f.seek(start); pre = f.read(10)
    hl = struct.unpack("<H", pre[8:10])[0]; hdr = ast.literal_eval(f.read(hl).decode())
d = np.memmap(path, dtype=hdr["descr"], mode="r", offset=start + 10 + hl, shape=hdr["shape"])
S = hdr["shape"][0]

ND = hdr["shape"][2]
if "10629667" in path:
    # second Weizmann record (carbon, 200 kV, 128x128 scan, 512 px detector, camera length 29.5 mm). No scan
    # step in the metadata: STEP = 1, so lengths come out in scan steps; a tilt angle (height change per
    # unit lateral distance) does not need it
    K, STEP, BIN = 75e-6 / 0.0295, 1.0, 8
    tag = "_w2_" + path.replace("\\", "/").split("/")[-2]
else:
    K, STEP, BIN = 75e-6 / 0.115, 7.06, 4
    tag = "" if "NonFiltered" in path else "_zlp"


def binned():
    """(S, S, 64, 64) detector-binned stack, cached; one sequential pass over the 10 GB file."""
    fn = f"align/results/exp37_bin{BIN}{tag}.npy"
    if os.path.exists(fn):
        return np.load(fn, mmap_mode="r")
    out = np.zeros((S, S, ND // BIN, ND // BIN), np.float32)
    for i in range(S):
        out[i] = np.asarray(d[i]).reshape(S, ND // BIN, BIN, ND // BIN, BIN).sum((2, 4))
    np.save(fn, out)
    return out


def virtual(B, cen, rad, rows, cols):
    """Virtual BF images for binned pixels inside 0.9 of the disc, high-passed, sorted by |theta|."""
    yy, xx = np.indices(B.shape[2:])
    py, px = (yy + 0.5) * BIN - 0.5, (xx + 0.5) * BIN - 0.5
    r = np.hypot(px - cen[0], py - cen[1])
    sel = np.argsort(r[r < 0.9 * rad])
    ys, xs = yy[r < 0.9 * rad][sel], xx[r < 0.9 * rad][sel]
    sub = np.asarray(B[rows, cols])
    V = sub[:, :, ys, xs].transpose(2, 0, 1).astype(float)
    V = np.array([v - gaussian_filter(v, 12) for v in V])
    th = np.column_stack([(px[ys, xs] - cen[0]) * K, (py[ys, xs] - cen[1]) * K])
    return V, th


def fit(sh, th, w, rot, mirror):
    """Coefficients (A) and rms residual (A): Q (dx, dy) STEP = grad W(theta) + const."""
    Q = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]) @ (np.diag([1, -1]) if mirror else np.eye(2))
    s = (Q @ (sh[:, ::-1].T * STEP))
    G = M.grad(th[:, 0], th[:, 1])
    n = len(th); nc = G.shape[-1]
    A = np.zeros((2 * n, nc + 2)); A[:n, :nc] = G[0]; A[n:, :nc] = G[1]; A[:n, nc] = 1; A[n:, nc + 1] = 1
    b = np.concatenate([s[0], s[1]]); ww = np.concatenate([w, w])
    u = np.ones(len(b))
    for _ in range(6):
        # Huber reweighting: a few pixels lock onto the wrong peak in the 100x100 quadrants
        c, *_ = np.linalg.lstsq(A * (ww * np.sqrt(u))[:, None], b * ww * np.sqrt(u), rcond=None)
        r = np.abs(A @ c - b); sc = 1.4826 * np.median(r) + 1e-12
        u = np.minimum(1, 2 * sc / (r + 1e-12))
    return c[:nc], float(1.4826 * np.median(np.abs(A @ c - b)))


def joint(shs, th, ws, mirror):
    tot = lambda rot: sum(fit(sh, th, w, rot, mirror)[1] ** 2 for sh, w in zip(shs, ws))
    rot = min(np.radians(np.arange(0, 360, 1.0)), key=tot)
    rot = min(rot + np.radians(np.arange(-1, 1.001, 0.02)), key=tot)
    return rot, [fit(sh, th, w, rot, mirror) for sh, w in zip(shs, ws)]


def fmt(c):
    return ("C1 {C1:7.2f} nm  A1 {A1:5.2f} nm @{A1a:6.1f}  B2 {B2:6.1f} nm @{B2a:6.1f}  A2 {A2:6.1f} nm @{A2a:6.1f}  "
            "C3 {C3:6.2f} um  A3 {A3:5.2f} um @{A3a:6.1f}").format(**M.to_ab(c))


if __name__ == "__main__":
    B = binned()
    m = np.asarray(B[80:120:4, 80:120:4]).sum((0, 1))
    y, x = np.indices(m.shape); wd = m > 0.5 * m.max()
    cen = ((x[wd].mean() + 0.5) * BIN - 0.5, (y[wd].mean() + 0.5) * BIN - 0.5); rad = np.sqrt(wd.sum() / np.pi) * BIN
    print(f"{tag or 'unfiltered'}: disc center {cen[0]:.1f},{cen[1]:.1f} px, radius {rad:.1f} px", flush=True)
    regions = {"full": (slice(0, S), slice(0, S)), "q00": (slice(0, 100), slice(0, 100)), "q01": (slice(0, 100), slice(100, 200)),
               "q10": (slice(100, 200), slice(0, 100)), "q11": (slice(100, 200), slice(100, 200))}
    out = {}
    for name, (rs, cs) in regions.items():
        V, th = virtual(B, cen, rad, rs, cs)
        sh, q, ref = xcorr.shifts(V, 16)
        out[name] = (sh, q, ref)
        print(f"{name}: {len(V)} pixels, max shift {np.abs(sh).max():.2f} scan px, median match {np.median(q):.3f}", flush=True)
    names = list(regions)
    np.savez(f"align/results/exp37_shifts{tag}.npz", th=th, **{f"sh_{k}": out[k][0] for k in names},
             **{f"q_{k}": out[k][1] for k in names}, **{f"ref_{k}": out[k][2] for k in names})
    for mirror in (False, True):
        rot, fits = joint([out[k][0] for k in names], th, [np.clip(out[k][1], 0, None) for k in names], mirror)
        print(f"mirror {mirror}: shared rot {np.degrees(rot):.2f} deg, rms {[round(r, 3) for c, r in fits]} A", flush=True)
        for k, (c, r) in zip(names, fits):
            print(f"   {k:5s} {fmt(c)}", flush=True)
        np.save(f"align/results/exp37_coeffs_mirror{int(mirror)}{tag}.npy", np.array([c for c, r in fits]))
