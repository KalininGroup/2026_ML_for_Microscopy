# exp34: aberrations of a real Themis from probe-shift local magnification (Weizmann 17041454, open data).
# One scan step (7.06 A) moves the shadow by ~16 px. Per patch we accumulate the cross-power spectrum of
# frame pairs one step apart over a block of scan positions (5 counts/px per frame: single pairs correlate
# 0.01), then read the shift. Geometric optics: grad W(th1) - grad W(th2) = s, s the probe step in the
# specimen frame. The scan frame is rotated and mirrored against the detector (exp19), so s = Q (step, 0)
# with Q a rotation (and possibly a mirror) found by grid search on the fit residual.
# Detector angle per pixel from the metadata: 75 um pixels at 0.115 m camera length = 0.652 mrad/px. If the
# real camera length differs, every coefficient scales (C1 by k^-2, B2 by k^-3, C3 by k^-4), so absolute
# values carry that caveat; the check that does not depend on it is agreement between scan blocks.
# usage: python align/exp34_wz_probe_shift.py <ELA_NonFiltered_DoubleLayer.prz>
import sys, zipfile, struct, ast
sys.path.insert(0, "align")
import numpy as np, measure as M
from scipy.ndimage import gaussian_filter

path = sys.argv[1]
z = zipfile.ZipFile(path); info = z.getinfo("data.npy")
with open(path, "rb") as f:
    f.seek(info.header_offset); h = f.read(30); n, e = struct.unpack("<HH", h[26:30])
    start = info.header_offset + 30 + n + e; f.seek(start); pre = f.read(10)
    hl = struct.unpack("<H", pre[8:10])[0]; hdr = ast.literal_eval(f.read(hl).decode())
d = np.memmap(path, dtype="<f4", mode="r", offset=start + 10 + hl, shape=hdr["shape"])

K = 75e-6 / 0.115   # rad per detector px
STEP = 7.06         # A
HALF, GSTEP = 32, 16
SM = 3.0  # px; exp19 needed 3 px to see the shadow through the shot noise


def frame(i, j):
    return gaussian_filter(np.asarray(d[i, j], float), SM)


def disc_center():
    m = sum(np.asarray(d[i, j], float) for i in range(80, 120, 8) for j in range(80, 120, 8))
    y, x = np.indices(m.shape); w = m > 0.5 * m.max()
    return (x[w].mean(), y[w].mean()), np.sqrt(w.sum() / np.pi)


def block_shifts(r0, c0, B, cen, rad):
    """Per-patch shift (px) for a +1 step along scan columns (dj) and rows (di), summed cross power."""
    pts = [(i, j) for j in range(HALF, 256 - HALF, GSTEP) for i in range(HALF, 256 - HALF, GSTEP)
           if np.hypot(i - cen[1], j - cen[0]) < 0.8 * rad]
    win = np.outer(np.hanning(2 * HALF), np.hanning(2 * HALF))
    acc = {k: {p: 0 for p in pts} for k in ("dj", "di")}
    # the mean frame over the block is the static part (aperture edge, detector pattern); left in, it pins
    # every correlation peak at zero shift
    F = {(i, j): frame(i, j) for i in range(r0, r0 + B + 1) for j in range(c0, c0 + B + 1)}
    st = sum(F.values()) / len(F)
    F = {q: v - st for q, v in F.items()}
    for i in range(r0, r0 + B):
        for j in range(c0, c0 + B):
            a = F[(i, j)]
            for k, b in (("dj", F[(i, j + 1)]), ("di", F[(i + 1, j)])):
                for (py, px) in pts:
                    A = np.fft.fft2((a[py - HALF:py + HALF, px - HALF:px + HALF] - a.mean()) * win)
                    Bf = np.fft.fft2((b[py - HALF:py + HALF, px - HALF:px + HALF] - b.mean()) * win)
                    acc[k][(py, px)] = acc[k][(py, px)] + A * np.conj(Bf)
    out = {}
    for k in acc:
        rows = []
        for (py, px), X in acc[k].items():
            # plain cross-correlation: whitening (phase correlation) weighted the noise-only high frequencies
            cc = np.fft.fftshift(np.real(np.fft.ifft2(X)))
            cc = cc / (np.sqrt(np.abs(X).sum()) + 1e-12)
            m = np.unravel_index(np.argmax(cc), cc.shape)
            # parabolic subpixel
            def sub(v, i):
                return 0.5 * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2 * v[i] + v[i + 1]) if 0 < i < len(v) - 1 else 0
            sy = m[0] + sub(cc[:, m[1]], m[0]) - HALF; sx = m[1] + sub(cc[m[0], :], m[1]) - HALF
            q = cc[m] / (np.abs(cc).sum() / cc.size * 50)
            # feature at p in a sits at p - (sx, sy)?? phase-corr of A conj(B) peaks at the shift taking b to a
            rows.append((px, py, -sx, -sy, cc[m]))
        out[k] = np.array(rows)
    return out


def fit(sh, cen, rot, mirror):
    """Coefficients (A) given the scan-to-specimen rotation (rad) and mirror; returns c and rms residual (A)."""
    Q = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]) @ (np.diag([1, -1]) if mirror else np.eye(2))
    A, b, w = [], [], []
    for k, s in (("dj", Q @ [STEP, 0]), ("di", Q @ [0, STEP])):
        r = sh[k]
        t1 = np.column_stack([(r[:, 0] - cen[0]) * K, (r[:, 1] - cen[1]) * K])
        t2 = t1 + r[:, 2:4] * K
        G = M.grad(t1[:, 0], t1[:, 1]) - M.grad(t2[:, 0], t2[:, 1])
        A.append(np.concatenate([G[0], G[1]])); b.append(np.concatenate([np.full(len(r), s[0]), np.full(len(r), s[1])]))
        w.append(np.concatenate([r[:, 4], r[:, 4]]))
    A, b, w = np.concatenate(A), np.concatenate(b), np.sqrt(np.clip(np.concatenate(w), 0, None))
    c, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
    return c, float(np.sqrt(np.mean((A @ c - b) ** 2)))


def solve(sh, cen):
    best = None
    for mirror in (False, True):
        for rot in np.radians(np.arange(0, 360, 2)):
            c, r = fit(sh, cen, rot, mirror)
            if best is None or r < best[1]:
                best = (c, r, rot, mirror)
    c0, r0, rot0, mir = best
    for rot in rot0 + np.radians(np.arange(-2, 2.01, 0.1)):
        c, r = fit(sh, cen, rot, mir)
        if r < best[1]:
            best = (c, r, rot, mir)
    return best


def joint(shs, cen, mirror):
    """One scan rotation for every block (it is a property of the instrument), coefficients per block."""
    tot = lambda rot: sum(fit(sh, cen, rot, mirror)[1] ** 2 for sh in shs)
    rot = min(np.radians(np.arange(0, 360, 1.0)), key=tot)
    rot = min(rot + np.radians(np.arange(-1, 1.001, 0.05)), key=tot)
    return rot, [fit(sh, cen, rot, mirror) for sh in shs]


if __name__ == "__main__":
    import os
    cen, rad = disc_center()
    print(f"disc center {cen[0]:.1f}, {cen[1]:.1f} px, radius {rad:.1f} px = {rad * K * 1e3:.1f} mrad", flush=True)
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    blocks = [(40, 40), (40, 140), (140, 40), (140, 140), (90, 90)]
    tag = "" if "NonFiltered" in path else "_zlp"
    cache = f"align/results/exp34_shifts_B{B}{tag}.npz"
    if os.path.exists(cache):
        z_ = np.load(cache); shs = [{"dj": z_[f"dj{n}"], "di": z_[f"di{n}"]} for n in range(len(blocks))]
    else:
        shs = [block_shifts(r0, c0, B, cen, rad) for r0, c0 in blocks]
        np.savez(cache, **{f"{k}{n}": sh[k] for n, sh in enumerate(shs) for k in ("dj", "di")})
    for mirror in (False, True):
        rot, fits = joint(shs, cen, mirror)
        res = np.array([c for c, r in fits])
        print(f"mirror {mirror}: shared rot {np.degrees(rot):.2f} deg, rms per block {[round(r, 2) for c, r in fits]} A", flush=True)
        for (r0, c0), c in zip(blocks, res):
            print("   ({:3d},{:3d}) C1 {C1:7.1f} nm  A1 {A1:6.1f} nm @{A1a:5.1f}  B2 {B2:6.1f} nm @{B2a:5.1f}  A2 {A2:6.1f} nm @{A2a:5.1f}  "
                  "C3 {C3:6.2f} um  A3 {A3:5.2f} um".format(r0, c0, **M.to_ab(c)), flush=True)
        print("   mean", {k: round(v, 2) for k, v in M.to_ab(res.mean(0)).items()}, " sd (A)", np.round(res.std(0), 0).tolist())
        np.save(f"align/results/exp34_coeffs_mirror{int(mirror)}{tag}.npy", res)
