import json, sys, math
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"


def flat(d):
    n = d.shape[0]; f = 8
    small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    bg = ndi.zoom(ndi.median_filter(small, size=9, mode="nearest"), f, order=1)
    return d / bg - 1.0


def prep(rel, sigma=1.5):
    a = ndi.gaussian_filter(rel, sigma)
    a = a - np.median(a)
    s = 1.4826 * np.median(np.abs(a))
    a = np.clip(a / max(s, 1e-9), -6.0, 6.0)
    return a - a.mean()


def xcorr(ref, mov, min_overlap=0.1):
    h, w = ref.shape
    win = np.outer(np.hanning(h), np.hanning(w)) ** 0.5
    a, b = ref * win, mov * win
    s = (2 * h, 2 * w)
    c = np.fft.irfft2(np.fft.rfft2(a, s) * np.conj(np.fft.rfft2(b, s)), s)
    ly = np.fft.fftfreq(s[0], 1.0 / s[0]).astype(int)
    lx = np.fft.fftfreq(s[1], 1.0 / s[1]).astype(int)
    ov = np.clip((h - np.abs(ly)) / h, 0, 1)[:, None] * np.clip((w - np.abs(lx)) / w, 0, 1)[None, :]
    valid = ov >= min_overlap
    cn = c / np.maximum(ov, 1e-3)
    vals = cn[valid]
    cm = np.where(valid, cn, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(cm)), cm.shape)
    z = (cm[iy, ix] - vals.mean()) / vals.std()
    return float(lx[ix]), float(ly[iy]), float(z)   # mov(p) = ref(p + t)


for seed in [int(s) for s in sys.argv[1:]]:
    J = json.load(open(LAB + "f2_%d.json" % seed))
    px = 2.93603396
    off = np.array(J["truth"]["offset_nm"])
    c0 = np.array(J["start"]["true_centre"])
    print("seed", seed, "start true centre", c0, "stage0+offset", np.array([J["sx0"], J["sy0"]]) + off)
    ref = prep(flat(np.load(LAB + "f2_%d_start.npy" % seed)))
    rows = []
    for i, t in enumerate(J["tiles"]):
        tile = prep(flat(np.load(LAB + "f2_%d_%d.npy" % (seed, i))))
        tx, ty, z = xcorr(ref, tile)
        dtrue = np.array(t["true_centre"]) - c0
        cmd = np.array(t["cmd"], float)
        rows.append((cmd, dtrue, np.array([tx, ty]), z))
        print(" move %d cmd %s  true disp %s (err %s)  readback disp %s  img shift px (%.1f, %.1f) z=%.1f" % (
            i, t["cmd"], np.round(dtrue, 1), np.round(dtrue - cmd, 1),
            np.round(np.array(t["readback"]) - np.array([J["sx0"], J["sy0"]]), 1), tx, ty, z))
    good = [r for r in rows if r[3] > 8]
    D = np.array([r[1] for r in good]) / px     # true displacement px
    S = np.array([r[2] for r in good])
    # S = D @ M^T  -> M
    Mt, *_ = np.linalg.lstsq(D, S, rcond=None)
    M = Mt.T
    print(" M (true specimen nm/px -> image shift px):", np.round(M, 4).tolist(), "det", np.linalg.det(M))
    u, s, vt = np.linalg.svd(M)
    print(" singular values", s, "residual px", np.round(S - D @ Mt, 1).tolist())
    # signs: shift of image content when moving stage: mov(p)=ref(p+t) -> content moves by -t.  Angle of mapping
    print(" angle of M[:,0] (image shift per specimen +x) deg", math.degrees(math.atan2(M[1, 0], M[0, 0])), " M[:,1]", math.degrees(math.atan2(M[1, 1], M[0, 1])))
    # same with commanded
    Dc = np.array([r[0] for r in good]) / px
    Mtc, *_ = np.linalg.lstsq(Dc, S, rcond=None)
    print(" M from commanded moves:", np.round(Mtc.T, 4).tolist())
