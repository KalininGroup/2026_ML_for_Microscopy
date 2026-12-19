import importlib.util, json, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("s10", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._KEEP_FEAT = True
mod.threshold_otsu = lambda x: 1 / 0
from skimage.filters import threshold_otsu

px = 1.745
data = {}
for seed in (209, 193):
    if seed == 209:
        a = np.load(LAB + "t5run_209.npy").astype(float)
        T = np.load(LAB + "t5truth_209.npy")
    else:
        a = np.load(LAB + "t4run_193.npy").astype(float)
        T = np.load(LAB + "t4truth_193.npy")
    n = a.shape[0]
    dmin, dmax = 20.0, 60.0
    objs, nall, mad, inf = mod._detect(a, px, dmin, dmax, False, 1.76)
    F = np.array(inf["_feat"])      # cr, cc, d, asp, dep, rho, sol
    W = T[T[:, 4] > 0]
    c0 = (n - 1) / 2.0
    half = 3000.0 / px
    reg_t = (np.abs(W[:, 0] - c0) <= half) & (np.abs(W[:, 1] - c0) <= half)
    Wn = int(reg_t.sum())
    reg = (np.abs(F[:, 0] - c0) <= half) & (np.abs(F[:, 1] - c0) <= half)
    cls = np.zeros(len(F), int)
    for k, f in enumerate(F):
        dd = np.hypot(T[:, 0] - f[0], T[:, 1] - f[1]) * px - (0.5 * T[:, 2] + 5)
        j = np.argmin(dd)
        if dd[j] <= 0:
            cls[k] = 2 if T[j, 4] > 0 else 1
    print("seed", seed, "n", n, "objects", len(F), "in region", reg.sum(), "wanted in region", Wn,
          "none/other/wanted", [(reg & (cls == c)).sum() for c in (0, 1, 2)])
    data[seed] = (F, cls, reg, Wn)
    for nm, c in (("dep", 4), ("rho", 5), ("sol", 6), ("d", 2), ("asp", 3)):
        print("  ", nm)
        for c_, cn in ((0, "none"), (1, "other"), (2, "WANTED")):
            v = F[reg & (cls == c_), c]
            if len(v):
                print("      %-7s %s" % (cn, np.round(np.percentile(v, [10, 25, 50, 75, 90]), 2)))


def f1(F, cls, reg, Wn, sel):
    s = reg & sel
    tp = int((s & (cls == 2)).sum())
    nf = int(s.sum())
    pr, rc = tp / max(nf, 1), tp / max(Wn, 1)
    return nf, tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)


# replicate the v5 rule and variants
for seed, (F, cls, reg, Wn) in data.items():
    ld = np.log10(np.maximum(F[:, 4], 1e-3))
    t_o = float(threshold_otsu(ld))
    cut = 10 ** t_o
    deep = F[:, 4] >= cut
    rh = F[deep, 5]
    ap = F[deep, 3]
    print("seed", seed, "otsu cut %.1f" % cut, "deep n", deep.sum(), "rho median %.3f" % np.median(rh), "asp p75 %.3f p90 %.3f" % (np.percentile(ap, 75), np.percentile(ap, 90)))
    for rho_m in (0.7, 0.8, 0.86, 0.95):
        for asp_cut in (1.156, 1.25, 1.35, 1.5, 1.76):
            for lowf in (0.3, 0.4, 0.5, 0.7):
                low = max(lowf * cut, 4.0)
                sel = (F[:, 4] >= low) & (F[:, 5] >= rho_m * np.median(rh)) & (F[:, 3] <= asp_cut)
                nf, tp, pr, rc, ff = f1(F, cls, reg, Wn, sel)
                print("  rho_m %.2f asp %.3f low %.1f: n %4d tp %3d prec %.2f rec %.2f f1 %.3f" % (rho_m, asp_cut, low, nf, tp, pr, rc, ff))
