import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
px = 1.745
for seed in (99, 209):
    a = np.load(LAB + "t5run_%d.npy" % seed).astype(float)
    T = np.load(LAB + "t5truth_%d.npy" % seed)
    n = a.shape[0]
    bg = ndi.gaussian_filter(a, 30)
    r = a / bg - 1
    sig_px = np.std(r[(np.abs(r) < 0.05)])
    sel = (T[:, 0] > 30) & (T[:, 0] < n - 30) & (T[:, 1] > 30) & (T[:, 1] < n - 30) & (T[:, 4] > 0)
    W = T[sel]
    z = ndi.gaussian_filter(r, 1.5)
    mad = 1.4826 * np.median(np.abs(z - np.median(z)))
    zz = z / mad
    zmin = np.array([zz[int(round(t[0])) - 2:int(round(t[0])) + 3, int(round(t[1])) - 2:int(round(t[1])) + 3].min() for t in W])
    c = np.array([r[int(round(t[0])) - 1:int(round(t[0])) + 2, int(round(t[1])) - 1:int(round(t[1])) + 2].mean() for t in W])
    print("seed", seed, "wanted in frame", len(W), "per-pixel noise (clipped std) %.4f" % sig_px, "mad of smoothed(1.5) %.4f" % mad)
    for name, m in (("invisible (zmin>-3)", zmin > -3), ("faint (-8<zmin<=-3)", (zmin <= -3) & (zmin > -8)), ("visible (zmin<=-8)", zmin <= -8)):
        if m.sum() == 0:
            continue
        cm = c[m]
        print("  %-22s n %3d  mean centre contrast %.4f  +- %.4f (sem), median %.4f" % (name, m.sum(), cm.mean(), cm.std() / np.sqrt(m.sum()), np.median(cm)))
    rng = np.random.default_rng(1)
    rr = rng.integers(30, n - 30, (3000, 2))
    cr = np.array([r[i - 1:i + 2, j - 1:j + 2].mean() for i, j in rr])
    print("  random positions: mean %.4f  std %.4f" % (cr.mean(), cr.std()))
    # mean profile of invisible rods: average contrast over rings
    m = zmin > -3
    if m.sum() > 20:
        acc = np.zeros((41, 41))
        for t in W[m]:
            r0, c0 = int(round(t[0])), int(round(t[1]))
            acc += r[r0 - 20:r0 + 21, c0 - 20:c0 + 21]
        acc /= m.sum()
        print("  stacked invisible: centre row of contrast (x1e3):", np.round(acc[20, 10:31] * 1e3, 1))
    # Cumulative: expected integrated S/N if integrated over the area
    print("  per-pixel noise 1.745nm = %.4f; at 3x3 binned = %.4f" % (sig_px, sig_px / 3))
