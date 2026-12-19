"""w10k: one wide image (low magnification, 2048 px) instead of a 3 x 3 raster. Development check against truth."""
import sys, json, importlib.util, math, time
import numpy as np
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location(
    "sk0", "<repo>/results/factory_runs/1218-024655_find_particles_X4/loop5/find_particles/try0/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
mag = float(sys.argv[2]) if len(sys.argv) > 2 else 10000
npx = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    int0 = float(m.optics.intensity)
    mags = list(m.optics.magnification.available_values)
    print([v.nominal for v in mags])
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    t0 = time.time()
    it = int0
    for k in range(40):
        d, px = S._grab(m, 256, 0.05)
        lit = (d > 0.3 * np.percentile(d, 99)).mean()
        corner = d[:20, :20].mean() / d[118:138, 118:138].mean()
        print("intensity %.3f lit %.3f corner/centre %.3f px %.3f nm" % (it, lit, corner, px * 1e9))
        if lit >= 0.97 and corner > 0.9:
            break
        it += 0.03
        m.optics.intensity = it
    tdef = sk.metrics(m)["defocus_nm"]
    f0 = float(m.optics.focusing.tem.defocus)
    m.optics.focusing.tem.defocus = f0 + (-3000.0 - tdef) * 1e-9
    t1 = time.time()
    d, px = S._grab(m, npx, 4.0)
    print("grab seconds", time.time() - t1, "px nm", px * 1e9, "mean counts", d.mean())
    np.save(LAB + "w10k_seed%d_%d_%d.npy" % (seed, int(mag), npx), d)
    x = S._prep(d)
    dets = S._detect(x, px)
    pxn = px * 1e9
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    cx += ox; cy += oy
    parts = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    P = [(p["x_nm"] - cx, p["y_nm"] - cy, p["equivalent_diameter_nm"], sk._aspect(p)) for p in parts]
    n = d.shape[0]
    out = []
    for (r, c, dA, L, W, dark) in dets:
        pr = r - (n - 1) / 2; pc = c - (n - 1) / 2
        vx = (pr * 0.9941 + pc * 0.1085) * pxn
        vy = (-pr * 0.1085 + pc * 0.9941) * pxn
        ca = S._classify(dA, L, W, dark)
        if ca is None:
            continue
        out.append((vx, vy, ca[0], ca[1]))
    lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
    ret = [(vx, vy) for (vx, vy, e, a) in out if lo <= e <= hi and alo <= a <= ahi and abs(vx) < 3000 and abs(vy) < 3000]
    want = [(tx, ty, D) for (tx, ty, D, a) in P if lo <= D <= hi and alo <= a <= ahi and abs(tx) < 3000 and abs(ty) < 3000]
    used = set(); matched = 0
    for (vx, vy) in ret:
        best = None
        for i, (tx, ty, D) in enumerate(want):
            dist = math.hypot(tx - vx, ty - vy)
            if i not in used and dist < 0.5 * D + 5 and (best is None or dist < best[0]):
                best = (dist, i)
        if best:
            used.add(best[1]); matched += 1
    f1 = 2 * matched / max(1, len(ret) + len(want))
    print("detections", len(dets), "returned", len(ret), "true", len(want), "matched", matched, "F1 %.3f" % f1)
    print("total seconds", time.time() - t0)
    m.optics.intensity = int0
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(x, cmap="gray", vmin=np.percentile(x, 1), vmax=np.percentile(x, 99))
    plt.savefig(LAB + "w10k_seed%d_%d_%d.png" % (seed, int(mag), npx), dpi=80); plt.close()
