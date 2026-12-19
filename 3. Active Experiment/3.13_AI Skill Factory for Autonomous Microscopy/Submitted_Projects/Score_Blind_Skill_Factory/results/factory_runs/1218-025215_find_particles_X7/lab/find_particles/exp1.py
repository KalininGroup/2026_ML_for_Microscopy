"""Experiment 1: defocus scan (wide range) on Au / small-particle task: response of the true wanted particles."""
import json, sys, importlib.util
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
sk = bench()
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop4/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skm", SKILL)
skm = importlib.util.module_from_spec(spec); spec.loader.exec_module(skm)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 490
defs_um = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, -3, 3, -8, 8, -16, 16]
T = 4.0
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    i0 = m.optics.intensity
    i1, ok, _ = skm._spread_beam(m, i0)
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(np.log(v.nominal / 28500.0)))
    i2, ok2, _ = skm._spread_beam(m, i1)
    print("spread", i1, ok, i2, ok2, m.optics.magnification.value.nominal)
    f = m.optics.focusing.tem
    rows = []
    fig, axs = plt.subplots(2, 4, figsize=(20, 10))
    rng = np.random.default_rng(0)
    M = None
    for k, d in enumerate(defs_um):
        f.defocus = d * 1e-6
        img, px = skm._acq(m, 1024, T)
        mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        objs = mt["objects"]["particles"]
        cen = np.array(mt["centre_nm"])
        pxn = mt["px_nm"]
        c = skm._flat(img)
        cs = ndi.gaussian_filter(c, 1.2)
        noise = 1.4826 * np.median(np.abs(cs - np.median(cs)))
        n = img.shape[0]
        # image positions of wanted particles (try mapping candidates at d=0)
        lo, hi = params["size_nm"]; asp = params["aspect"]
        def aspect(p):
            s = p["size_nm"]
            return s["L"] / max(s.get("d", 1e-6), 1e-6) if "L" in s else 1.0
        wanted = [p for p in objs if lo <= p["equivalent_diameter_nm"] <= hi and asp[0] <= aspect(p) <= asp[1]]
        allp = objs
        def to_img(ps, Mx):
            v = np.array([[p["x_nm"] - cen[0], p["y_nm"] - cen[1]] for p in ps]) / pxn
            q = v @ Mx.T
            return q + n / 2.0
        if M is None:
            th = np.deg2rad(-95.98)
            cands = []
            R = np.array([[-0.1042, -0.9946], [-0.9946, 0.1042]])
            for sgn in (1, -1):
                for Mx in (sgn * R, sgn * R.T):
                    cands.append(Mx)
            # also plain dihedral variants
            best = None
            big = [p for p in allp if p["equivalent_diameter_nm"] > 40]
            for Mx in cands + [np.array(a, float) for a in ([[0,1],[1,0]], [[0,-1],[-1,0]], [[0,1],[-1,0]], [[0,-1],[1,0]], [[1,0],[0,1]], [[-1,0],[0,-1]], [[1,0],[0,-1]], [[-1,0],[0,1]])]:
                q = to_img(big, Mx)
                ok = (q[:, 0] > 5) & (q[:, 0] < n - 5) & (q[:, 1] > 5) & (q[:, 1] < n - 5)
                if ok.sum() < 3: continue
                v = ndi.map_coordinates(cs, [q[ok, 1], q[ok, 0]], order=1)
                sc = -np.mean(v) / noise
                if best is None or sc > best[0]: best = (sc, Mx)
            print("mapping score", best[0]); print(best[1])
            M = best[1]
        q = to_img(wanted, M)
        okk = (q[:, 0] > 15) & (q[:, 0] < n - 15) & (q[:, 1] > 15) & (q[:, 1] < n - 15)
        q = q[okk]; wp = [p for p, o in zip(wanted, okk) if o]
        zs_dark, zs_abs, zs_dip = [], [], []
        # smoothed band-pass energy
        bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
        bn = 1.4826 * np.median(np.abs(bp - np.median(bp)))
        en = ndi.gaussian_filter(bp ** 2, 2.0)
        en_med = np.median(en); en_mad = 1.4826 * np.median(np.abs(en - en_med))
        def stats(pts, rr):
            out = []
            for (x, y), r in zip(pts, rr):
                r = max(r, 2.0)
                yy, xx = np.ogrid[int(y) - 12:int(y) + 13, int(x) - 12:int(x) + 13]
                msk = (xx - x) ** 2 + (yy - y) ** 2 <= (r + 1.5) ** 2
                sub = cs[int(y) - 12:int(y) + 13, int(x) - 12:int(x) + 13]
                se = en[int(y) - 12:int(y) + 13, int(x) - 12:int(x) + 13]
                v = sub[msk]
                out.append((v.min() / noise, v.max() / noise, (se[msk].max() - en_med) / en_mad))
            return np.array(out)
        rr = np.array([p["equivalent_diameter_nm"] / 2 / pxn for p in wp])
        sw = stats(q, rr)
        rp = rng.uniform(20, n - 20, (400, 2))
        sr = stats(rp, np.full(400, np.median(rr)))
        res = dict(d_um=d, true_defocus=sk.metrics(m)["defocus_nm"], n_w=len(wp), mean=float(img.mean()),
                   noise=float(noise),
                   w_min_med=float(np.median(sw[:, 0])), w_max_med=float(np.median(sw[:, 1])), w_en_med=float(np.median(sw[:, 2])),
                   r_min_med=float(np.median(sr[:, 0])), r_max_med=float(np.median(sr[:, 1])), r_en_med=float(np.median(sr[:, 2])),
                   w_frac_min5=float(np.mean(sw[:, 0] < -5)), r_frac_min5=float(np.mean(sr[:, 0] < -5)),
                   w_frac_en5=float(np.mean(sw[:, 2] > 5)), r_frac_en5=float(np.mean(sr[:, 2] > 5)),
                   w_frac_en8=float(np.mean(sw[:, 2] > 8)), r_frac_en8=float(np.mean(sr[:, 2] > 8)))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
        if k < 8:
            a = axs.flat[k]
            crop = cs[300:700, 300:700]
            a.imshow(crop, cmap="gray", vmin=-6 * noise, vmax=6 * noise)
            qq = q[(q[:, 0] > 300) & (q[:, 0] < 700) & (q[:, 1] > 300) & (q[:, 1] < 700)]
            a.plot(qq[:, 0] - 300, qq[:, 1] - 300, "o", mfc="none", mec="lime", ms=10, mew=0.6)
            a.set_title("defocus step %.1f um (true %.0f nm)" % (d, res["true_defocus"]))
    plt.tight_layout(); plt.savefig(OUT + "exp1_seed%d.png" % seed, dpi=60)
    f.defocus = 0.0
