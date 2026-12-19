"""exp6: one centre tile at several true defocus values / exposures; detection rate vs truth (clustered vs isolated)."""
import sys, importlib.util, time
import numpy as np
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench
from mlm3 import skills as S
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-024655_find_particles_X4/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
targets = [float(v) for v in sys.argv[2].split(",")]   # true defocus nm
exps = [float(v) for v in sys.argv[3].split(",")]
M = np.array([[0.9941, -0.1085], [0.1085, 0.9941]])
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        cx, cy = truth["centre_nm"]; ox, oy = truth["offset_nm"]
        cx += ox; cy += oy
        ps = S._particles("MgO_Au_ZnO_powder", cx - 1500, cy - 1500, cx + 1500, cy + 1500)
        P = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], S._aspect(p)] for p in ps])
        xy = P[:, :2]; r = P[:, 2] / 2
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]); np.fill_diagonal(d, 1e9)
        ming = (d - (r[:, None] + r[None, :])).min(1)
        # lit beam
        i0 = float(m.optics.intensity)
        it, lit = mod._flood_beam(m, i0)
        df0 = float(m.optics.focusing.tem.defocus)
        t0 = sk.metrics(m)["defocus_nm"]
        m.optics.magnification.value = min(list(m.optics.magnification.available_values), key=lambda v: abs(np.log(v.nominal / 20000)))
        print("seed", seed, "n true in 3um box", len(P), "intensity", it, "lit", lit, "start true defocus", t0)
        for tg in targets:
            for ex in exps:
                m.optics.focusing.tem.defocus = df0 + (tg - t0) * 1e-9
                tt = sk.metrics(m)["defocus_nm"]
                t1 = time.time()
                dd, px = mod._grab(m, 1024, ex)
                dt = time.time() - t1
                x = mod._prep(dd)
                dets = mod._detect(x, px)
                pxn = px * 1e9
                n = 1024
                rows = []
                for det in dets:
                    pr = det[0] - (n - 1) / 2.0; pc = det[1] - (n - 1) / 2.0
                    v = np.array([pr, pc]) * pxn @ M
                    rows.append([cx + v[0], cy + v[1]] + list(det[2:]))
                rows = np.array(rows)
                np.save(LAB + "exp6_s%d_df%d_ex%g.npy" % (seed, tg, ex), rows)
                np.save(LAB + "exp6_s%d_df%d_ex%g_img.npy" % (seed, tg, ex), x.astype(np.float32))
                # truth in central 2.4 um box
                half = 0.5 * n * pxn - 150
                inb = (np.abs(P[:, 0] - cx) < half) & (np.abs(P[:, 1] - cy) < half)
                hit = np.zeros(len(P), bool)
                nmatch = 0
                for row in rows:
                    dist = np.hypot(P[:, 0] - row[0], P[:, 1] - row[1])
                    j = int(np.argmin(dist))
                    if dist[j] <= 0.5 * P[j, 2] + 5:
                        hit[j] = True; nmatch += 1
                clus = ming < 30
                print("  true defocus %7.0f exp %4.1fs (%.1fs wall) ndet %4d | in-box true %3d detected %.2f | clustered(gap<30) %.2f (n %d) isolated %.2f (n %d) | det matched-to-truth frac %.2f" % (
                    tt, ex, dt, len(rows), inb.sum(), hit[inb].mean(), hit[inb & clus].mean(), (inb & clus).sum(),
                    hit[inb & ~clus].mean(), (inb & ~clus).sum(), nmatch / max(len(rows), 1)))
                # dA ratio vs truth for matched
                rat = []
                for row in rows:
                    dist = np.hypot(P[:, 0] - row[0], P[:, 1] - row[1]); j = int(np.argmin(dist))
                    if dist[j] <= 0.5 * P[j, 2] + 5:
                        rat.append(row[4] / P[j, 2])   # dA / true eqd
                print("      dA/eqd_true p10/50/90", np.round(np.percentile(rat, [10, 50, 90]), 2) if rat else None)
        m.optics.focusing.tem.defocus = df0
        m.optics.intensity = i0
