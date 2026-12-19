"""g2: one start tile of the large-rod seeds at several under-focus values below the contrast minimum.
For each: how many wanted rods have a blob within tolerance, how many of them are convex (sol >= 0.9), widths."""
import sys, importlib.util, math, time
import numpy as np
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench
from mlm3 import skills as S
from autoscript_tem_microscope_client.structures import StagePosition

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
dfs = [float(s) for s in sys.argv[2].split(",")]
exposure = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
M = np.array([[0.9941, -0.1085], [0.1085, 0.9941]])
Minv = np.linalg.inv(M)
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = S._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
        p0 = m.specimen.stage.position
        x0, y0 = p0.x, p0.y
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / 20000)))
        df0 = float(m.optics.focusing.tem.defocus)
        it, lit = mod._flood_beam(m, float(m.optics.intensity))
        fv, ok, _o, _v = mod._find_focus(m, df0)
        print("seed", seed, params, "focus vertex", round(fv, 3), ok, "intensity", it, flush=True)
        for dfb in dfs:
            m.optics.focusing.tem.defocus = df0 + (fv - dfb) * 1e-6
            dd, px = mod._grab(m, 1024, exposure)
            x = mod._prep(dd)
            np.save(LAB + "g2_s%d_df%.1f_ex%.0f.npy" % (seed, dfb, exposure), x.astype(np.float32))
            pxn = px * 1e9
            dets = mod._detect(x, px)
            D = np.array([[r[0], r[1]] + list(r[2:]) for r in dets])   # r0 c0 dA L W dark sol
            nw = nh = nc = 0
            rows = []
            for p in ps:
                tx, ty = p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9
                pix = np.array([tx, ty]) @ Minv / pxn
                pr, pc = pix[0] + 511.5, pix[1] + 511.5
                if not (60 < pr < 964 and 60 < pc < 964):
                    continue
                want = lo <= p["equivalent_diameter_nm"] <= hi and alo <= S._aspect(p) <= ahi
                if not want:
                    continue
                nw += 1
                dist = np.hypot(D[:, 0] - pr, D[:, 1] - pc) * pxn
                j = int(np.argmin(dist))
                tol = 0.5 * p["equivalent_diameter_nm"] + 5
                if dist[j] <= tol:
                    nh += 1
                    sol = D[j, 6]
                    L, W = D[j, 3], D[j, 4]
                    if sol >= 0.9:
                        nc += 1
                    dtrue = p["equivalent_diameter_nm"] / (1.5 * S._aspect(p)) ** (1 / 3.0)
                    rows.append((dtrue, S._aspect(p) * dtrue, W, L, sol, D[j, 2]))
            rows = np.array(rows)
            print("  df_below %.1f um ex %.1fs: wanted in tile %d, with blob in tol %d, convex(sol>=.9) %d, n blobs %d" % (dfb, exposure, nw, nh, nc, len(D)), flush=True)
            if len(rows):
                print("     W-d mean %.1f sd %.1f | L-Ltrue mean %.1f sd %.1f | median sol %.2f" % ((rows[:, 2] - rows[:, 0]).mean(), (rows[:, 2] - rows[:, 0]).std(), (rows[:, 3] - rows[:, 1]).mean(), (rows[:, 3] - rows[:, 1]).std(), np.median(rows[:, 4])), flush=True)
        m.optics.focusing.tem.defocus = df0
