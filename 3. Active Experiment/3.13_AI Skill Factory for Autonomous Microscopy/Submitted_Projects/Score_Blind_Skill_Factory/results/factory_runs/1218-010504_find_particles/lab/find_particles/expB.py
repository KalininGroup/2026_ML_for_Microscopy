"""Fit the true image->specimen matrix A with ground truth, compare estimators from stage moves, check registration."""
import importlib.util, json, sys, math
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [126, 282, 248, 7]


def rot(t, mir):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]]) @ np.diag([1.0, mir])


def ang(v):
    return math.degrees(math.atan2(v[1], v[0]))


with twin(slot=11) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        o = m.optics
        i0 = o.intensity
        for k in range(46):
            o.intensity = i0 + 0.01 * k
            d, px = mod._acq(m, 512, 0.05)
            r, c = mod._illum(d)
            if r >= 0.85:
                break
        rate512 = c / 0.05
        d, px = mod._acq(m, 1024, 0.4)
        rel, bg, valid = mod._prep(d)
        det, sig = mod._detect(rel, valid, px, 10.0)
        det = [e for e in det if not e["edge"] and e["D"] >= 15]
        U = np.array([[e["x"], e["y"]] for e in det])
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        tx = np.array([[p["x_nm"] - cx, p["y_nm"] - cy] for p in allp])
        tree = cKDTree(tx)
        best = (0, None, None)
        for mir in (1.0, -1.0):
            for t in np.deg2rad(np.arange(-180, 180, 0.25)):
                P = U @ rot(t, mir).T
                dist, _ = tree.query(P)
                h = int((dist <= 12.0).sum())
                if h > best[0]:
                    best = (h, t, mir)
        # refine: centroid of the plateau
        h0, t0, mir = best
        ts, hs = [], []
        for t in np.deg2rad(np.arange(math.degrees(t0) - 1.5, math.degrees(t0) + 1.5, 0.05)):
            dist, _ = tree.query(U @ rot(t, mir).T)
            ts.append(t); hs.append(int((dist <= 12.0).sum()))
        hs = np.array(hs); ts = np.array(ts)
        tbest = float(ts[hs >= hs.max() - 1].mean())
        A = rot(tbest, mir)
        print("SEED", seed, params, "n_det(D>=15)", len(U), "hits", int(hs.max()), "mirror", mir,
              "theta_deg %.2f" % math.degrees(tbest), "A", A.round(4).tolist())
        # stage moves: true specimen displacement and measured content shift
        stage = m.specimen.stage
        p0 = stage.position
        x0, y0 = p0.x * 1e9, p0.y * 1e9

        def true_centre():
            mod._acq(m, 256, 0.05)
            return np.array(json.loads(cfg.get_value("twin.mtruth"))["last"]["centre_nm"])

        def img512():
            dd, _ = mod._acq(m, 512, 0.1)
            rl, _, vl = mod._prep(dd)
            return mod._regimg(rl, vl, 1)
        stage.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        c0 = true_centre()
        ref = img512()
        px5 = 3006.5 / 512
        Ccols, Scols = [], []
        for dx, dy in ((600.0, 0.0), (0.0, 600.0)):
            stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
            c1 = true_centre()
            rg = mod._shift(ref, img512(), (0.0, 0.0), 110)
            Scols.append((c1 - c0) / 600.0)
            Ccols.append(np.array([rg[1] * px5, rg[0] * px5]) / 600.0 if rg else np.array([np.nan, np.nan]))
            print("   cal move", dx, dy, "ncc", None if rg is None else round(rg[2], 2))
        stage.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        C = np.stack(Ccols, axis=1); S = np.stack(Scols, axis=1)
        M = A @ C
        print("   true S (specimen disp per cmd):", S.round(3).tolist(), " A@C (should be +-S):", M.round(3).tolist())
        K = -C
        Uk, Sk, Vk = np.linalg.svd(K)
        Op = Uk @ Vk                      # polar part of K, = A^-1 estimate
        kx, ky = K[:, 0] / np.linalg.norm(K[:, 0]), K[:, 1] / np.linalg.norm(K[:, 1])
        detK = np.linalg.det(K)
        def from_x(ex):
            ey = np.array([-ex[1], ex[0]]) * (1 if detK > 0 else -1)
            return np.stack([ex, ey], axis=1)
        def from_y(ey):
            ex = np.array([ey[1], -ey[0]]) * (1 if detK > 0 else -1)
            return np.stack([ex, ey], axis=1)
        ang_true = math.degrees(tbest)
        # A = inverse of the orthogonal estimate = its transpose
        for name, Ainv in (("polar", Op), ("x-only", from_x(kx)), ("y-only", from_y(ky)),
                           ("mean-angle", from_x((kx + from_y(ky)[:, 0]) / np.linalg.norm(kx + from_y(ky)[:, 0])))):
            for sgn in (1, -1):
                Ae = (sgn * Ainv).T
                dA = Ae @ np.linalg.inv(A)
                print("   est %-10s sign %+d  residual rotation vs true: %.2f deg  (det %+.0f)" % (
                    name, sgn, math.degrees(math.atan2(dA[1, 0], dA[0, 0])), np.linalg.det(Ae)))
        # registration test at 1500 nm step, using the prediction from C
        for step in ((1500.0, 0.0), (1500.0, 1500.0)):
            stage.absolute_move(StagePosition(x=(x0 + step[0]) * 1e-9, y=(y0 + step[1]) * 1e-9))
            c2 = true_centre()
            dsp = c2 - c0                         # true specimen displacement
            pred = C @ np.array(step)             # predicted content shift (col,row) nm
            im = img512()
            rg = mod._shift(ref, im, (pred[1] / px5, pred[0] / px5), 60)
            true_shift = (-np.linalg.inv(A) @ dsp) * np.sign(np.linalg.det(np.eye(2)))   # content shift if sign is -
            print("   step", step, "true spec disp", dsp.round(0).tolist(), "pred content shift nm", pred.round(0).tolist(),
                  "A^-1 dsp", (np.linalg.inv(A) @ dsp).round(0).tolist(),
                  "reg (nm col,row)", None if rg is None else [round(rg[1] * px5), round(rg[0] * px5)], "ncc", None if rg is None else round(rg[2], 2))
        stage.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        o.intensity = i0
