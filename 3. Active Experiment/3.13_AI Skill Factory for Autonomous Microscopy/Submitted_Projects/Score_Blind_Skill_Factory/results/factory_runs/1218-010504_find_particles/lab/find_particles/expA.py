"""Frame experiment: image axes vs grader frame, and what the stage actually does (ground truth)."""
import importlib.util, json, sys, itertools
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [126]
with twin(slot=11) as port:
    m = sk.connect(port)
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
        print("seed", seed, "params", params, "int", o.intensity, "px512", px, "illum", r)
        d, px = mod._acq(m, 1024, 0.4)
        px = px  # nm per px at 1024
        rel, bg, valid = mod._prep(d)
        det, sig = mod._detect(rel, valid, px, 10.0)
        mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))
        print("mtruth keys", list(mt.keys()), "last", mt.get("last"))
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx, cy = cx + ox, cy + oy
        print("truth centre", truth, "-> view centre", cx, cy)
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        tx = np.array([[p["x_nm"] - cx, p["y_nm"] - cy] for p in allp])
        dd = np.array([p["equivalent_diameter_nm"] for p in allp])
        print("n true in 6um box (all sizes)", len(allp), "; example particle:", allp[0])
        # detected blobs in image px coordinates relative to centre (x=col, y=row) in nm
        valid_det = [e for e in det if not e["edge"]]
        P = np.array([[e["x"], e["y"]] for e in valid_det])  # nm, col/row relative to centre (n-1)/2
        print("n det", len(P), "pixel", px)
        best = []
        for perm in (0, 1):
            for sx in (1, -1):
                for sy in (1, -1):
                    Q = P[:, ::-1] if perm else P
                    Q = Q * np.array([sx, sy])
                    hit = 0
                    for q in Q:
                        dist = np.hypot(*(tx - q).T)
                        j = int(np.argmin(dist))
                        if dist[j] <= 0.5 * dd[j] + 5:
                            hit += 1
                    best.append((hit, perm, sx, sy))
        best.sort(reverse=True)
        print("orientation hits (hit, swap, sx, sy):", best[:4], "of", len(P))
        # true image centre vs stage moves
        def true_centre():
            mod._acq(m, 256, 0.05)
            return np.array(json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"])
        stage = m.specimen.stage
        p0 = stage.position
        x0, y0 = p0.x * 1e9, p0.y * 1e9
        c0 = true_centre()
        print("stage readout", x0, y0, "true centre", c0, "diff", c0 - [x0, y0])
        cols = []
        for dx, dy in ((1500.0, 0.0), (0.0, 1500.0)):
            stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
            c1 = true_centre()
            cols.append((c1 - c0) / 1500.0)
        S = np.stack(cols, axis=1)
        print("TRUE specimen displacement per commanded nm (columns = x move, y move):", S.round(3).tolist())
        # measured image-content shift for same moves
        stage.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        dref, _ = mod._acq(m, 512, 0.1)
        relr, bgr, vr = mod._prep(dref); ref = mod._regimg(relr, vr, 1)
        cols2 = []
        for dx, dy in ((1500.0, 0.0), (0.0, 1500.0)):
            stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
            dm, _ = mod._acq(m, 512, 0.1)
            relm, bgm, vm = mod._prep(dm); mv = mod._regimg(relm, vm, 1)
            rr = mod._shift(ref, mv, (0.0, 0.0), 160)
            print("  move", dx, dy, "reg result (rows, cols, ncc)", rr)
            if rr is not None:
                cols2.append(np.array([rr[1] * 512 and rr[1] * (3006.5 / 512), rr[0] * (3006.5 / 512)]) / -1500.0)
        stage.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
        print("measured T (image col,row per stage nm):", np.array(cols2).T.round(3).tolist() if cols2 else None)
        o.intensity = i0
