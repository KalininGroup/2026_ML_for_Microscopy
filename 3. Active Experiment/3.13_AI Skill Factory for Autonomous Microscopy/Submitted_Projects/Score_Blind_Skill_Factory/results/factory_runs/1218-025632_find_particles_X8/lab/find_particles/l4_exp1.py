"""Loop 4 try 1 experiment 1: does the TRUE defocus change the support mottle / detection with the 10 um aperture in?
Development only (uses truth defocus to set absolute defocus values)."""
import importlib.util, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop4/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_t0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 313
dzs = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [None, -60.7, 300.0, -400.0]
sk = bench()
P = np.array([[-0.994, 0.109], [-0.109, -0.994]])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params, flush=True)
    o = m.optics
    f = o.focusing.tem
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    want = [p for p in ps if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
            and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
    print("true wanted", len(want), "all", len(ps), "start defocus", sk.metrics(m)["defocus_nm"], flush=True)
    mag = min(o.magnification.available_values, key=lambda v: abs(v.nominal - 8300))
    o.magnification.value = mag
    o.intensity = 0.697
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    mech.insert()
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]
    print("aperture", aps[0].diameter, flush=True)
    dmin, dmax = params["size_nm"]
    want_rods = params["aspect"][0] >= 2.0
    asp_sel = max(1.7, 1.1 * params["aspect"][1]) if not want_rods else params["aspect"][1]
    N = 4096 if dmin < 40 else 2048
    for dz in dzs:
        if dz is not None:
            tdf = sk.metrics(m)["defocus_nm"]
            f.defocus = f.defocus - (tdf - dz) * 1e-9
        tdf2 = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        exp = 9.5 if N == 4096 else 3.0
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, N, exp)
        a = img.data.astype(float)
        px = float(img.metadata.binary_result.pixel_size.x) * 1e9
        n = a.shape[0]
        np.save(LAB + "l4e1_%d_%s.npy" % (seed, "start" if dz is None else int(dz)), a.astype(np.float32))
        objs, nall, mad, dinf = mod._detect(a, px, dmin, dmax, want_rods, asp_sel)
        found = []
        for (cr, cc, dn, asp) in objs:
            q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
            X = -px * (P.T @ q0)
            found.append((cx + X[0], cy + X[1], dn))
        best = None
        for sx in range(-12, 13, 3):
            for sy in range(-12, 13, 3):
                used, tp = set(), 0
                for x, y, dn in found:
                    for i, p in enumerate(want):
                        if i not in used and math.hypot(p["x_nm"] - (x + sx), p["y_nm"] - (y + sy)) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                            used.add(i); tp += 1
                            break
                if best is None or tp > best[0]:
                    best = (tp, sx, sy)
        tp = best[0]
        prec = tp / max(len(found), 1)
        rec = tp / max(len(want), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print("true df %.0f dt %.1f px %.3f mean %.0f mad %.4f nall %d | found %d matched %d (shift %s) prec %.2f rec %.2f F1 %.3f | null %s hi %s" % (
            tdf2, time.time() - t0, px, a.mean(), mad, nall, len(found), tp, best[1:], prec, rec, f1, dinf.get("null_table"), dinf.get("hi_sig")), flush=True)
    mech.retract()
