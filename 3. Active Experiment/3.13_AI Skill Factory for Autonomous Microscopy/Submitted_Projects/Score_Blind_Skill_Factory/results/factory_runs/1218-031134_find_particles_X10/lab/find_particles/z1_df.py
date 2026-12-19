"""Through-focus at the start view of one seed: single-tile F1 of the skill's outline detector (dark fringe and inverted),
per true defocus. Development only (uses truth for scoring)."""
import importlib.util, pickle, sys, math, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", ROOT + "loop4/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
seed = int(sys.argv[1])
offs = [float(v) for v in sys.argv[2:]]
rec = []
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, flush=True)
    m.optics.intensity = m.optics.intensity + 0.12
    f = m.optics.focusing.tem
    d0 = sk.metrics(m)["defocus_nm"]
    for dz in offs:
        f.defocus = dz * 1e-9
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 3.0)
        a = np.asarray(img.data, dtype=np.float32)
        d = sk.metrics(m)["defocus_nm"]
        rec.append({"dz": dz, "true_defocus": d, "data": a, "pix": float(img.metadata.binary_result.pixel_size.x) * 1e9})
        print("dz", dz, "true defocus", round(d, 1), flush=True)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    parts = [{"x": p["x_nm"] - ox, "y": p["y_nm"] - oy, "eqd": p["equivalent_diameter_nm"], "asp": sk._aspect(p),
              "size": dict(p["size_nm"])} for p in ps]
pickle.dump({"seed": seed, "params": params, "truth": truth, "d0": d0, "rec": rec, "particles": parts, "start": truth["centre_nm"]},
            open(LAB + "z1_%d.pkl" % seed, "wb"))

lo, hi = params["size_nm"]
amin, amax = params["aspect"]
I2S = np.array([[0.1086, 0.9941], [0.9941, -0.1086]])
inv = np.linalg.inv(I2S)
want_all = [p for p in parts if lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
for r in rec:
    a = r["data"].astype(float)
    pix = r["pix"]
    n = a.shape[0]
    cen = (n - 1) / 2.0
    wq = []
    for p in want_all:
        pos = np.array([p["x"] - truth["centre_nm"][0], p["y"] - truth["centre_nm"][1]])
        q = inv @ pos / pix + cen
        if q.min() > 30 and q.max() < n - 31:
            wq.append(q)
    wq = np.array(wq)
    for name, im in (("dark", a), ("bright", 2 * a.mean() - a)):
        ds = mod._detect_outline(im, pix)
        sel = []
        for o in ds:
            if o["edge"] <= 1 or min(o["x"], o["y"]) < 30 or max(o["x"], o["y"]) > n - 31:
                continue
            eqd, asp = mod._size(o, pix, 0.0)
            if 0.95 * lo <= eqd <= 1.3 * hi and 0.7 * amin <= asp <= 1.3 * amax:
                sel.append((o["x"], o["y"], eqd))
        sel = np.array(sel) if sel else np.zeros((0, 3))
        used = np.zeros(len(wq), bool)
        tp = 0
        for x, y, e in sel:
            if len(wq) == 0:
                break
            d = np.hypot(wq[:, 0] - x, wq[:, 1] - y) * pix
            j = int(np.argmin(d))
            if d[j] <= 0.5 * e + 5 and not used[j]:
                used[j] = True
                tp += 1
        prec = tp / max(len(sel), 1)
        rec_ = tp / max(len(wq), 1)
        f1 = 2 * prec * rec_ / max(prec + rec_, 1e-9)
        print("defocus %7.1f %-6s n_obj %5d returned %4d wanted %3d matched %3d  P %.2f R %.2f F1 %.2f" % (
            r["true_defocus"], name, len(ds), len(sel), len(wq), tp, prec, rec_, f1), flush=True)
    # energy statistic: band-pass variance
    c = mod._flat(a, pix)
    bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
    print("   bp std %.5f  noise(MAD of hp) %.5f" % (bp.std(), 1.4826 * np.median(np.abs(c - ndi.gaussian_filter(c, 1.0)))))
