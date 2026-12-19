"""Contrast of wanted particles vs defocus at a higher magnification (ground truth used to learn only)."""
import sys, importlib.util, json, math
import numpy as np
from scipy import ndimage as ndi, signal
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390
magn = float(sys.argv[2]) if len(sys.argv) > 2 else 44000
texp = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
deltas = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [-1000, -500, 0, 500]

with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params)
    o = m.optics
    cfg = sk._cfg(m)
    i0 = float(o.intensity)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / magn)))
    i1, lit, cnt = mod._spread_beam(m, i0)
    print("mag", o.magnification.value.nominal, "intensity", i0, "->", i1, lit, cnt)
    f = o.focusing.tem
    base = f.defocus
    lo, hi = params["size_nm"]
    a_lo, a_hi = params["aspect"]
    for d in deltas:
        f.defocus = base + d * 1e-9
        img, px = mod._acq(m, 1024, texp)
        last = json.loads(cfg.get_value("twin.mtruth"))["last"]
        mt = sk.metrics(m)
        cx, cy = last["centre_nm"]
        fov = last["field_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx - fov / 2, cy - fov / 2, cx + fov / 2, cy + fov / 2)
        wanted = [p for p in ps if lo <= p["equivalent_diameter_nm"] <= hi and a_lo <= sk._aspect(p) <= a_hi]
        c = mod._flat(img)
        n = img.shape[0]
        zs = []
        for p in wanted:
            col = (p["x_nm"] - cx) / px + n / 2
            row = (p["y_nm"] - cy) / px + n / 2
            r = 0.5 * p["equivalent_diameter_nm"] / px
            if col < 3 * r + 5 or row < 3 * r + 5 or col > n - 3 * r - 5 or row > n - 3 * r - 5:
                continue
            k = mod._kernel(max(r, 1.5))
            R = k.shape[0] // 2
            patch = c[int(row) - R:int(row) + R + 1, int(col) - R:int(col) + R + 1]
            zs.append(float((patch * k).sum()))
        # noise of the filter response: use random positions at similar radius
        rr = 0.5 * np.median([p["equivalent_diameter_nm"] for p in wanted]) / px
        k = mod._kernel(max(rr, 1.5))
        f_all = signal.fftconvolve(c, k, mode="same")
        core = f_all[60:-60, 60:-60]
        s = 1.4826 * np.median(np.abs(core - np.median(core)))
        zs = np.array(zs) / s
        print("delta", d, "true defocus", round(mt["defocus_nm"], 1), "px", round(px, 3), "mean", round(img.mean()),
              "n wanted in view", len(wanted), "used", len(zs), "z q10/50/90", np.percentile(zs, [10, 50, 90]).round(2),
              "frac z<-4", float((zs < -4).mean()).__round__(2), "noise", round(float(s), 5))
        np.save(LAB + "exp12_s%d_d%d.npy" % (seed, int(d)), img.astype(np.float32))
        json.dump({"cx": cx, "cy": cy, "px": px, "P": [[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], p["population"], p["p"] if "p" in p else 0] if False else [p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], p["population"], p in wanted] for p in ps]},
                  open(LAB + "exp12_s%d_meta.json" % seed, "w"))
    f.defocus = base
    print("restored defocus", sk.metrics(m)["defocus_nm"])
