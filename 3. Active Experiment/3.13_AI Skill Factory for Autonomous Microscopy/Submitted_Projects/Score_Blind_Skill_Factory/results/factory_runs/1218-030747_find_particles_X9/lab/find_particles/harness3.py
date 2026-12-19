import importlib.util, json, math, sys, time
import numpy as np
from factory.twin import twin, bench

sk = bench()
SKILL = "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seeds = [int(s) for s in sys.argv[1:]]

TRUE_C = []
_orig_grab = mod._grab


def _spy_grab(m_, size, exposure):
    out = _orig_grab(m_, size, exposure)
    if size >= 1024:
        TRUE_C.append(json.loads(sk._cfg(m_).get_value("twin.mtruth"))["last"]["centre_nm"])
    return out


mod._grab = _spy_grab
with twin(slot=25) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        TRUE_C.clear()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, "%.1fs" % dt, det)
        ox_, oy_ = truth["offset_nm"]
        cx_, cy_ = truth["centre_nm"]
        print("  true tile centres rel start (image order):", [[round(c[0] - cx_ - ox_), round(c[1] - cy_ - oy_)] for c in TRUE_C])
        lg = out.get("log", {})
        print("  status", out.get("status"), {k: v for k, v in lg.items() if k != "restored"})
        # diagnostics: recall by population / size
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps = [p for p in sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
              if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        found = [(float(v[0]) + ox, float(v[1]) + oy) for v in out.get("positions_nm", [])]
        F = np.array(found) if found else np.zeros((0, 2))
        hit = {}
        errs = []
        for p in ps:
            key = (p["shape"], int(p["equivalent_diameter_nm"] // 10) * 10)
            hit.setdefault(key, [0, 0])
            hit[key][1] += 1
            if len(F):
                dd = np.hypot(F[:, 0] - p["x_nm"], F[:, 1] - p["y_nm"])
                j = int(np.argmin(dd))
                if dd[j] <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    hit[key][0] += 1
                    errs.append((F[j, 0] - p["x_nm"], F[j, 1] - p["y_nm"]))
        print("  recall by (shape, d_eq bin):", {k: "%d/%d" % tuple(v) for k, v in sorted(hit.items())})
        if errs:
            e = np.array(errs)
            print("  position error mean (%.1f, %.1f) std (%.1f, %.1f) nm" % (e[:, 0].mean(), e[:, 1].mean(), e[:, 0].std(), e[:, 1].std()))
        # false positives: found positions with no wanted truth within tolerance
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        fp_kinds = {}
        for (x, y) in found:
            near = [p for p in allp if math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5]
            if not any(p in ps for p in near):
                key = near[0]["shape"] + "/%d" % (int(near[0]["equivalent_diameter_nm"] // 10) * 10) if near else "none"
                fp_kinds[key] = fp_kinds.get(key, 0) + 1
        print("  false positives by nearest truth:", dict(sorted(fp_kinds.items())))
        print("  intensity after:", m.optics.intensity, "stage:", m.specimen.stage.position.x, m.specimen.stage.position.y)
