import sys, json, time, math, importlib.util
import numpy as np
from factory.twin import twin, bench
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [83]
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()

with twin(slot=27) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        brief = {k: v for k, v in out.items() if k not in ("debug_candidates", "positions_nm", "registration_log", "debug_tiles")}
        print("=== seed", seed, params, "time %.1f" % dt, "ok", ok, det)
        print(json.dumps(brief, default=float)[:1500])
        print("reg_log", [[round(v, 2) if v is not None else None for v in r] for r in out.get("registration_log", [])][:40])
        print("tiles", out.get("debug_tiles"))
        # diagnostics against all true particles
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        allp = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3300, cy + oy - 3300, cx + ox + 3300, cy + oy + 3300)
        tx = np.array([p["x_nm"] - ox for p in allp]); ty = np.array([p["y_nm"] - oy for p in allp])
        teq = np.array([p["equivalent_diameter_nm"] for p in allp])
        shp = np.array([p["shape"] for p in allp])
        cands = out.get("debug_candidates", [])
        errs = {"cube": [], "sphere": [], "rod": []}
        poserr = []
        nm = 0
        for d in cands:
            dist = np.hypot(tx - d["x"], ty - d["y"])
            j = int(np.argmin(dist))
            if dist[j] <= 0.5 * teq[j] + 5:
                nm += 1
                errs[shp[j]].append(d["eq"] / teq[j])
                poserr.append(dist[j])
        print("cands", len(cands), "matched to any true particle", nm, "of", len(allp))
        for k, v in errs.items():
            if v:
                print(" ", k, "n", len(v), "eq_meas/eq_true median %.3f  p10 %.3f p90 %.3f" % (np.median(v), np.percentile(v, 10), np.percentile(v, 90)))
        if poserr:
            print("  pos err median %.1f p90 %.1f max %.1f nm" % (np.median(poserr), np.percentile(poserr, 90), np.max(poserr)))
        # missed wanted
        lo, hi = params["size_nm"]
        want = [p for p in allp if lo <= p["equivalent_diameter_nm"] <= hi and params["aspect"][0] <= (p["size_nm"]["L"] / p["size_nm"]["d"] if "L" in p["size_nm"] else 1.0) <= params["aspect"][1]
                and abs(p["x_nm"] - ox - cx) <= 3000 and abs(p["y_nm"] - oy - cy) <= 3000]
        cxs = np.array([[d["x"], d["y"]] for d in cands]) if cands else np.zeros((0, 2))
        missed = []
        for p in want:
            if len(cxs) == 0 or np.min(np.hypot(cxs[:, 0] - (p["x_nm"] - ox), cxs[:, 1] - (p["y_nm"] - oy))) > 0.5 * p["equivalent_diameter_nm"] + 5:
                missed.append(p["equivalent_diameter_nm"])
        print("wanted", len(want), "undetected (no candidate of any size nearby)", len(missed), "sizes", np.round(np.percentile(missed, [10, 50, 90]), 1) if missed else None)
        # plot
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(tx, ty, ".", color="0.8", ms=2)
        for p in want:
            ax.add_patch(plt.Circle((p["x_nm"] - ox, p["y_nm"] - oy), 0.5 * p["equivalent_diameter_nm"] + 5, fill=False, color="g", lw=0.6))
        pos = np.array(out.get("positions_nm", [])).reshape(-1, 2)
        ax.plot(pos[:, 0], pos[:, 1], "r+", ms=5)
        ax.set_aspect("equal"); ax.set_title("seed %d %s f1=%.2f" % (seed, params, det["f1"]))
        fig.savefig(LAB + "exp3_seed%d.png" % seed, dpi=80)
        plt.close(fig)
