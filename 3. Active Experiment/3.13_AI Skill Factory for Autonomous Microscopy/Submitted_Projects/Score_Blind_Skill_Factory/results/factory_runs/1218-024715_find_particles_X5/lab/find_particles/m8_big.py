"""m8: for the [40,120] window: measured vs true size for FPs and misses (new rule)."""
import importlib.util, json, sys, math
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
R = "results/factory_runs/1218-024715_find_particles_X5/"
spec = importlib.util.spec_from_file_location("new", R + "loop3/find_particles/try1/skill.py")
new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
size = (40, 120); aspect = (3.0, 50.0)
for seed in [int(s) for s in sys.argv[1:]]:
    D = json.load(open(LAB + f"m3_{seed}.json")); px = D["px"]
    rel = new._flat(np.load(LAB + f"m3_{seed}_a.npy"))
    bn, _ = new._detect(rel, px, False)
    k, n = new._calibrate_profile(bn, px)
    ok = [b for b in bn if b["edge"] >= 6 and not b["in_zone"]]
    tr = []
    for g in D["gt"]:
        v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
        if 30 < v[0] < 994 and 30 < v[1] < 994:
            tr.append((v[0], v[1], g))
    print("seed", seed, "k", k)
    print(" FOUND (wanted by the skill):")
    for b in ok:
        if new._wanted(b, size, aspect, px, k):
            d = [(math.hypot(x - b["x"], y - b["y"]) * px, g) for x, y, g in tr]
            dm, g = min(d, key=lambda t: t[0])
            pe = new._prof_eqd(b, px)
            print("   blob at (%.0f,%.0f) k*prof_eqd=%s foot_eqd=%.0f coh=%.2f aspH=%.1f | nearest true %s eqd=%.0f L=%.0f w=%.0f dist=%.0f %s" % (
                b["x"], b["y"], None if pe is None else round(k * pe), new._foot_eqd(b), b["coh"], b["asp_hat"], g["pop"], g["d"],
                g["size"].get("L", 0), g["size"].get("d", g["size"].get("a", 0)), dm, "TP" if (size[0] <= g["d"] <= size[1] and g["pop"] == "ZnO rod" and dm <= 0.5 * g["d"] + 5) else "FP"))
    print(" TRUE wanted:")
    for x, y, g in tr:
        if size[0] <= g["d"] <= size[1] and g["pop"] == "ZnO rod":
            d = np.hypot(np.array([b["x"] for b in ok]) - x, np.array([b["y"] for b in ok]) - y) * px
            js = [j for j in np.argsort(d)[:3] if d[j] <= 0.5 * g["d"] + 15]
            s = "   true eqd=%.0f L=%.0f w=%.0f: " % (g["d"], g["size"]["L"], g["size"]["d"])
            for j in js:
                b = ok[j]; pe = new._prof_eqd(b, px)
                s += "[dist %.0f needle=%s coh=%.2f prof=%s k*eqd=%s foot=%.0f wanted=%s] " % (d[j], b["needle"], b["coh"], None if b["prof"] is None else (round(b["prof"]["w"] * px), round(b["prof"]["L"] * px)), None if pe is None else round(k * pe), new._foot_eqd(b), new._wanted(b, size, aspect, px, k))
            print(s if js else s + "no blob")
