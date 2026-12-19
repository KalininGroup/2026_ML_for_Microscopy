import importlib.util, json, math, sys
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
px = 2.9360339644
frame = sys.argv[2] if len(sys.argv) > 2 else "e"
kth = float(sys.argv[3]) if len(sys.argv) > 3 else None
if kth:
    mod.K_THRESHOLD = kth
for seed in [int(s) for s in sys.argv[1].split(",")]:
    J = json.load(open(LAB + f"e4_{seed}.json"))
    ps = J["ps"]; tr = J["truth"]; prm = J["params"]
    tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
    rel = mod._flat(np.load(LAB + f"e4_{seed}_{frame}.npy"))
    blobs = mod._detect(rel, px, prm["aspect"][0] < 2.0)
    print("seed", seed, prm, "n blobs", len(blobs))
    sel = [b for b in blobs if b["edge"] >= 6 and mod._wanted(b, prm["size_nm"], prm["aspect"])]
    print(" wanted-type blobs", len(sel))

    def aspect(p):
        s = p["size_nm"]
        return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0

    tw = [p for p in ps if prm["size_nm"][0] <= p["equivalent_diameter_nm"] <= prm["size_nm"][1] and prm["aspect"][0] <= aspect(p) <= prm["aspect"][1]]

    def to_xy(ang, fl, b):
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        # image (col,row) -> nm: inverse of  col=u/px+511.5,row=fl*v/px+511.5, u=ca dx+sa dy, v=-sa dx+ca dy
        u = (b["x"] - 511.5) * px
        v = fl * (b["y"] - 511.5) * px
        dx, dy = ca * u - sa * v, sa * u + ca * v
        return tcx + dx, tcy + dy

    def score(ang, fl):
        used, tp = set(), 0
        for b in sel:
            x, y = to_xy(ang, fl, b)
            for i, p in enumerate(tw):
                if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    used.add(i); tp += 1
                    break
        return tp
    best = max(((score(a, -1), a) for a in np.arange(83.0, 85.01, 0.1)))
    tp, ang = best
    # truth restricted to those inside the image (6 px margin)
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    inimg = []
    for p in tw:
        dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
        u, v = ca * dx + sa * dy, -sa * dx + ca * dy
        col, row = u / px + 511.5, -v / px + 511.5
        if 6 < col < 1018 and 6 < row < 1018:
            inimg.append(p)
    prec = tp / max(len(sel), 1); rec = tp / max(len(inimg), 1)
    print(" angle", round(ang, 1), "true wanted in image", len(inimg), "found", len(sel), "tp", tp, "prec", round(prec, 2), "rec", round(rec, 2),
          "F1", round(2 * prec * rec / max(prec + rec, 1e-9), 2))
    # size diagnostics: measured vs true for matched
    errs = []
    for b in blobs:
        x, y = to_xy(ang, -1, b)
        for p in ps:
            if math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                errs.append((p["equivalent_diameter_nm"], b["d_area_nm"], b["len_nm"], b["width_nm"], p["shape"]))
                break
    errs = np.array([(e[0], e[1]) for e in errs if e[4] != "rod"])
    if len(errs):
        print(" non-rod size: true eqd vs d_area ratio median", round(float(np.median(errs[:, 0] / errs[:, 1])), 3), "p10/p90", np.round(np.percentile(errs[:, 0] / errs[:, 1], [10, 90]), 2), "n", len(errs))
    fp = [b for b in sel if not any(math.hypot(p["x_nm"] - to_xy(ang, -1, b)[0], p["y_nm"] - to_xy(ang, -1, b)[1]) <= 0.5 * p["equivalent_diameter_nm"] + 5 for p in ps)]
    print(" detections matching no true particle at all (any size):", len(fp), "of", len(sel), "strengths", np.round(np.percentile([b["strength"] for b in fp], [10, 50, 90]), 1) if fp else "-")
