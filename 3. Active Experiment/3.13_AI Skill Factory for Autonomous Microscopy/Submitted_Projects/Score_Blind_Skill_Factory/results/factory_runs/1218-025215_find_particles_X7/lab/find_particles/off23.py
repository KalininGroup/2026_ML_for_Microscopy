"""Hybrid: base edge radius when the core is a flat dark plateau, relative-amplitude extent otherwise. usage: off23.py seed"""
import sys
sys.argv = [sys.argv[0], sys.argv[1]]
exec(open("results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/off22.py").read().split("for f, k in [(0.5")[0])


def flat_ratio(t, d):
    cs = CS[t]
    r_e = 0.5 * d["eq"] / mod.VOL_FACTOR / px
    row, col = d["row"], d["col"]
    rs = np.arange(0.0, max(r_e * 0.8, 1.0) + 1e-6, 0.5)
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rr = row + rs[:, None] * np.sin(th)[None, :]
    cc = col + rs[:, None] * np.cos(th)[None, :]
    v = ndi.map_coordinates(cs, [rr, cc], order=1, mode="nearest").mean(axis=1)
    m = float(v.mean())
    if m >= 0:
        return 9.0, 0.0
    return float(v.std() / abs(m)), m / SIG[t]


def hybrid(name, f, ksig, flat_thr, depth_thr):
    cs_ = []
    nb = 0
    for d in C:
        e = dict(d)
        use_base = False
        if not d["weak"]:
            fr, dep = flat_ratio(d["tile"], d)
            use_base = (fr < flat_thr) and (dep < -depth_thr)
        if use_base:
            nb += 1
        else:
            r = ext_rel(d["tile"], d, f, ksig)
            if r is None:
                e["weak"] = True
            else:
                e["eq"] = float(mod.VOL_FACTOR * r[0]); e["aspect"] = float(r[1]); e["weak"] = False
        cs_.append(e)
    rat = []
    for e in cs_:
        if e["weak"]:
            continue
        dist = np.hypot(truth[:, 0] - e["x"], truth[:, 1] - e["y"])
        i = int(np.argmin(dist))
        if dist[i] <= 0.5 * truth[i, 2] + 5 and wanted[i]:
            rat.append(e["eq"] / truth[i, 2])
    rat = np.array(rat)
    kept = mod._merge_views(cs_, px, False)
    sel = []
    for d in kept:
        if abs(d["x"] - p0[0]) > 3000 or abs(d["y"] - p0[1]) > 3000:
            continue
        if not (lo <= d["eq"] <= hi) or d["weak"] or d["aspect"] > 1.25 * ahi:
            continue
        sel.append(d)
    print(name, "base used", nb, score(sel), "ratio q10/25/50/75/90 " + " ".join("%.2f" % v for v in np.percentile(rat, [10, 25, 50, 75, 90])))


for flat_thr, depth_thr in [(0.35, 15), (0.5, 15), (0.35, 30), (0.5, 30), (0.5, 60)]:
    hybrid("hyb f.5 flat%.2f dep%d" % (flat_thr, depth_thr), 0.5, 2.5, flat_thr, depth_thr)
hybrid("hyb f.35 flat.5 dep30", 0.35, 2.5, 0.5, 30)
