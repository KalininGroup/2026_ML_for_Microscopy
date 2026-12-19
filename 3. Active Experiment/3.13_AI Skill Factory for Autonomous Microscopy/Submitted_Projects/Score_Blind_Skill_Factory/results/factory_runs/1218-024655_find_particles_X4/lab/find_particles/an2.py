import json, math, collections
import numpy as np
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
d = json.load(open(LAB + "exp1.json"))
# detections: x, y, eqd, a, de, dA, L, W, dark
for seed in ("86", "432"):
    o = d[seed]; det = o["det"]; truth = o["truth"]
    print("seed", seed)
    rows = collections.defaultdict(list)
    for (x, y, D, s, mat) in truth:
        near = [(math.hypot(x - dd[0], y - dd[1]), dd) for dd in det if math.hypot(x - dd[0], y - dd[1]) <= 0.4 * D + 3]
        if len(near) != 1:
            continue
        dd = near[0][1]
        if "L" in s:
            shape = "rod"
            rows[shape].append((s["d"], s["L"], dd[5], dd[6], dd[7], dd[8], D))
        elif "a" in s:
            rows["cube_" + mat].append((s["a"], D, dd[5], dd[6], dd[7], dd[8]))
        else:
            rows["other_" + mat].append((D, s, dd[5], dd[6], dd[7], dd[8]))
    for k, v in rows.items():
        v = np.array([[float(x) if not isinstance(x, dict) else 0 for x in r] for r in v])
        print(k, len(v))
        if k == "rod":
            print("  W-d  median %.1f  iqr %.1f..%.1f" % (np.median(v[:, 4] - v[:, 0]), *np.percentile(v[:, 4] - v[:, 0], [25, 75])))
            print("  L-L  median %.1f  iqr %.1f..%.1f" % (np.median(v[:, 3] - v[:, 1]), *np.percentile(v[:, 3] - v[:, 1], [25, 75])))
            print("  dA-D median %.1f iqr %.1f..%.1f; D range %.0f..%.0f; d range %.0f..%.0f; L/d %.2f..%.2f" % (np.median(v[:, 2] - v[:, 6]), *np.percentile(v[:, 2] - v[:, 6], [25, 75]), v[:, 6].min(), v[:, 6].max(), v[:, 0].min(), v[:, 0].max(), (v[:, 1]/v[:, 0]).min(), (v[:, 1]/v[:, 0]).max()))
        elif k.startswith("cube"):
            dAtrue = 2 * v[:, 0] / math.sqrt(math.pi)
            print("  dA-dAtrue median %.1f iqr %.1f..%.1f; a range %.0f..%.0f" % (np.median(v[:, 2] - dAtrue), *np.percentile(v[:, 2] - dAtrue, [25, 75]), v[:, 0].min(), v[:, 0].max()))
            print("  dark median %.2f" % np.median(v[:, 5]))
            # slope
            A = np.vstack([dAtrue, np.ones_like(dAtrue)]).T
            print("  fit dA = %.2f dAtrue + %.1f" % tuple(np.linalg.lstsq(A, v[:, 2], rcond=None)[0]))
        else:
            dtrue = v[:, 0]
            print("  dA-D median %.1f iqr %.1f..%.1f; D range %.0f..%.0f" % (np.median(v[:, 2] - dtrue), *np.percentile(v[:, 2] - dtrue, [25, 75]), dtrue.min(), dtrue.max()))
            print("  dark median %.2f" % np.median(v[:, 5]))
            A = np.vstack([dtrue, np.ones_like(dtrue)]).T
            print("  fit dA = %.2f D + %.1f" % tuple(np.linalg.lstsq(A, v[:, 2], rcond=None)[0]))
    # population counts in truth (whole box)
    c = collections.Counter()
    for (x, y, D, s, mat) in truth:
        c[("rod" if "L" in s else ("cube" if "a" in s else "sph"), mat)] += 1
    print(c)
    for kind in ("rod", "cube", "sph"):
        Ds = [D for (x, y, D, s, mat) in truth if ("rod" if "L" in s else ("cube" if "a" in s else "sph")) == kind]
        if Ds:
            print(kind, "D percentiles 5/25/50/75/95:", np.percentile(Ds, [5, 25, 50, 75, 95]).round(1))
    asp = [s["L"] / s["d"] for (x, y, D, s, mat) in truth if "L" in s]
    print("rod aspect min/median/max", min(asp), np.median(asp), max(asp))
