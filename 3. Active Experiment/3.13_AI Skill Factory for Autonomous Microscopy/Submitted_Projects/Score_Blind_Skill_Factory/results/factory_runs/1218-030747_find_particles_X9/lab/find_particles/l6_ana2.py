import pickle, sys
import numpy as np
res = pickle.load(open(sys.argv[1], "rb"))
for seed, r in res.items():
    rows = [x for x in r["rows"] if "tdeq" in x and x["dnear"] <= 0.5 * x["tdeq"] + 5 and x["shape"] == "rod"]
    print("seed", seed, r["params"], "rod rows matched to a rod:", len(rows))
    td = np.array([x["tdeq"] for x in rows]); md = np.array([x["deq"] for x in rows])
    ta = np.array([x["tasp"] for x in rows]); me = np.array([x["ex"].get("el", np.nan) for x in rows])
    mw = np.array([x["ex"].get("w", np.nan) for x in rows]); mL = np.array([x["ex"].get("Lm", np.nan) for x in rows])
    c = np.polyfit(td, md, 1)
    print("  measured deq = %.3f * true + %.2f ; resid std %.2f ; ratio med %.3f" % (c[0], c[1], np.std(md - np.polyval(c, td)), np.median(md / td)))
    for lo_, hi_ in ((5, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 50), (50, 70), (70, 130)):
        s = (td >= lo_) & (td < hi_)
        if s.sum() >= 3:
            print("   true deq %3d-%3d n=%3d  measured med %.1f p10 %.1f p90 %.1f   asp true med %.1f meas el med %.1f  z med %.1f" % (
                lo_, hi_, s.sum(), np.median(md[s]), np.percentile(md[s], 10), np.percentile(md[s], 90), np.median(ta[s]), np.nanmedian(me[s]),
                np.median([x["ex"]["zmin"] for x, k in zip(rows, s) if k])))
    # aspect dependence of measured / true
    for a0, a1 in ((2, 3), (3, 5), (5, 10), (10, 60)):
        s = (ta >= a0) & (ta < a1)
        if s.sum() >= 3:
            print("   true asp %2d-%2d n=%3d  meas/true deq med %.2f  el/true asp med %.2f" % (a0, a1, s.sum(), np.median(md[s] / td[s]), np.nanmedian(me[s] / ta[s])))
    # wanted rods missed entirely?  (wanted list vs rows tp)
