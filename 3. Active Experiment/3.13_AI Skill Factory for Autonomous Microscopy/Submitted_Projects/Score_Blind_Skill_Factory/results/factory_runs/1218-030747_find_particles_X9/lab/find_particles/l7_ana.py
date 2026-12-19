import pickle, sys, math
import numpy as np
res = pickle.load(open(sys.argv[1], "rb"))
for seed, r in res.items():
    rows = r["rows"]
    print("seed", seed, r["params"], r["check"], "n_all", r["n_all"])
    tp = [x for x in rows if x["tp"]]
    fp = [x for x in rows if not x["tp"]]
    print(" returned", len(rows), "tp", len(tp), "fp", len(fp))
    print(" wanted (shape, deq, asp) first 40:")
    W = r["wanted"]
    ws = sorted(W, key=lambda w: w[3])
    print("  wanted deq quantiles", np.percentile([w[3] for w in W], [0, 10, 25, 50, 75, 100]).round(1),
          "asp q", np.percentile([w[4] for w in W], [0, 25, 50, 75, 100]).round(1),
          "shapes", {s: sum(1 for w in W if w[2] == s) for s in set(w[2] for w in W)})
    print(" TP: deq(meas) vs tdeq, ae vs tasp, zmin")
    for x in sorted(tp, key=lambda x: x["deq"]):
        print("   deq %5.1f ae %5.1f zmin %6.1f | shape %s tdeq %5.1f tasp %5.1f" % (x["deq"], x["ae"], x["ex"].get("zmin", 0), x.get("shape"), x.get("tdeq", 0), x.get("tasp", 0)))
    print(" FP (sorted by deq): deq ae zmin w Lm | nearest shape tdeq tasp dnear")
    for x in sorted(fp, key=lambda x: x["deq"]):
        e = x["ex"]
        print("   deq %5.1f ae %5.1f zmin %6.1f w %5.1f Lm %6.1f | %s tdeq %s tasp %s dnear %.0f" % (
            x["deq"], x["ae"], e.get("zmin", 0), e.get("w", 0), e.get("Lm", 0), x.get("shape"),
            "%.0f" % x["tdeq"] if "tdeq" in x else "-", "%.1f" % x["tasp"] if "tasp" in x else "-", x["dnear"]))
    # kinds of FP by nearest particle
    kinds = {}
    for x in fp:
        k = (x.get("shape"), "near" if x["dnear"] < 0.5 * x.get("tdeq", 0) + 5 else "far")
        kinds[k] = kinds.get(k, 0) + 1
    print(" FP kinds", kinds)
    # missed wanted
    pos = np.array([[x["x"], x["y"]] for x in rows])
    miss = []
    for w in W:
        d = np.hypot(pos[:, 0] - w[0], pos[:, 1] - w[1]) if len(pos) else np.array([1e9])
        if d.min() > 0.5 * w[3] + 5:
            miss.append(w)
    print(" missed wanted:", len(miss), [(w[2], round(w[3]), round(w[4], 1)) for w in miss])
