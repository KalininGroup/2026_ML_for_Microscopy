import pickle, sys
import numpy as np
res = pickle.load(open(sys.argv[1], "rb"))
for seed, r in res.items():
    rows = r["rows"]
    print("seed", seed, r["params"], r["check"], "n_all", r["n_all"])
    tp = [x for x in rows if x["tp"]]
    fp = [x for x in rows if not x["tp"]]
    print(" TP", len(tp), "FP", len(fp))
    # FP by nearest truth type
    kinds = {}
    for x in fp:
        if x["dnear"] <= 0.5 * x.get("tdeq", 0) + 5:
            k = "%s/d%d/a%s" % (x["shape"], int(x["tdeq"] // 10) * 10, "<3" if x["tasp"] < 3 else ">=3")
        else:
            k = "none(d>tol)"
        kinds[k] = kinds.get(k, 0) + 1
    print(" FP by nearest truth:", dict(sorted(kinds.items(), key=lambda kv: -kv[1])[:14]))
    def q(vals):
        v = np.array(vals, float)
        return "n=%d med %.2f p10 %.2f p90 %.2f" % (len(v), np.median(v), np.percentile(v, 10), np.percentile(v, 90)) if len(v) else "n=0"
    for key in ("zmin", "el", "Lm", "w", "area"):
        print("  %-5s TP %s | FP %s" % (key, q([x["ex"][key] for x in tp if key in x["ex"]]), q([x["ex"][key] for x in fp if key in x["ex"]])))
    print("  deq   TP", q([x["deq"] for x in tp]), "| FP", q([x["deq"] for x in fp]))
    # threshold sweeps: what a stricter cut would do (TP kept / FP kept)
    for key, cuts in (("zmin", [-4, -5, -6, -7, -8, -10, -12]), ("w", [3, 4, 5, 6, 8, 10]), ("Lm", [20, 30, 40, 60, 80])):
        out = []
        for c in cuts:
            if key == "zmin":
                a = sum(1 for x in tp if x["ex"]["zmin"] <= c); b = sum(1 for x in fp if x["ex"]["zmin"] <= c)
            else:
                a = sum(1 for x in tp if x["ex"][key] >= c); b = sum(1 for x in fp if x["ex"][key] >= c)
            out.append("%s%s:%d/%d" % (key, c, a, b))
        print("  sweep (TP/FP kept):", " ".join(out))
