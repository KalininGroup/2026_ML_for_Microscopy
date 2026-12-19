import json
d = json.load(open("<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles/exp1.json"))
lo, hi, alo, ahi = 40.0, 120.0, 3.0, 50.0
for seed, v in d.items():
    print("SEED", seed, v["check"])
    reasons = {}
    for r in v["wanted"]:
        near = r["dist"] <= r["tol"]
        if not near:
            key = "no detection near (dist %.0f tol %.0f) nearest det l=%.0f w=%.0f" % (r["dist"], r["tol"], r["l"], r["w"])
        else:
            ok = lo <= r["mD"] <= hi and alo / 1.2 <= r["mA"] <= ahi * 1.2 and r["l"] <= 360
            if ok:
                key = "pass"
            elif r["mD"] < lo:
                key = "det near but D too small (mD %.1f mA %.1f l %.0f w %.0f dep %.1f) trueD %.1f" % (r["mD"], r["mA"], r["l"], r["w"], r["depth"], r["D"])
            elif r["mD"] > hi:
                key = "det near but D too big (mD %.1f)" % r["mD"]
            else:
                key = "det near but aspect low (mD %.1f mA %.2f l %.0f w %.0f fill %.2f) trueD %.1f" % (r["mD"], r["mA"], r["l"], r["w"], r["fill"], r["D"])
        reasons.setdefault(key.split(" (")[0].split(" nearest")[0], []).append(key)
    for k, lst in reasons.items():
        print("  %-45s %d" % (k, len(lst)))
        if k != "pass":
            for s in lst:
                print("      ", s)
    nf = len(v["found"]); nfalse = sum(1 for r in v["found"] if r["dist"] > r["tol"])
    print("  found", nf, "false", nfalse)
    for r in v["found"]:
        if r["dist"] > r["tol"]:
            print("      FALSE nearest true D=%.1f A=%.1f s=%s dist=%.0f | mD=%.1f mA=%.1f l=%.0f w=%.0f dep=%.1f" % (r["D"], r["A"], {k: round(x, 1) for k, x in r["s"].items()}, r["dist"], r["mD"], r["mA"], r["l"], r["w"], r["depth"]))
