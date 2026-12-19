import json
d = json.load(open("<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles/exp1.json"))
lo, hi, alo, ahi = 40.0, 120.0, 3.0, 50.0
# measured vs true width / length for clean detections
import numpy as np
for seed, v in d.items():
    rows = [r for r in v["found"] + v["wanted"] if "L" in r["s"] and r["dist"] < 10 and r["w"] > 0 and r["mA"] > 3.5]
    wr = np.array([r["w"] / r["s"]["d"] for r in rows]); lr = np.array([r["l"] / r["s"]["L"] for r in rows])
    dw = np.array([r["w"] - r["s"]["d"] for r in rows]); dl = np.array([r["l"] - r["s"]["L"] for r in rows])
    print(seed, "n", len(rows), "w/d mean %.3f  w-d mean %.2f nm | l/L mean %.3f  l-L mean %.2f nm" % (wr.mean(), dw.mean(), lr.mean(), dl.mean()))
for seed, v in d.items():
    ntrue = v["check"]["true"]
    for fz in (1.0, 0.866):          # foreshortening divisor removed (fz=1) or kept (0.866)
        for dw in (0.0, 2.0, 3.0):       # width reduction in nm
            for thr in (40.0, 42.0):
                keep = 0; tp = 0
                for r in v["found"]:
                    w = max(r["w"] - dw, 1.0); l = r["l"]
                    if r["mA"] < 1.8:
                        Dm = r["mD"]; A = r["mA"]
                    else:
                        lc = l / fz
                        Dm = (1.5 * w * w * lc) ** (1 / 3.0); A = lc / w
                    if thr <= Dm <= hi and alo / 1.2 <= A <= ahi * 1.2:
                        keep += 1
                        if r["dist"] <= r["tol"] and lo <= r["D"] <= hi and alo <= r["A"] <= ahi:
                            tp += 1
                f1 = 2 * tp / (keep + ntrue)
                print("seed %s fz=%.3f dw=%.1f thr=%.0f: keep %d tp %d F1 %.3f (base F1 %.3f)" % (seed, fz, dw, thr, keep, tp, f1, v["check"]["f1"]))
