import json, math, sys, numpy as np
from collections import defaultdict
def g(e, t): return math.exp(-((e / t) ** 2))
def case_score(p, t):
    s = g(p["defocus_nm"] - t["defocus_nm"], 5) * g(p["astigmatism_nm"] - t["astigmatism_nm"], 3)
    w = min(1.0, t["astigmatism_nm"] / 3); d = abs((p["astigmatism_deg"] - t["astigmatism_deg"] + 90) % 180 - 90)
    return 100 * s * ((1 - w) + w * g(d, 10))
def report(pred, truth, verbose=False):
    P = {p["case"]: p for p in pred}; by = defaultdict(list); errs = defaultdict(list)
    for t in truth:
        p = P[t["case"]]; s = case_score(p, t); by[t["dose"]].append(s)
        errs["ddf"].append(p["defocus_nm"] - t["defocus_nm"]); errs["da1"].append(p["astigmatism_nm"] - t["astigmatism_nm"])
        if verbose and s < 50: print("  bad", t["case"], t["dose"], "truth %.1f %.1f %.0f" % (t["defocus_nm"], t["astigmatism_nm"], t["astigmatism_deg"]), "pred %.1f %.1f %.0f" % (p["defocus_nm"], p["astigmatism_nm"], p["astigmatism_deg"]), "score %.0f" % s)
    allsc = [s for v in by.values() for s in v]
    print("MEAN %.1f" % np.mean(allsc), {k: round(np.mean(v), 1) for k, v in sorted(by.items())},
          "median ddf %.2f mad %.2f | median da1 %.2f" % (np.median(errs["ddf"]), np.median(np.abs(np.array(errs["ddf"]) - np.median(errs["ddf"]))), np.median(errs["da1"])))
    return np.mean(allsc)
if __name__ == "__main__":
    report(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), verbose="-v" in sys.argv)
