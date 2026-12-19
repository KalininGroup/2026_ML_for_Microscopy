"""Offset-corrected F1 restricted to the overlap of the true +-3 um window and the window the skill searched
(reading window moved by the hidden offset): the part of the check window the skill could not be asked about is left out."""
import sys, json, io, contextlib, numpy as np
sys.path.insert(0, ".")
from skillfactory import evaluator, config
sys.path.insert(0, str(config.MLM3))
with contextlib.redirect_stdout(io.StringIO()):
    from mlm3 import skills
for path in sys.argv[1:]:
    d = json.load(open(path)); npass = 0; out = []
    for r in d["runs"]:
        pdg = r["check"]["position_diagnostic"]; off = np.array(pdg["offset_corrected"]["offset_nm"])
        cx, cy = r["result"]["decisions"]["start_nm"]        # the reading (= truth centre) at the start
        p = r["params"]
        allp = skills._particles("MgO_Au_ZnO_powder", cx - 4500, cy - 4500, cx + 4500, cy + 4500)
        lo = np.maximum([cx - 3000, cy - 3000], [cx - 3000 + off[0], cy - 3000 + off[1]])
        hi = np.minimum([cx + 3000, cy + 3000], [cx + 3000 + off[0], cy + 3000 + off[1]])
        inside = lambda x, y: lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]
        want = [q for q in allp if p["size_nm"][0] <= q["equivalent_diameter_nm"] <= p["size_nm"][1]
                and p["aspect"][0] <= skills._aspect(q) <= p["aspect"][1] and inside(q["x_nm"], q["y_nm"])]
        F = np.array(r["result"]["positions_nm"], float).reshape(-1, 2) + off
        F = np.array([f for f in F if inside(*f)]).reshape(-1, 2)
        tp, f1 = evaluator._f1_bench_rule(F, want)
        npass += f1 >= 0.6
        area = float(np.prod(hi - lo)) / 36e6
        out.append(r["seed"])
        print(path.split("/")[1], r["seed"], "overlap %.0f%%" % (100 * area), "true", len(want), "found", len(F), "tp", tp,
              "F1 fair %.3f" % f1, "(corr %.3f)" % pdg["offset_corrected"]["f1"])
    print(path, "fair pass", npass, "/", len(d["runs"]))
