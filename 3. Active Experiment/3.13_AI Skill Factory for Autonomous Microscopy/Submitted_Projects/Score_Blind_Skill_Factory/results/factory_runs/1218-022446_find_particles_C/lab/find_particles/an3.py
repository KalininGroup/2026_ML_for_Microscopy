import pickle, collections, itertools
import numpy as np
D = "<repo>/results/factory_runs/1218-022446_find_particles_C/lab/find_particles/"
data = {s: pickle.load(open(D + "exp1_%d.pkl" % s, "rb")) for s in (284, 20)}

def est(det, c):
    L, W, dA = det[6], det[7], det[5]
    return np.exp(c[0] * np.log(L) + c[1] * np.log(W) + c[2] * np.log(dA) + c[3])

c_reg = (-0.939, -0.613, 2.46, -0.034)
for name, fn in (("reg", lambda d: est(d, c_reg)), ("cur", lambda d: d[2])):
    for amin in (2.0, 2.5, 3.0, 4.0):
        for t in (30, 34, 38, 42, 46):
            res = []
            for s, d in data.items():
                wanted = [p for p in d["ps"] if p["population"] == "ZnO rod" and p["equivalent_diameter_nm"] >= 40]
                tp = set(); nf = 0
                for det, b in d["rows"]:
                    if det[3] < amin or det[1] != det[1]: continue
                    e = fn(det)
                    if not (t <= e <= 130): continue
                    nf += 1
                    if b and b[1]["population"] == "ZnO rod" and b[1]["equivalent_diameter_nm"] >= 40: tp.add(b[1]["id"])
                pr = len(tp) / max(nf, 1); rc = len(tp) / len(wanted)
                res.append((nf, len(tp), 2 * pr * rc / max(pr + rc, 1e-9)))
            print(name, "amin", amin, "t", t, res)
