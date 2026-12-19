import json, numpy as np, os
import diag
R = os.path.join(os.path.dirname(__file__), "..", "results")
def load(split_dir, seeds):
    rows = []
    for s in seeds: rows += json.load(open(os.path.join(R, split_dir, "table_%d.json" % s)))
    return rows
def matrix(rows, cols):
    return np.array([[r["features"][c] for c in cols] for r in rows], float)
def labels(rows): return np.array([r["cause"] for r in rows])
