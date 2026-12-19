"""The empty space above the layer (c - thickness) is a convention of the database, not visible in the image and not a property of the material: learned from the
training crystals because the score compares whole cells. python cell.py = 5-fold check"""
import collections, pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict
from solve import ROOT, EDGE, group, zr
from heights import en


def gaps(D): return {d["id"]: d["abc"][2] * (1 - np.ptp(d["x"][:, 2])) for d in D}


def row(o, t, G):
    c = collections.Counter(o["el"]); role = sorted(c, key=lambda e: (-c[e], en(e))); r = o["refs"]; n = len(o["el"])
    f = [t, abs(np.linalg.det(o["L"])), n, t / n, np.median([G[q["ref"]] for q in r[:5]]), G[r[0]["ref"]], np.ptp(r[0]["h"]) + G[r[0]["ref"]] - t, np.median([np.ptp(q["h"]) + G[q["ref"]] for q in r[:5]]) - t]
    for s in range(3): f += [zr(role[s])[0], zr(role[s])[1], en(role[s]), group(role[s])] if s < len(role) else [np.nan] * 4
    return f


def data(T, G): return np.array([row(o, np.ptp(o["truth"]), G) for o in T], float), np.array([G[o["id"]] for o in T])
def model(k=0): return HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=.04, min_samples_leaf=15, max_features=.6, random_state=k)


class Cell:
    def __init__(self, T, D): self.G = gaps(D); X, y = data(T, self.G); self.m = [model(k).fit(X, y) for k in range(4)]
    def __call__(self, o, t): return float(np.mean([m.predict(np.array([row(o, t, self.G)], float))[0] for m in self.m]))


if __name__ == "__main__":
    from solve import split
    D = split()[0]; T = [o for o in pickle.load(open(ROOT / "outputs/2.08/transfer_train.pkl", "rb")) if o["refs"]]; X, y = data(T, gaps(D)); p = cross_val_predict(model(), X, y, cv=5)
    for nm, q in (("always 15 A", EDGE), ("closest reference", X[:, 5]), ("learned", p)): print(nm, "mean error %.3f A" % abs(y - q).mean())
