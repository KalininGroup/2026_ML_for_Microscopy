"""Spread of the shadow depth among vacancies and among normal sites (development images, full)."""
import json, numpy as np
from multiprocessing import Pool
from direct import *
PAR = json.load(open(ROOT / "outputs/1.25/par.json"))
def one(i):
    I, d = load(i); x, a, e, l, _ = detect(I, np.ones((N, N), bool), PAR); h = match(x, d); return a, e, h >= 0, l
if __name__ == "__main__":
    with Pool(8) as p: Q = p.map(one, split()[0])
    a, e, h, l = (np.concatenate([q[k] for q in Q]) for k in range(4)); print("error from noise", np.median(e).round(3), "| vacancies: mean %.3f sd %.3f quantiles" % (a[h].mean(), a[h].std()), np.quantile(a[h], [.01, .05, .5, .95]).round(2), "| others mean %.3f sd %.3f" % (a[~h].mean(), a[~h].std()), np.quantile(a[~h], [.05, .5, .95, .99, .999]).round(2))
    rb = lambda z: (np.quantile(z, .84) - np.quantile(z, .16)) / 2
    PAR.update(mean=float(np.median(a[h])), sd=float(max(.02, rb(a[h]) ** 2 - np.median(e) ** 2) ** .5), sd0=float(max(.01, rb(a[~h]) ** 2 - np.median(e) ** 2) ** .5), prior=float(h.mean())); print(PAR); json.dump(PAR, open(ROOT / "outputs/1.25/par.json", "w"))
    o = np.argsort(-l); tp = np.cumsum(h[o]); P = tp / np.arange(1, len(o) + 1); R = tp / h.sum(); f = 2 * P * R / (P + R); print("full images, development: best F1 on sites %.3f at P %.3f R %.3f" % (f.max(), P[f.argmax()], R[f.argmax()]))
