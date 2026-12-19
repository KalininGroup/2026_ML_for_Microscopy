"""Rectangular training cells: is a drawn along the image rows or columns? And the global image law: exponent of Z, width, noise."""
import numpy as np, sys
src = open("look_forward.py").read().split("for k in (0, 1, 2")[0]; exec(src)
from multiprocessing import Pool
def one(k):
    d = D[k]; im = d["img"].astype(float); return [float(ncc(im, render(d, .05, .4, 1.7, s))[0]) for s in (False, True)] + d["abc"][:2].tolist()
def law(k):
    d = D[k]; im = d["img"].astype(float); return [[float(ncc(im, render(d, .05, sg, p, False))[0]) for sg in (.35, .4, .45, .5)] for p in (1.3, 1.5, 1.7, 1.9, 2.1)]
if __name__ == "__main__":
    K = [i for i, d in enumerate(D) if abs(d["ang"][2] - 90) < .6 and abs(d["abc"][0] / d["abc"][1] - 1) > .05][::6]; H = [i for i, d in enumerate(D) if d["ang"][2] == 120 and len(set(d["el"])) > 1][::25]
    with Pool(20) as p: R = np.array(p.map(one, K)); L = np.array(p.map(law, H))
    print(len(R), "a on rows", ((R[:, 0] > R[:, 1] + .05)).mean(), "a on columns", ((R[:, 1] > R[:, 0] + .05)).mean(), "a<b given rows", (R[:, 2] < R[:, 3])[R[:, 0] > R[:, 1] + .05].mean(), "given columns", (R[:, 2] < R[:, 3])[R[:, 1] > R[:, 0] + .05].mean())
    print(R[:12].round(2)); print("median ncc, rows p 1.3..2.1, cols sigma .35...5\n", np.median(L, 0).round(4))
