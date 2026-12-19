"""Training facts needed by the method: vacuum, formula conventions, orientation of rectangular cells, prototype coverage."""
import collections, re, numpy as np
from math import gcd
from functools import reduce
from data import load
D = load("train")
th = np.array([np.ptp(d["x"][:, 2]) * d["abc"][2] for d in D]); v = np.array([d["abc"][2] for d in D]) - th
print("c - thickness percentiles", np.percentile(v, [0, 5, 50, 95, 100]).round(2))
def count(f): 
    c = collections.Counter()
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f): c[e] += int(n or 1)
    return c
full = [collections.Counter(d["el"]) == count(d["formula"]) for d in D]; print("formula of the prompt = whole cell:", np.mean(full))
mult = [len(d["el"]) / sum(count(d["formula"]).values()) for d in D]; print("cell / formula", collections.Counter(mult).most_common(6))
red = [reduce(gcd, count(d["formula"]).values()) for d in D]; print("gcd of prompt formula", collections.Counter(red))
A = lambda d: tuple(sorted(collections.Counter(d["el"]).values())) ; fam = collections.Counter(A(d) for d in D); print("anonymous formulas", len(fam), "once", sum(v == 1 for v in fam.values()), fam.most_common(6))
r = [d for d in D if abs(d["ang"][2] - 90) < .6 and abs(d["abc"][0] - d["abc"][1]) > .05]; print("rectangular", len(r), "a<b", np.mean([d["abc"][0] < d["abc"][1] for d in r])); print("other angles", collections.Counter(int(d["ang"][2]) for d in D))
