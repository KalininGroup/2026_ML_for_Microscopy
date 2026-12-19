"""Dose on a selenium site for three assumed beam widths. python beam_width.py WORKERS  -> results/beam_width.json
A measured pixel also irradiates its neighbours. How much depends on the width of the beam, which the images do not tell: 73, 100 and 121 pm (full width at half maximum) are compared.
The detection does not use the width: only the dose changes."""
import json, os, pathlib, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import get_context
import scan
from scan import *
WIDTHS = (73, 100, 121); CASES = {"aimed": ({}, {}, 5), "aimed, drift correction": (dict(track=True), {}, 3), "visits to random places 2": ({}, dict(where="random", stop=(np.inf, np.inf), rounds=2), 3), "visits to random places 9": ({}, dict(where="random", stop=(np.inf, np.inf), rounds=9), 3)}


def one(a):
    name, i, s = a; I, d = load(i); b, k, _ = CASES[name]; o = two_pass(I, s * 1000 + i, Beam(**b), **k); r = []
    for w in WIDTHS: scan.SPOT = w / PM / 2.3548; r.append(float(at(spots(o["hit"]), o["x"]).mean()))
    return name, o["share"], r


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as p: R = p.map(one, [(n, int(i), s) for n, c in CASES.items() for s in range(c[2]) for i in split()[2]], chunksize=1)
    T = [dict(name=n, all_electrons=round(float(np.mean([r[1] for r in R if r[0] == n])), 4), dose_on_selenium={w: round(float(np.mean([r[2][k] for r in R if r[0] == n])), 4) for k, w in enumerate(WIDTHS)}) for n in CASES]
    (pathlib.Path(__file__).resolve().parent / "results/beam_width.json").write_text("[\n" + ",\n".join(map(json.dumps, T)) + "\n]\n"); [print(t) for t in T]
