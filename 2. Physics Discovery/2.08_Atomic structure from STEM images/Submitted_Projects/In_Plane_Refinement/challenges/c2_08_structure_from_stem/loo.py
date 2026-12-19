"""Runs solve.py on the training crystals themselves, each one removed from its own references: the data on which the final choice is learned. python loo.py WORKERS"""
import json, sys, time
import numpy as np
import solve as S
from solve import ROOT, References, score, split


class Without:
    """The references without one crystal."""
    def __init__(self, refs, own): self.r, self.own = refs, own
    def options(self, f): return (o for o in self.r.options(f) if o[0]["id"] != self.own)


def work(i):
    d = QUERY[i]; t = time.time()
    try: p = S.solve(d, Without(REFS, d["id"]))
    except Exception as e: return d["id"], None, f"{type(e).__name__} {e}", time.time() - t, None
    if p:
        for q in [p] + p["others"]: q["score"] = score(q, d)
    return d["id"], p, "", time.time() - t, p and p["score"]


if __name__ == "__main__":
    from multiprocessing import Pool
    QUERY, _ = split(); REFS = References(QUERY); out = []
    with Pool(int(sys.argv[1])) as pool:
        for r in pool.imap_unordered(work, range(len(QUERY)), chunksize=2):
            out.append(r)
            if len(out) % 200 == 0: print(len(out), flush=True)
    json.dump(out, open(ROOT / "outputs/2.08/solve_loo.json", "w"), default=float); m = [r[4]["rmsA"] for r in out if r[4] and r[4]["rmsA"] is not None]; print("done", len(out), "matched", len(m) / len(out), "RMSD", np.mean(m))
