"""Paired A-vs-C comparison, phase 3 (run against the c/inference tree): axis-recovery accuracy.

    PYTHONPATH=$HOME/ch-c-inference/src python scripts/ac_axes.py runs/ac_9801.json

Near-hit cannot separate A and C (both 1.000), so this compares what A specialises in: how close
each method's recovered axes are to the true ones, on the identical items phase 1 exported. C's
axes are the AxisFit its `infer` returns (template-correlation search); A's are the symmetry fit.
"""
import hashlib, json, sys
from multiprocessing import Pool
import numpy as np

from ch_team import simulate

LEVELS = ("easy", "medium", "hard")
PROFILES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
FIELDS = ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip")
_M = None


def _init():
    global _M
    from ch_team.inference import CascadeMatcher
    _M = CascadeMatcher()


def _run(pe):
    _, ax = _M.infer(pe)
    return {f: float(getattr(ax, f)) for f in FIELDS}


def main():
    bank = json.load(open(sys.argv[1]))
    rows = bank["rows"]
    pes = []
    for li, l in enumerate(LEVELS):
        for pi, p in enumerate(PROFILES):
            pes += [it.pe for it in simulate.draw(bank["per_cell"], l, p, seed=bank["seed"] + 101 * li + 17 * pi)]
    for pe, r in zip(pes, rows):
        h = hashlib.sha1(np.ascontiguousarray(pe["didv"], dtype=np.float64).tobytes()).hexdigest()[:16]
        assert h == r["map"]
    with Pool(7, initializer=_init) as pool:
        res = pool.map(_run, pes, chunksize=4)
    json.dump(res, open(sys.argv[1].replace(".json", "_caxes.json"), "w"))

    lev = np.array([r["level"] for r in rows])
    print(f"axis recovery, seed {bank['seed']}, n = {len(rows)}: median |recovered - true|  (all / hard)")
    print(f"{'field':<10} {'A all':>8} {'C all':>8}   {'A hard':>8} {'C hard':>8}   A better on")
    for f in FIELDS:
        ea = np.array([abs(r["a_axes"][f] - r["true_axes"][f]) for r in rows])
        ec = np.array([abs(c[f] - r["true_axes"][f]) for c, r in zip(res, rows)])
        print(f"{f:<10} {np.median(ea):8.4f} {np.median(ec):8.4f}   {np.median(ea[lev == 'hard']):8.4f} "
              f"{np.median(ec[lev == 'hard']):8.4f}   {np.mean(ea < ec):.0%} of items")


if __name__ == "__main__":
    main()
