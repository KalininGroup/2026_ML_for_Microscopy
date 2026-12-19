"""Paired A-vs-C comparison, phase 1 (run in the a/axis-fit tree): export the bank.

    PYTHONPATH=src python scripts/ac_export.py --per-cell 33 --seed 9801 --out runs/ac_9801.json

For every item of a self-minted bank: a hash of the map (so phase 2 can prove it scores the same
items), the truth, the true axes, module A's fitted axes (from the fit cache), and module A's own
shipped prediction (match_best with the D-033 margin, D-018 rule at T=0). Phase 2,
`scripts/ac_run_c.py`, runs C's `infer` on the identical items in the c/inference tree.
"""
import argparse, hashlib, json, time
import numpy as np
from cascade_hunters.baseline import Baseline

from ch_team import simulate, cache
from ch_team.a_inference import posterior, box_argmax
from ch_team.nuisance import match_best

LEVELS = ("easy", "medium", "hard")
PROFILES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
FIELDS = ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip")


def map_hash(pe):
    return hashlib.sha1(np.ascontiguousarray(pe["didv"], dtype=np.float64).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=33)
    ap.add_argument("--seed", type=int, default=9801)
    ap.add_argument("--out", default="runs/ac_9801.json")
    a = ap.parse_args()

    B = Baseline()
    t0 = time.time()
    rows = []
    for li, l in enumerate(LEVELS):
        for pi, p in enumerate(PROFILES):
            items = simulate.draw(a.per_cell, l, p, seed=a.seed + 101 * li + 17 * pi)
            fits = cache.fit_many(items)
            for k, (it, f) in enumerate(zip(items, fits)):
                t1 = time.time()
                name, scores, used = match_best(it.pe, f, matcher=B)
                (th, ep, ww), _ = box_argmax(posterior(scores, 0.0))
                rows.append(dict(
                    level=l, profile=p, k=k, map=map_hash(it.pe),
                    truth=dict(theta=it.answer["theta"], eps=it.answer["eps"], w0w1=it.answer["w0w1"]),
                    true_axes={x: float(getattr(it.axes, x)) for x in FIELDS},
                    a_axes={x: float(getattr(f, x)) for x in FIELDS},
                    a_pred=dict(theta=float(th), eps=float(ep), w0w1=float(ww), used=used,
                                match_s=time.time() - t1)))
    json.dump(dict(seed=a.seed, per_cell=a.per_cell, fit_hash=cache.source_hash(), rows=rows),
              open(a.out, "w"), indent=1)
    print(f"exported {len(rows)} items, fit hash {cache.source_hash()}, {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
