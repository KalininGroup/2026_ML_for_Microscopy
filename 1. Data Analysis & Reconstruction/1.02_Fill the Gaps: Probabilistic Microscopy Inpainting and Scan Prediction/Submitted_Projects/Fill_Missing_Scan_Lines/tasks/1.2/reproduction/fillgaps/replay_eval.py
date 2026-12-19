"""Run replay comparisons and score them with the organizer evaluator (missing pixels)."""
from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import data, metrics, replay as RP, uncertainty as U

_FACT = {}


def _job(args):
    seq, recs, rname, pname, frac = args
    raws = [data.read_raw(r["name"]) for r in recs]
    frames = [data.gray(a) for a in raws]
    names = [r["name"] for r in recs]
    policy = _FACT["policies"][pname](frames)
    rec = _FACT["recons"][rname]()
    from . import registry
    cal = registry.replay_calibrator(_FACT.get("cals", {}), rname, pname)

    def score(t, recon, std, mask):
        if not mask.any():
            return {}
        std = U.floor_std(std, np.where(mask, 0.0, recon), mask)
        return metrics.score(raws[t], recon, mask, cal.apply(std, mask) if cal is not None else std)

    out = RP.replay(frames, names, policy, rec, frac, score)
    for r in out:
        r.update(sequence=seq, group=recs[0]["group"], split=recs[0]["split"], recon=rname, policy=pname, fraction=frac)
    return out


def run(seqs, recons, policies, fractions, workers=10, cals=None, skip=()):
    """seqs: {id: [frame records]}; recons: {name: factory()}; policies: {name: factory(frames)}."""
    _FACT.update(recons=recons, policies=policies, cals=cals or {})
    jobs = [(s, recs, rn, pn, f) for s, recs in seqs.items() for rn in recons for pn in policies for f in fractions
            if (rn, pn) not in skip]
    if workers <= 1:
        res = [_job(j) for j in jobs]
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            res = list(ex.map(_job, jobs))
    return [r for rr in res for r in rr]


def save(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r if not k.startswith("_")))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
