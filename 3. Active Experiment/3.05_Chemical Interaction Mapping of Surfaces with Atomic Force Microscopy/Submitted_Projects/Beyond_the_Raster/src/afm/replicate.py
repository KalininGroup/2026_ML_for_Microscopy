"""Prospective replication of the primary study's first common time point."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from scipy.stats import binomtest

from .evaluate import score
from .experiment import protocol, scan
from .measure import session
from .reference import grid
from .report import predict, reference
from .setup import ROOT, REAL, RESULTS, instrument, save_json


def repeat(args):
    method, seed, scenario, seconds = args
    p = protocol()
    p["time_s"] = [seconds]
    probe = instrument(REAL)
    with session(REAL, p, p["scenarios"][scenario], seed) as meter:
        scan(meter, method, probe, p, benchmark=True)
    assert len(meter.history) == 300 and np.isclose(meter.history[-1].seconds, seconds)
    pred = predict(method, meter.history, probe, grid(p), p["heights_A"])
    return dict(seed=seed, method=method, **score(reference("real"), pred, p))


def replicate(workers):
    spec = json.loads((ROOT / "replication.json").read_text())
    seeds = spec["seeds"]
    p = protocol()
    assert not set(seeds).intersection(p["development_seeds"] + p["held_out_seeds"])
    assert len(set(seeds)) == len(seeds)
    tasks = [(m, s, spec["scenario"], spec["seconds"]) for s in seeds for m in spec["methods"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = list(pool.map(repeat, tasks))
    summary = {}
    contrasts = {}
    for method in spec["methods"]:
        rows = [r for r in data if r["method"] == method]
        count = sum(r["hit"] for r in rows)
        ci = binomtest(count, len(rows)).proportion_ci()
        item = dict(passed=count, n=len(rows), exact_95=[ci.low, ci.high])
        for k in ("total", "near_contrast", "coverage", "width", "contrast_by_z"):
            values = [r[k] for r in rows]
            item[k] = np.mean(values, axis=0).tolist()
            item[k+"_sd"] = np.std(values, axis=0, ddof=1).tolist()
        contrasts[method] = np.array([r["near_contrast"] for r in rows])
        summary[method] = item
    delta = contrasts["adaptive"] - contrasts["fixed"]
    summary["paired_difference_meV"] = dict(mean=float(delta.mean()), sd=float(delta.std(ddof=1)))
    save_json(RESULTS / "replication.json", dict(spec=spec, summary=summary, trials=data))
    print(summary)
