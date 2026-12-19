"""Offline evaluator. No truth, diagnostics or score travels back to a scanner."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import h5py
import numpy as np
from scipy.integrate import quad
from scipy.constants import elementary_charge

from .baseline import interpolate
from .evaluate import contrast, rms, score
from .experiment import jobs, load_log, protocol
from .physics import weights
from .reconstruct import reconstruct, split
from .reference import forward_factor, grid, terms, truth
from .setup import REAL, RESULTS, RUNS, SYNTH, instrument, save_json

METHODS = ("raster", "uniform", "fixed", "adaptive")


@lru_cache
def reference(dataset):
    if dataset == "real":
        return dict(total=np.load(RUNS / "reference.npy"))
    return truth(protocol())


def predict(method, log, probe, xy, heights, **kwargs):
    if method in ("raster", "uniform"):
        pred = dict(total=interpolate(log, xy, heights, probe))
    else:
        pred = reconstruct(log, xy, heights, probe, **kwargs)
    pred.update(split(pred["total"], xy))
    return pred


def tail_shift(log, probe, heights):
    # Extra contribution of a laterally uniform 5 Å exponential beyond 30 Å.
    last = np.mean([r.drive for r in log if r.z == 30])
    a = probe.amplitude

    def kernel(u):
        return u + np.sqrt(a*u/np.pi)/4 + a**1.5/np.sqrt(2*u)

    coeff = 2*probe.k/probe.f0 * 1e-17/elementary_charge
    return [coeff*last*quad(lambda t: np.exp(-t/5)*kernel(t+30-h), 0, np.inf)[0]
            for h in heights]


def evaluate_job(job):
    dataset, scenario, seed, method = job
    log, decisions = load_log(job)
    p = protocol()
    xy = grid(p)
    heights = p["heights_A"]
    probe = instrument(REAL if dataset == "real" else SYNTH)
    target = reference(dataset)
    trial = dict(dataset=dataset, scenario=scenario, method=method, seed=seed, curve=[])
    for n in range(p["packet_count"], len(log)+1, p["packet_count"]):
        prefix = log[:n]
        pred = predict(method, prefix, probe, xy, heights)
        s = score(target, pred, p)
        s.update(n=n, seconds=round(prefix[-1].seconds, 8))
        if decisions:
            s["decision"] = decisions[n//p["packet_count"] - 1]
        trial["curve"].append(s)
        if method == "adaptive" and scenario in ("noisy", "clean") and s["seconds"] in p["time_s"]:
            # Paired ablations on identical readings. Not a new feedback trajectory.
            for label, changes in (("raw_drive", {"correct": False}), ("pooled", {"rank_one": False})):
                alt = predict(method, prefix, probe, xy, heights, **changes)
                alt_score = score(target, alt, p)
                s[label] = {k: alt_score[k] for k in ("total", "near_contrast", "hit")}
            mean_bulk = pred["total"].mean(axis=1, keepdims=True)
            s["mean_instead_of_corners"] = rms(mean_bulk - pred["bulk"])
            s["tail_shift"] = tail_shift(prefix, probe, heights)
            if dataset == "synthetic":
                s["mean_split_apex"] = rms(pred["total"] - mean_bulk - target["apex"])
                s["mean_split_bulk"] = rms(mean_bulk - target["bulk"])
    curve = trial["curve"]
    assert {v["seconds"] for v in curve}.issuperset(p["time_s"])
    assert {v["n"] for v in curve}.issuperset(p["counts"])
    trial["first_hit"] = next((i for i, v in enumerate(curve) if v["hit"]), None)
    if method == "adaptive":
        trial["stop"] = next((i for i, d in enumerate(decisions) if d["stop"]), len(curve)-1)
    return trial


def summary(group):
    """Aggregate independent runs, never pretend pixels are independent replicates."""
    entries = []
    for points in zip(*(run["curve"] for run in group)):
        entry = dict(n=points[0]["n"], seconds=points[0]["seconds"],
                     successes=sum(x["hit"] for x in points))
        for name in ("total", "near_contrast", "apex", "bulk", "coverage", "width",
                     "total_by_z", "contrast_by_z", "mean_instead_of_corners",
                     "tail_shift", "mean_split_apex", "mean_split_bulk"):
            if name in points[0]:
                values = np.array([x[name] for x in points])
                entry[name] = np.mean(values, axis=0).tolist()
                if len(values) > 1:
                    entry[name + "_sd"] = np.std(values, axis=0, ddof=1).tolist()
        for key in ("raw_drive", "pooled"):
            if key in points[0]:
                entry[key] = {k: float(np.mean([x[key][k] for x in points]))
                              for k in ("total", "near_contrast")}
        entries.append(entry)
    hits = [r["curve"][r["first_hit"]] for r in group if r["first_hit"] is not None]
    result = dict(runs=len(group), hits=len(hits), curve=entries)
    for k in ("seconds", "n"):
        result["median_hit_"+k] = float(np.median([r[k] for r in hits])) if hits else None
    if "stop" in group[0]:
        stops = [r["curve"][r["stop"]] for r in group]
        result["online"] = dict(
            seconds=[x["seconds"] for x in stops], counts=[x["n"] for x in stops],
            reasons=["criterion" if x["decision"]["stop"] else "budget" for x in stops],
            successes=sum(x["hit"] for x in stops),
            **{k: np.mean([x[k] for x in stops], axis=0).tolist()
               for k in ("total", "near_contrast", "coverage", "width")})
    return result


def controls(p):
    """Error floors of synthetic inversion and real far-field pooling."""
    heights = p["heights_A"]
    probe = instrument(REAL)
    x, y = grid(p).T
    z = np.linspace(0, 30, 1201)
    w = weights(z, heights, probe)
    dense_synth = sum((w @ np.exp(-z/l))[:, None]*u*forward_factor(l, probe)
                      for l, u in terms(x, y))
    target = truth(p)
    with h5py.File(REAL, "r") as f:
        z = f["z"][:]
        w = weights(z, heights, probe)
        w[:, z < 5] = 0
        # This is exactly the removed contrast when pooling all levels >=5 Å.
        ix, iy = np.rint(grid(p).T*10).astype(int)
        field = f["FrequencyShift"][:] @ w.T
        delta = contrast(field[iy, ix].T)
    near = np.isin(heights, p["near_A"])
    return dict(synthetic_inversion_rmse=rms(dense_synth-target["total"]),
                real_dense_pooling_by_z=list(map(rms, delta)),
                real_dense_pooling_near=rms(delta[near]),
                flat_near_errors={ds: rms(contrast(reference(ds)["total"])[near])
                                  for ds in ("real", "synthetic")})


def analyse(dev=False):
    methods = METHODS[2:] if dev else METHODS
    p = protocol()
    with ProcessPoolExecutor(max_workers=4) as pool:
        trials = list(pool.map(evaluate_job, jobs(methods, dev)))
    grouped = {}
    for trial in trials:
        key = "/".join(trial[k] for k in ("dataset", "scenario", "method"))
        grouped.setdefault(key, []).append(trial)
    aggregate = {k: summary(v) for k, v in grouped.items()}
    for name, item in aggregate.items():
        end = item["curve"][-1]
        print(name, "hits", item["hits"], "time", item["median_hit_seconds"],
              "at cap", round(end["total"], 2), round(end["near_contrast"], 2), flush=True)
    dest = RUNS if dev else RESULTS
    # Keep all per-seed scores, compactly, so every average is auditable.
    (dest / "trials.json").write_text(json.dumps(trials, allow_nan=False, separators=(",", ":")))
    save_json(dest / "metrics.json", dict(protocol=p, controls=controls(p), groups=aggregate))
    if not dev:
        from .figures import render
        render(aggregate)
