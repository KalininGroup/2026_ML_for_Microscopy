"""Supplementary fixed-trajectory controls; no changes to the primary experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import h5py
import numpy as np
from scipy.spatial.distance import cdist

from afm.evaluate import rms, score
from afm.experiment import load_log, logfile, protocol, scan
from afm.measure import Reading, session
from afm.reconstruct import reconstruct
from afm.reference import dense, forward_factor, grid, truth
from afm.robustness import replay
from afm.setup import COMMIT, REAL, RESULTS, ROOT, RUNS, SHA, SYNTH, instrument, save_json, verify

WORK = RUNS / "robustness"
STRUCTURED = WORK / "structured.h5"
SPEC = json.loads((ROOT / "robustness.json").read_text(encoding="utf-8"))
REPORT = RESULTS / "robustness.json"
SITE_Z = np.arange(301)/10


def structured_terms(x, y):
    """Independent analytic challenge: tilted floor, broad metal term, asymmetric lobes."""
    def blob(x0, y0, width):
        return np.exp(-((x-x0)**2 + (y-y0)**2) / (2*width**2))

    u, v = (x-9.95)/9.45, (y-9.95)/9.45
    core = blob(11.7, 8.6, 1.25)
    lobes = (blob(7.5, 8.0, 1.75) + 0.7*blob(12.2, 4.8, 1.55)
             + 0.85*blob(15.6, 9.2, 1.9) + 0.55*blob(11.3, 13.1, 1.6))
    # (decay length in angstroms, amplitude map in eV). No estimator sees these.
    return [(3.9, -(0.60 + 0.036*u - 0.024*v)),
            (2.85, -0.100*blob(11.7, 8.6, 5.5)),
            (1.10, -0.105*lobes - 0.070*core),
            (0.53, 0.042*lobes + 0.048*core)]


def structured_truth(xy, heights):
    z = np.asarray(heights)[:, None]
    tilt, metal, attraction, repulsion = [
        u*np.exp(-z/length) for length, u in structured_terms(*xy.T)]
    return dict(total=tilt+metal+attraction+repulsion, bulk=tilt+metal,
                apex=attraction+repulsion), metal


def make_structured():
    """Generate the frequency volume by the finite-amplitude forward operator, not inversion."""
    probe = instrument(REAL)
    axis = np.linspace(0, 19.9, 101)
    z = np.linspace(0, 30, 1201)
    terms = structured_terms(*np.meshgrid(axis, axis))
    with h5py.File(REAL, "r") as src, h5py.File(STRUCTURED, "w") as f:
        f.attrs.update(axis_order="y,x,z", data_description="Clean asymmetric synthetic with structured bulk")
        for key in ("resonance_frequency", "oscillation_amplitude", "spring_constant"):
            for k in (key, key+"_unit"):
                f.attrs[k] = src.attrs[k]
        src.copy("Noise", f)
        f["x"], f["y"], f["z"] = axis, axis, z
        df = sum((u*forward_factor(length, probe))[..., None]*np.exp(-z/length)
                 for length, u in terms)
        f["FrequencyShift"] = df.astype("f4")
        f["Current"] = np.where(z < 3, -terms[2][1][..., None]*np.exp(-z/0.44), 0).astype("f4")


def trial_jobs(p):
    for dataset in SPEC["surfaces"]:
        seeds = SPEC["structured_seeds"] if dataset == "structured" else p["held_out_seeds"]
        for scenario in SPEC["scenarios"]:
            for seed in seeds[:p["scenarios"][scenario]["seeds"]]:
                yield dataset, scenario, seed, "fixed"


def scratch(job):
    return WORK / logfile(job).name


def acquire(job):
    dataset, scenario, seed, method = job
    p = protocol()
    path = dict(real=REAL, synthetic=SYNTH, structured=STRUCTURED)[dataset]
    with session(path, p, p["scenarios"][scenario], seed) as meter:
        scan(meter, method, instrument(path), p, benchmark=True)
    save_json(scratch(job), dict(job=job, protocol=p, readings=[asdict(r) for r in meter.history]))
    return job


def primary_log(job):
    return job[0] != "structured" and logfile(job).is_file()


def readings(job):
    if primary_log(job):
        return load_log(job)[0]
    data = json.loads(scratch(job).read_text())
    if data["protocol"] != protocol() or tuple(data["job"]) != job:
        raise ValueError("Stale robustness log")
    return [Reading(**r) for r in data["readings"]]


def site_indices(xy):
    requested = np.asarray(SPEC["validation_sites_A"])
    indices = cdist(requested, xy).argmin(axis=1)
    np.testing.assert_allclose(xy[indices], requested, atol=1e-10)
    return indices


def site_reference():
    """Withheld values for evaluation only, not independent experimental curves."""
    with h5py.File(REAL, "r") as f:
        np.testing.assert_allclose(f["z"][::10], SITE_Z)
        return np.column_stack([f["FrequencyShift"][round(y*10), round(x*10), ::10]
                                for x, y in SPEC["validation_sites_A"]])


def evaluate(log, dataset, target, site_df, metal, probe, xy, p):
    heights = p["heights_A"]
    ids = site_indices(xy)
    if cdist(xy[ids], [(r.x, r.y) for r in log]).min() < 0.60:
        raise ValueError("Withheld sites overlap the fixed design")
    curve = []
    for seconds in SPEC["seconds"]:
        n = round(seconds/p["fast_packet_s"])*p["packet_count"]
        prefix = log[:n]
        if len(prefix) != n or prefix[-1].index != n or not np.isclose(
                prefix[-1].seconds, seconds, atol=1e-8, rtol=0):
            raise ValueError("Unexpected acquisition cost")
        outputs, curves = replay(prefix, xy, heights, probe, ids, SITE_Z)
        primary = reconstruct(prefix, xy, heights, probe)["total"]
        np.testing.assert_allclose(outputs["cubic"]["total"], primary, atol=1e-12, rtol=0)
        models = {}
        for method, estimate in outputs.items():
            metrics = score(target, estimate, p)
            v = {key: metrics[key] for key in ("total", "near_contrast", "apex", "bulk", "hit")
                 if key in metrics}
            v["apex_change"] = rms(estimate["apex"] - outputs["cubic"]["apex"])
            v["bulk_change"] = rms(estimate["bulk"] - outputs["cubic"]["bulk"])
            if dataset == "real":
                err = curves[method]-site_df
                v["near_Hz"] = float(np.sqrt(np.mean(err[SITE_Z <= 3]**2)))
                v["far_Hz"] = float(np.sqrt(np.mean(err[SITE_Z >= 4.5]**2)))
            elif dataset == "structured":
                # Alternative attribution of the broad term: identical total and observables.
                v["reassigned_apex"] = rms(estimate["apex"] - (target["apex"] + metal))
                v["reassigned_bulk"] = rms(estimate["bulk"] - (target["bulk"] - metal))
            models[method] = v
        curve.append(dict(seconds=seconds, n=n, models=models))
    return curve


def summarize(rows):
    """Mean metrics and paired differences across trials, not over pseudo-replicate pixels."""
    def aggregate(values):
        summary = {}
        for key in values[0]:
            data = np.array([row[key] for row in values])
            if key == "hit":
                summary["successes"] = int(data.sum())
                continue
            summary[key] = float(data.mean())
            if len(data) > 1:
                summary[key+"_sd"] = float(data.std(ddof=1))
        return summary

    curve = []
    for points in zip(*(r["curve"] for r in rows), strict=True):
        models, deltas = {}, {}
        for name in SPEC["models"]:
            values = [pt["models"][name] for pt in points]
            models[name] = aggregate(values)
            if name != "cubic":
                change = [{k: v-pt["models"]["cubic"][k] for k, v in row.items()
                           if k not in ("hit", "apex_change", "bulk_change")}
                          for row, pt in zip(values, points)]
                deltas[name] = aggregate(change)
        curve.append(dict(n=points[0]["n"], seconds=points[0]["seconds"],
                          models=models, paired_minus_cubic=deltas))
    return dict(seeds=[r["seed"] for r in rows], curve=curve)


def analyse(jobs):
    p = protocol()
    xy = grid(p)
    probe = instrument(REAL)
    structured, metal = structured_truth(xy, p["heights_A"])
    targets = dict(real=dense(p), synthetic=truth(p), structured=structured)
    sites = site_reference()
    trials = {}
    for job in jobs:
        dataset, scenario, seed, _ = job
        curve = evaluate(readings(job), dataset, targets[dataset], sites, metal, probe, xy, p)
        trials.setdefault(dataset+"/"+scenario, []).append(dict(seed=seed, curve=curve))
        print("Scored", *job, flush=True)
    groups = {key: summarize(group) for key, group in trials.items()}
    result = dict(spec=SPEC, tipvoxel=COMMIT, data_sha256=SHA, heights_A=p["heights_A"],
                  near_A=p["near_A"], structured_metal_rms_meV=rms(metal),
                  groups=groups, trials=trials)
    save_json(REPORT, result)


def show(seconds):
    """Read only the checked-in scores; no simulator or signal files required."""
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    print("Mean RMSE (meV unless marked Hz); passes test total and near contrast.")
    for group, summary in report["groups"].items():
        pt = next(p for p in summary["curve"] if p["seconds"] == seconds)
        keys = ["total", "near_contrast"]
        keys += ["near_Hz", "far_Hz"] if group.startswith("real/") else ["apex", "bulk"]
        if group.startswith("structured/"):
            keys += ["reassigned_apex", "reassigned_bulk"]
        print(f"\n{group}: {seconds} s, {pt['n']} readings, {len(summary['seeds'])} run(s)")
        print("model   ", *(f"{k:>15}" for k in keys), " passes")
        for name, model in pt["models"].items():
            print(f"{name:8}", *(f"{model[k]:15.5f}" for k in keys),
                  f"{model['successes']:>4}/{len(summary['seeds'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 4), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Reanalyse existing scratch logs")
    mode.add_argument("--acquire-only", action="store_true", help="Save scratch logs without scoring")
    mode.add_argument("--show", type=int, choices=SPEC["seconds"], help="Print saved scores at this time (s)")
    options = parser.parse_args()
    if options.show is not None:
        show(options.show)
        return
    verify()
    WORK.mkdir(exist_ok=True)
    jobs = list(trial_jobs(protocol()))
    if not options.replay:
        make_structured()
        missing = [job for job in jobs if not primary_log(job)]
        if not SYNTH.exists() and any(job[0] == "synthetic" for job in missing):
            from afm.reference import make_synthetic
            make_synthetic()
        with ProcessPoolExecutor(max_workers=options.workers) as pool:
            for job in pool.map(acquire, missing):
                print("Acquired", *job, flush=True)
    if not options.acquire_only:
        analyse(jobs)


if __name__ == "__main__":
    main()
