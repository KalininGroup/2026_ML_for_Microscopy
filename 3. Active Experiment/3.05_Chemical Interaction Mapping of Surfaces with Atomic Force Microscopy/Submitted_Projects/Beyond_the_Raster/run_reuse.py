"""Matched repeat-scan control: separate useful locations from fresh feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json

import run  # Set source path and BLAS limits before importing NumPy.
import numpy as np

from afm.decision import acquire, region_weights
from afm.decision_report import read_log, regional, sample_stats, validate_log
from afm.evaluate import score
from afm.experiment import protocol
from afm.measure import session
from afm.reconstruct import reconstruct
from afm.reference import dense, grid
from afm.setup import REAL, RESULTS, ROOT, RUNS, instrument, save_json, verify


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def commands(log):
    return np.array([(r.x, r.y, r.z, r.dwell) for r in log], dtype="<f8")


def digest(plan):
    return sha256(plan[:, :3].tobytes()).hexdigest()


def collect(job):
    """A fresh noise stream for each pair; no donor signals passed to a worker."""
    seed, method, donor = job
    p, spec = protocol(), load(ROOT/"reuse_protocol.json")
    with session(REAL, p, p["scenarios"][spec["scenario"]], seed) as meter:
        if method == "reused":
            for x, y, z, dwell in donor:
                meter.measure(x, y, z, dwell)
        else:
            acquire(meter, method, instrument(REAL), p)
    rows = [asdict(r) for r in meter.history]
    save_json(RUNS/f"reuse-{method}-{seed}.json", dict(seed=seed, method=method,
              protocol=p, control=spec, readings=rows))
    return seed, method, rows


def main(workers):
    verify()
    p, spec = protocol(), load(ROOT/"reuse_protocol.json")
    previous = load(RESULTS/"decision.json")
    donors = {t["seed"]: t["xyz_sha256"] for t in previous["trials"] if t["method"]=="active"}
    if spec["donors"] != sorted(donors) or set(spec["seeds"]) & donors.keys():
        raise ValueError("Donor ordering or seed overlap")
    plans, jobs = {}, []
    for seed, donor in zip(spec["seeds"], spec["donors"], strict=True):
        plan = commands(read_log("active", donor, p, previous["protocol"]))
        if digest(plan) != donors[donor]:
            raise ValueError("Donor schedule does not match archived trajectory")
        plans[seed] = plan
        for method in spec["methods"]:
            jobs.append((seed, method, plan if method == "reused" else None))

    histories = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed, method, rows in pool.map(collect, jobs):
            histories[seed, method] = validate_log(rows, spec)
            print(len(histories), "/", len(jobs), seed, method, flush=True)

    # No new session is started after opening the scoring reference.
    xy, probe, truth = grid(p), instrument(REAL), dense(p)
    w = region_weights(xy)
    ref = regional(truth["total"], w)["ring"]
    trials = []
    for seed, donor in zip(spec["seeds"], spec["donors"], strict=True):
        for method in spec["methods"]:
            log = histories[seed, method]
            plan = commands(log)
            if log[:100] != histories[seed, "active"][:100]:
                raise ValueError("The first 100 readings must be identical within a triplet")
            if method == "reused":
                np.testing.assert_array_equal(plan, plans[seed])
            curve = []
            for n in (200, 300):
                est = reconstruct(log[:n], xy, p["heights_A"], probe)
                metrics = score(truth, est, p)
                gap = regional(est["total"], w)["ring"]
                changed = int(np.count_nonzero(np.any(plan[:n] != plans[seed][:n], axis=1)))
                curve.append(dict(n=n, seconds=n//20, gap=gap, agrees=bool(gap*ref>0),
                                  abs_error=abs(gap-ref), different_commands=changed,
                                  total=metrics["total"], near_contrast=metrics["near_contrast"],
                                  passed=bool(metrics["hit"])))
            trials.append(dict(seed=seed, method=method, donor_seed=donor if method=="reused" else None,
                               xyz_sha256=digest(plan), curve=curve))

    summary = {}
    for i, t in enumerate(("10", "15")):
        groups = {}
        for method in spec["methods"]:
            rows = [r["curve"][i] for r in trials if r["method"]==method]
            groups[method] = rows
        live, replay = groups["active"], groups["reused"]
        changes = [a["abs_error"]-b["abs_error"] for a,b in zip(live, replay, strict=True)]
        pairs = [(a["agrees"], b["agrees"]) for a,b in zip(live, replay, strict=True)]
        summary[t] = dict(
            groups={k:dict(sign=sum(r["agrees"] for r in rows), passes=sum(r["passed"] for r in rows),
                           **{m:float(np.mean([r[m] for r in rows]))
                              for m in ("gap","abs_error","total","near_contrast")})
                    for k, rows in groups.items()},
            live_only=pairs.count((True,False)), reused_only=pairs.count((False,True)),
            identical_schedules=sum(r["different_commands"]==0 for r in live),
            paired_abs_error=sample_stats(changes))
        print(t, summary[t])
    save_json(RESULTS/"reuse.json",dict(protocol=spec, reference_meV=ref, summary=summary, trials=trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
