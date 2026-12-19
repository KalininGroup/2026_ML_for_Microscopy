"""Each job is a new complete simulator trajectory. Scores are computed separately."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import time

import numpy as np

from .baseline import raster
from .measure import Reading, session
from .setup import REAL, ROOT, RUNS, SYNTH, instrument, save_json


def protocol():
    return json.loads((ROOT / "protocol.json").read_text())


def jobs(methods, dev=False):
    p = protocol()
    for name, scenario in p["scenarios"].items():
        if dev and name != "noisy":
            continue
        seeds = p["development_seeds"] if dev else p["held_out_seeds"][:scenario["seeds"]]
        for seed in seeds:
            for dataset in ("real", "synthetic"):
                for method in methods:
                    yield dataset, name, seed, method


def logfile(job):
    return RUNS / ("-".join(map(str, job)) + ".json")


def load_log(job):
    saved = json.loads(logfile(job).read_text())
    if saved["protocol"] != protocol():
        raise ValueError("Stale protocol")
    return [Reading(**r) for r in saved["readings"]], saved["decisions"]


def scan(meter, method, probe, p, *, benchmark=False):
    """Default is deployable early stopping; scoring also needs post-stop prefixes."""
    decisions = []
    cap = max(p["time_s"])
    packet_s = p["raster_dwell_s"]*p["packet_count"] if method == "raster" else p["fast_packet_s"]
    if method in ("fixed", "adaptive"):
        from .policy import Policy
        policy = Policy(method, probe, p)
    elif method not in ("raster", "uniform"):
        raise ValueError(method)
    for i in range(round(cap / packet_s)):
        if method in ("raster", "uniform"):
            raster(meter, method, i, p)
        else:
            decisions.append(policy.packet(meter, i))
        last = meter.history[-1]
        if last.index != (i+1)*p["packet_count"] or not np.isclose(
                last.seconds, packet_s*(i+1), rtol=0, atol=1e-8):
            raise RuntimeError("Incorrect packet cost")
        if not benchmark and method == "adaptive" and decisions[-1]["stop"]:
            break
    return decisions


def acquire(job):
    start = time.perf_counter()
    dataset, scenario, seed, method = job
    p = protocol()
    path = REAL if dataset == "real" else SYNTH
    with session(path, p, p["scenarios"][scenario], seed) as meter:
        decisions = scan(meter, method, instrument(path), p, benchmark=True)
    save_json(logfile(job), dict(protocol=p, decisions=decisions,
                               readings=[asdict(r) for r in meter.history]))
    return round(time.perf_counter()-start, 2)


def collect(options):
    pending = [j for j in jobs(options.methods, options.dev)
               if not options.resume or not logfile(j).exists()]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        futures = {pool.submit(acquire, j): j for j in pending}
        for i, future in enumerate(as_completed(futures), 1):
            print(i, "/", len(pending), *futures[future], future.result(), "wall s", flush=True)
