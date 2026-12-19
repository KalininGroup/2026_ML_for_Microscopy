"""Does a model calibrated at the nominal instrument survive hidden plant changes?"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import run  # source path and BLAS limits before importing NumPy
import numpy as np

from afm.experiment import protocol, scan
from afm.measure import session
from afm.evaluate import score
from afm.reference import grid
from afm.report import predict, reference
from afm.setup import REAL, RESULTS, instrument, save_json, verify

# One change at a time; illustrative stress levels, not measured hardware uncertainties.
CONDITIONS = {"nominal": {}, "slower_z": {"z_settling_tau_s": .030},
              "higher_q": {"quality_factor": 4500.}, "slower_pll": {"pll_ki_hz_per_rad_s": 210.}}
SEEDS = list(range(4101, 4107))


def trial(job):
    name, seed = job
    p = protocol()
    p["time_s"] = [15]
    probe = instrument(REAL)
    with session(REAL, p, p["scenarios"]["noisy"], seed,
                 instrument_options=CONDITIONS[name]) as meter:
        scan(meter, "fixed", probe, p)
    log = meter.history
    assert len(log) == 300 and abs(log[-1].seconds - 15) < 1e-7
    estimate = predict("fixed", log, probe, grid(p), p["heights_A"])
    return dict(condition=name, seed=seed, **score(reference("real"), estimate, p))


def main(workers):
    verify()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, item in enumerate(pool.map(trial, [(c, s) for s in SEEDS for c in CONDITIONS])):
            print(i+1, item["condition"], item["seed"], flush=True)
            rows.append(item)
    summary = {}
    for name in CONDITIONS:
        group = [item for item in rows if item["condition"] == name]
        means = {k: np.mean([item[k] for item in group], axis=0).tolist()
                 for k in ("total", "near_contrast", "coverage", "width")}
        summary[name] = dict(passes=sum(item["hit"] for item in group), **means)
    save_json(RESULTS/"mismatch.json", dict(conditions=CONDITIONS, seeds=SEEDS, summary=summary,
                                          seconds=15, readings=300, method="fixed", trials=rows))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
