"""Can the truth-free checks tell *why* a measurement fails?

Separate from the policy replay (where most hard scenes stop early because the
noise budget already says they cannot reach tolerance), this experiment fixes
good signal (counts 50 or 200, visibility 0.35 or 0.5), always records all 16
pairs, and asks of every fault family:

* is the excess scatter (Birge ratio) above the noise budget?
* is a trend or step flagged (p < 0.01, frozen threshold)?
* does the final 16-pair interval cover the intended truth?

Seeds start at 20000 (disjoint from validation 100+ and test 10000+).
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from holo_challenge.core import measurement
from .decide import FROZEN, analyse_pair, decide
from .refcheck import reference_check
from .twin import FAULTS, simulate_fresh_references, simulate_scene


def _one(item):
    o, r, truth, info = simulate_scene(item["seed"], counts=item["counts"], visibility=item["visibility"], fault=item["fault"])
    recs = [analyse_pair(a, b, seed=item["seed"] * 100 + i) for i, (a, b) in enumerate(zip(o, r))]
    d = decide(recs, params=FROZEN)
    tv = measurement(truth)
    fresh = simulate_fresh_references(item["seed"], counts=item["counts"], visibility=item["visibility"], fault=item["fault"])
    rc = reference_check(r, fresh, seed=item["seed"] * 100 + 50)
    return {
        **item,
        "fixable": info["fixable"],
        "birge": d["birge"],
        "p_dispersion": d["p_dispersion"],
        "flag_nonstationary": bool(min(d["p_trend"], d["p_step"]) < FROZEN["p_nonstationary"]),
        "flag_excess_scatter": bool(d["p_dispersion"] < 0.01),
        "covers": bool(abs(d["estimate_rad"] - tv) <= d["half_width_rad"]),
        "abs_error_rad": abs(d["estimate_rad"] - tv),
        "half_width_rad": d["half_width_rad"],
        "flag_reference_inconsistent": bool(rc["flag"]),
        "decision": d["decision"],
        "reason": d["reason"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-fault", type=int, default=24)
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(20000)
    plan = []
    for f in FAULTS:
        for i in range(a.per_fault):
            plan.append(
                {
                    "fault": f,
                    "seed": 20000 + len(plan),
                    "counts": float(rng.choice([50, 200])),
                    "visibility": float(rng.choice([0.35, 0.5])),
                }
            )
    with Pool(a.workers) as p:
        rows = p.map(_one, plan, chunksize=2)
    df = pd.DataFrame(rows)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "diagnostics_rows.csv", index=False)
    t = df.groupby("fault").agg(
        scenes=("seed", "size"),
        median_birge=("birge", "median"),
        excess_scatter_rate=("flag_excess_scatter", "mean"),
        nonstationary_flag_rate=("flag_nonstationary", "mean"),
        reference_check_flag_rate=("flag_reference_inconsistent", "mean"),
        interval_coverage=("covers", "mean"),
        accepted=("decision", lambda s: float(np.mean(s == "accept"))),
    )
    t = t.reindex(FAULTS)
    t.to_csv(out / "diagnostics_by_fault.csv")
    print(t.to_string())


if __name__ == "__main__":
    main()
