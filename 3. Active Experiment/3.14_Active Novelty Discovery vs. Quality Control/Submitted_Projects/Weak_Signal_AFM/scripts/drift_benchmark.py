"""Paired, budgeted sensor-drift replay. Run from the repository root."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from transfer_benchmark import CAFM, ROOT, data
from novelty import ArtifactTwin, run_checked
from transfer import DriftGuard, ReferenceGuard, TipReplay
from twin import ArrayTwin, MexpsimuTwin


class FixedDual(DriftGuard):
    """Same warning and stop rules, fixed eight-call schedule without residual triggers."""

    def __init__(self):
        super().__init__(interval=8, watch_interval=8)

    def observe(self, value, mean, std):
        pass


# Stable controls, matched linear ramps, harder randomized ramps, and step regression.
CONDITIONS = ("healthy", "transient", "noisy", "slow30", "slow60", "variable", "late", "step90")
METHODS = {
    "fixed": ReferenceGuard,
    "sensitive": lambda: ReferenceGuard(ratio=.82),
    "fixed_dual": FixedDual,
    "adaptive": DriftGuard,
}


@lru_cache(None)
def recording(planted):
    if planted:
        return data(CAFM)
    raw = MexpsimuTwin(CAFM, channel="image")
    return raw.overview(), raw.full_spectra_for_scoring(), raw.energy


def scenario(condition, seed):
    """Return onset, final gain, ramp length, log jitter and transient rate."""
    rng = np.random.default_rng([seed, 928])
    start = int(rng.integers(11, 24))
    if condition == "noisy":
        return 0, 1., 1, .09, .05
    if condition in ("healthy", "transient"):
        return 0, 1., 1, .05, .05 if condition == "transient" else 0.
    if condition in ("slow30", "slow60"):
        return start, .7 if condition == "slow30" else .4, 20, .05, 0.
    if condition in ("variable", "late"):
        onset = int(rng.integers(32, 46)) if condition == "late" else start
        return onset, rng.uniform(.15, .75), int(rng.integers(10, 31)), rng.uniform(.03, .09), .05
    if condition == "step90":
        return int(rng.integers(11, 37)), .1, 1, .05, 0.
    raise ValueError(condition)


def trial(job):
    condition, seed = job
    onset, gain, ramp, jitter, rate = scenario(condition, seed)
    planted = seed % 2 == 0
    image, spectra, voltage = recording(planted)
    band = (voltage >= 1.) & (voltage <= 1.25)

    def prop(curve):
        return float(np.log10(max(curve[band].mean(), 1e-13)))

    rows = []
    for method, factory in METHODS.items():
        guard = factory()
        sensor = TipReplay(ArrayTwin(image, spectra, voltage), onset or 51, gain,
                           seed, jitter=jitter, ramp_calls=ramp)
        stream = ArtifactTwin(sensor, rate=rate, seed=seed)
        run = run_checked(stream, prop, "spread", seed=seed, guard=guard)
        if not rows:
            start = run.measured[:10]
        np.testing.assert_array_equal(run.measured[:10], start)
        calls = len(run.roles)
        assert calls == len(stream.log) == (guard.alarm or 50)
        warning = getattr(guard, "warning", guard.alarm)
        refs = run.roles.count("reference")
        extra = refs + run.roles.count("repeat") + run.roles.count("neighbour")
        rows.append(dict(condition=condition, seed=seed, planted=int(planted), method=method,
                         onset=onset, gain=gain, ramp=ramp, jitter=jitter, rate=rate,
                         warning=warning or "", stop=guard.alarm or "", calls=calls, refs=refs,
                         residual_checks=sum(reason == "residual" for _, reason, _ in getattr(guard, "checks", [])),
                         extra=extra, unique=len(set(map(tuple, run.measured))),
                         retained=run.used.sum(), relative_rmse=run.rmse / run.truth.std()))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=80)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "drift.csv")
    args = parser.parse_args()
    jobs = [(c, seed) for seed in range(args.start, args.start + args.seeds) for c in CONDITIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", newline="") as f:
        for i, rows in enumerate(pool.map(trial, jobs)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
