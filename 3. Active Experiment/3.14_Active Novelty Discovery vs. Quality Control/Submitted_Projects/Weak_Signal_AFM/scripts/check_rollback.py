"""Pair the original guard with a stricter stop policy on identical observations."""

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drift_benchmark import ROOT, recording
from novelty import ArtifactTwin, run_checked
from transfer import TipReplay, DriftGuard
from quarantine import LastPassGuard
from twin import ArrayTwin

OUT = ROOT / "results" / "rollback.csv"
# Remaining gain, readings to reach it, probability of a transient artifact.
# All use log jitter of 0.12. Cross conditions on the same seeds.
CASES = {
    "control": (1.0, 1, 0.05),
    "step": (0.35, 1, 0.0),
    "mixed": (0.35, 1, 0.05),
    "ramp": (0.35, 10, 0.05),
}


def pair(job):
    case, seed = job
    gain, ramp, rate = CASES[case]
    onset = int(np.random.default_rng([seed, 83]).integers(11, 37))
    image, curves, v = recording(seed % 2 == 0)
    band = (v >= 1) & (v <= 1.25)

    def prop(y):
        return float(np.log10(max(y[band].mean(), 1e-13)))

    def run(guard):
        tip = TipReplay(ArrayTwin(image, curves, v), onset, gain, seed, 0.12, ramp)
        twin = ArtifactTwin(tip, seed=seed, rate=rate)
        result = run_checked(twin, prop, "random", seed=seed, guard=guard)
        return result, twin.log

    old, new = DriftGuard(), LastPassGuard()
    a, events = run(old)
    b, replay = run(new)
    assert events == replay and old.checks == new.checks
    assert (old.warning, old.alarm) == (new.warning, new.alarm)
    assert a.roles == b.roles and len(a.roles) <= 50
    np.testing.assert_array_equal(a.measured, b.measured)
    np.testing.assert_array_equal(a.values, b.values)
    assert not np.any(b.used & ~a.used)
    if old.alarm is None:
        np.testing.assert_array_equal(a.used, b.used)

    weak = (np.arange(len(events)) + 1 >= onset) & (gain < 1)
    clean = ~weak & np.array([kind is None for _, _, kind in events])
    lost = a.used & ~b.used

    def retained(r):
        return int(np.sum(r.used & weak))

    return dict(
        case=case,
        seed=seed,
        onset=onset if gain < 1 else "",
        calls=len(events),
        warning=old.warning or "",
        stop=old.alarm or "",
        prior_boundary=old.last_good,
        new_boundary=new.last_good,
        removed=int(lost.sum()),
        clean_lost=int((lost & clean).sum()),
        weak_before=retained(a),
        weak_after=retained(b),
        error_before=a.rmse / np.std(a.truth),
        error_after=b.rmse / np.std(a.truth),
    )


if __name__ == "__main__":
    jobs = [(case, seed) for seed in range(43000, 43200) for case in CASES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(pair, jobs))
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for case in CASES:
        subset = [r for r in rows if r["case"] == case]
        print(
            case,
            "stops",
            sum(bool(r["stop"]) for r in subset),
            "changed",
            sum(r["removed"] > 0 for r in subset),
        )
        print(
            {
                k: sum(r[k] for r in subset)
                for k in ("weak_before", "weak_after", "clean_lost", "removed")
            }
        )
        print(
            "mean map error",
            *(np.mean([r[k] for r in subset]) for k in ("error_before", "error_after")),
        )
