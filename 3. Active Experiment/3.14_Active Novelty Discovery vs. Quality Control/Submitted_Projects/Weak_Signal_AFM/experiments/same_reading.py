"""Run the three matched causes and an unchanged control. See experiments/README.md."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
import os, csv, sys

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from twin import MexpsimuTwin, ArrayTwin
from sampling import default_features, choose_next
from novelty import check_shape, SOFT, run_checked
from transfer import DriftGuard


@lru_cache(None)
def data():
    raw = MexpsimuTwin("artificial_defect_cAFM")
    img, spectra, v = raw.overview(), raw.full_spectra_for_scoring(), raw.energy
    _, coords = default_features(img, 11)
    return img, spectra, v, coords


def setup(seed, strategy):
    img, spectra, voltage, coords = data()
    starts = np.random.default_rng([seed, 0]).choice(len(coords), 10, replace=False)
    # Only use starts that allow the first search decision on call 11.
    if any(check_shape(spectra[tuple(rc)]) in SOFT for rc in coords[starts]):
        return
    i = choose_next(
        strategy,
        np.setdiff1d(np.arange(len(coords)), starts),
        coords,
        starts,
        None,
        None,
        np.random.default_rng([seed, 1]),
    )
    target = coords[i]
    if np.min(np.linalg.norm(coords[starts] - target, axis=1)) <= 3:
        return
    return target


class Trial(ArrayTwin):
    def __init__(
        self, img, spectra, v, seed, cause, target, gain=0.1, jitter=0.05, radius=3
    ):
        super().__init__(img, spectra, v)
        self.cause = cause
        self.gain, self.jitter = gain, jitter
        self.rng = np.random.default_rng([seed, 314])
        self.traces = []
        y, x = np.indices(img.shape)
        self.region = (y - target[0]) ** 2 + (x - target[1]) ** 2 <= radius**2

    def measure(self, r, c):
        y = super().measure(r, c)
        low = (
            (self.cause == "patch" and self.region[r, c])
            or (self.cause == "one-off" and self.n_measured == 11)
            or (self.cause == "tip" and self.n_measured >= 11)
        )
        curve = y * (self.gain if low else 1.0) * self.rng.lognormal(0.0, self.jitter)
        self.traces.append(curve)
        return curve

    def full_spectra_for_scoring(self):
        y = super().full_spectra_for_scoring()
        if self.cause == "patch":
            y = y.copy()
            y[self.region] *= self.gain
        return y


def trial(job, gain=0.1, jitter=0.05, radius=3, modes=("local", "adaptive")):
    seed, strategy = job
    img, spectra, v, coords = data()
    target = setup(seed, strategy)
    if target is None:
        raise ValueError(
            "Choose a seed with ten usable initial curves and an unvisited "
            "three-pixel buffer, for example 32400 with random sampling."
        )
    band = (v >= 1.0) & (v <= 1.25)

    def prop(y):
        return float(np.log10(max(y[band].mean(), 1.0e-13)))

    rows = []
    initial, first = None, None
    for cause in ("patch", "one-off", "tip", "control"):
        for mode in modes:
            twin = Trial(img, spectra, v, seed, cause, target, gain, jitter, radius)
            guard = DriftGuard() if mode == "adaptive" else None
            run = run_checked(
                twin, prop, strategy, n_seed=10, budget=40, seed=seed, guard=guard
            )
            assert (
                len(run.values) <= 50
                and run.roles[10] == "chosen"
                and np.array_equal(run.measured[10], target)
            )
            if initial is None:
                initial = np.asarray(twin.traces[:10])
                first = twin.traces[10]
            assert np.array_equal(initial, twin.traces[:10])
            if cause != "control":
                assert np.array_equal(first, twin.traces[10])
            stop = guard.alarm if guard else None
            label = run.decisions[10]
            category = "stop" if stop else label
            correct = (
                category
                == {
                    "patch": "novelty",
                    "one-off": "artifact",
                    "tip": "stop",
                    "control": "normal",
                }[cause]
            )
            rows.append(
                dict(
                    strategy=strategy,
                    seed=seed,
                    row=target[0],
                    col=target[1],
                    cause=cause,
                    method=mode,
                    log_current=round(run.values[10], 6),
                    final_decision=label,
                    action=category,
                    warning=(guard.warning if guard else None),
                    stop=stop,
                    correct=int(correct),
                    calls=len(run.values),
                    references=run.roles.count("reference"),
                    kept_since_11=sum(run.used[10:]),
                    next_roles=" ".join(run.roles[11:16]),
                )
            )
    return rows


if __name__ == "__main__":
    jobs = []
    for strategy, start in (("spread", 31400), ("random", 32400)):
        seeds = []
        for s in range(start, start + 1000):
            if setup(s, strategy) is not None:
                seeds.append(s)
            if len(seeds) == 100:
                break
        assert len(seeds) == 100
        print(
            strategy,
            "eligible starts:",
            len(seeds),
            "last seed:",
            seeds[-1],
            flush=True,
        )
        jobs.extend((s, strategy) for s in seeds)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(trial, jobs) for row in group]
    path = Path(__file__).with_suffix(".csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for strategy in ("spread", "random"):
        for mode in ("local", "adaptive"):
            for cause in ("patch", "one-off", "tip", "control"):
                rr = [
                    r
                    for r in rows
                    if r["strategy"] == strategy
                    and r["method"] == mode
                    and r["cause"] == cause
                ]
                print(
                    strategy,
                    mode,
                    cause,
                    Counter(r["action"] for r in rr),
                    "warnings",
                    sum(bool(r["warning"]) for r in rr),
                )
