"""P8: does "many short dwells + transient inversion" survive readout noise?

TipVoxel returns noiseless readings. Here every public reading gets white noise:
  drive shift  σ_f(t) = s · sqrt(1 ms / t)          (Hz, bandwidth ∝ 1/t)
  phase error  σ_φ(t) = 2π · σ_f(t) · t             (rad, same frequency noise integrated)
s is the frequency noise at 1 kHz bandwidth. Estimator, schedule and scoring are
unchanged from P5/P6; only the readings are perturbed. Noise is seeded per scan.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path
import math

import numpy as np

from density_scan import scan as p5_scan, TOL
from dwell_sweep import design
from full_reference import build, fingerprint
from layered import score, test_columns
from transient import Simulator, DATA, ROOT

OUT = ROOT / "reports" / "noise"
LEVELS = (0.01, 0.05)
CONFIGS = [(8, 8, 12.8), (16, 16, 12.8), (32, 32, 12.8), (8, 8, 25.6), (16, 32, 25.6), (32, 32, 25.6)]
SEEDS = (0, 1)


class Noisy:
    """Pass-through simulator wrapper that perturbs only public readings."""

    def __init__(self, sim, s, seed):
        self.sim, self.s = sim, s
        self.rng = np.random.default_rng(seed)

    def _noise(self, r, t):
        sf = self.s * math.sqrt(1e-3 / t)
        return replace(r, frequency_shift_hz=r.frequency_shift_hz + self.rng.normal(0, sf),
                       phase_error_rad=r.phase_error_rad + self.rng.normal(0, 2 * math.pi * sf * t))

    def reset(self, *a):
        return self.sim.reset(*a)

    def measure(self, x, y, z, t):
        return self._noise(self.sim.measure(x, y, z, t), t)

    def hold(self, t):
        return self._noise(self.sim.hold(t), t)

    def get_settings(self):
        return self.sim.get_settings()

    @property
    def measurement_count(self):
        return self.sim.measurement_count

    @property
    def elapsed_time_s(self):
        return self.sim.elapsed_time_s

    def get_history(self):
        return self.sim.get_history()


def jobs(cache):
    root = cache / fingerprint([Path(__file__), ROOT / "src/density_scan.py", ROOT / "src/transient.py",
                                ROOT / "TipVoxel/probe_dynamics.py", ROOT / "TipVoxel/TipVoxel_API.py"])
    root.mkdir(exist_ok=True)
    return [(root / f"noise-{s}-{ny}-{nx}-{b}-{seed}.npz", s, ny, nx, b, seed)
            for s in LEVELS for ny, nx, b in CONFIGS for seed in SEEDS]


def run(args):
    cache, native, path, s, ny, nx, budget, seed = args
    if path.exists():
        return
    axes = tuple(np.linspace(a[0], a[-1], k) for a, k in zip(native, (ny, nx)))
    axes += (design(budget, 16, native)[0][2],)
    with Simulator(DATA) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k: np.load(cache / (k + ".npy"), mmap_mode="r") for k in ("FrequencyShift", "Current")}
        sim._reader.point = reader.point
        data = p5_scan(Noisy(sim, s, seed), axes, budget, TOL)
        reader.h5.clear()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(path.name, flush=True)


def evaluate(cache, native, params):
    rows = []
    for path, s, ny, nx, b, seed in jobs(cache):
        with np.load(path) as d:
            data, dwell = d["rows"], float(d["dwell"])
        for col, mode in ((3, "inverse"), (4, "raw last third")):
            for variant in ("iso", "wide"):
                if mode != "inverse" and variant == "wide":
                    continue
                r = score(data, cache, native, params, test_columns(), col, variant=variant)
                rows.append(dict(noise_Hz_at_1ms=s, seconds=b, grid=f"{ny}x{nx}", sites=len(data),
                                 dwell_ms=round(1000 * dwell, 4), seed=seed, readings=mode, gp=variant,
                                 **{k: round(v, 4) for k, v in r.items()}))
                print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "noise.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    cache, native, params = build()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, [(cache, native, *j) for j in jobs(cache)]))
    evaluate(cache, native, params)
