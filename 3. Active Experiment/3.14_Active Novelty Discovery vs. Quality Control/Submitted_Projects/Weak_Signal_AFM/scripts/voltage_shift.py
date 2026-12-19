"""A second tip failure model. The voltage offsets are illustrative, not fitted to a paper."""

from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from twin import ArrayTwin, MexpsimuTwin
from novelty import run_checked
from transfer import DriftGuard

OFFSETS_MV = (0, 50, 100, 200, 300)
OUT = ROOT / "results" / "voltage-shift.csv"


@lru_cache(None)
def data():
    raw = MexpsimuTwin("artificial_defect_cAFM")
    return raw.overview(), raw.full_spectra_for_scoring(), raw.energy


def shift(v, curve, offset):
    """Move the response to higher bias, clamping queries below the first voltage."""
    if offset < 0 or not np.all(np.diff(v) > 0):
        raise ValueError("Expected nonnegative offset and increasing voltage")
    return np.interp(v - offset, v, curve)


class VoltageShift(ArrayTwin):
    def __init__(self, image, curves, v, offset_mv, onset, seed):
        super().__init__(image, curves, v)
        self.offset = offset_mv / 1000
        self.onset = onset
        self.rng = np.random.default_rng([seed, 28])

    def measure(self, r, c):
        y = super().measure(r, c)
        if self.n_measured >= self.onset and self.offset:
            y = shift(self.energy, y, self.offset)
        return y * self.rng.lognormal(0.0, 0.05) + self.rng.normal(0.0, 0.3e-12, len(y))


def trial(seed):
    a, b, v = data()
    band = (v >= 1) & (v <= 1.25)
    onset = int(np.random.default_rng([seed, 83]).integers(11, 37))

    def prop(c):
        return float(np.log10(max(c[band].mean(), 1e-13)))

    rows = []
    for offset in OFFSETS_MV:
        monitor = DriftGuard()
        twin = VoltageShift(a, b, v, offset, onset, seed)
        run = run_checked(twin, prop, "spread", seed=seed, guard=monitor)
        if offset == 0:
            control = run
        else:
            before = slice(0, onset - 1)
            np.testing.assert_array_equal(
                run.measured[before], control.measured[before]
            )
            np.testing.assert_array_equal(run.values[before], control.values[before])
        assert len(run.values) <= 50
        rows.append(
            dict(
                seed=seed,
                offset_mv=offset,
                onset=onset,
                warning=monitor.warning or "",
                stop=monitor.alarm or "",
                calls=len(run.values),
                references=run.roles.count("reference"),
                retained=int(sum(run.used[onset - 1 :])) if offset else 0,
                error=run.rmse / np.std(run.truth),
            )
        )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for group in pool.map(trial, range(44000, 44100)) for r in group]
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for mv in OFFSETS_MV:
        group = [r for r in rows if r["offset_mv"] == mv]
        after = [
            r["warning"] - r["onset"]
            for r in group
            if r["warning"] and r["warning"] >= r["onset"]
        ]
        print(
            mv,
            "mV",
            len(after),
            "warned at or after onset,",
            sum(bool(r["stop"]) for r in group),
            "stops,",
            sum(bool(r["warning"]) for r in group) - len(after),
            "early warnings, median delay",
            np.median(after) if after else "n/a",
            "means for retained, references, error",
            *(
                np.mean([r[k] for r in group])
                for k in ("retained", "references", "error")
            ),
        )
