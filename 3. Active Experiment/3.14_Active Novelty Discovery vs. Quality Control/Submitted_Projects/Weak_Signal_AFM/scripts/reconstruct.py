"""Compare original and alternate final maps, without changing the acquisition policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np

from drift_benchmark import ROOT, recording, scenario
from gain_review import estimated_log_gain
from novelty import ArtifactTwin, run_checked
from sampling import GPModel, default_features
from transfer import DriftGuard, TipReplay
from twin import ArrayTwin

CASES = ("healthy", "noisy", "step30", "slow30", "variable", "step90")
OUTPUT = ROOT / "results" / "gain-review.csv"


def predict(image, run, values):
    x, coords = default_features(image, 11)
    np.testing.assert_array_equal(coords, run.coords)
    index = {tuple(p): i for i, p in enumerate(coords)}
    model = GPModel()
    rows = [index[tuple(p)] for p in run.measured[run.used]]
    model.fit(x[rows], values[run.used])
    return model.predict(x)[0]


def trial(job):
    case, seed = job
    image, spectra, voltage = recording(seed % 2 == 0)
    onset, gain, ramp, jitter, rate = scenario(
        "step90" if case == "step30" else case, seed
    )
    if case == "step30":
        gain = 0.7
    band = (voltage >= 1.0) & (voltage <= 1.25)

    def prop(c):
        return float(np.log10(max(c[band].mean(), 1.0e-13)))

    sensor = TipReplay(
        ArrayTwin(image, spectra, voltage), onset or 51, gain, seed, jitter, ramp
    )
    guard = DriftGuard()
    run = run_checked(
        ArtifactTwin(sensor, rate=rate, seed=seed),
        prop,
        "spread",
        seed=seed,
        guard=guard,
    )
    offsets = estimated_log_gain(
        run.values,
        run.roles,
        guard.references,
        guard.checks,
        guard.warning,
        guard.alarm,
    )
    changed = bool(np.any(offsets[run.used]))
    alt = predict(image, run, run.values - offsets) if changed else run.prediction

    # Until here the alternate reconstruction sees no labels or simulator fault parameters.
    def error(p, truth):
        return float(np.sqrt(np.mean((truth - p) ** 2)) / np.std(truth))

    result = dict(
        case=case,
        seed=seed,
        onset=onset,
        planted=int(seed % 2 == 0),
        warning=guard.warning or "",
        stop=guard.alarm or "",
        calls=len(run.values),
        adjusted=int(changed),
        original=error(run.prediction, run.truth),
        alternate=error(alt, run.truth),
    )
    np.testing.assert_allclose(result["original"], run.rmse / np.std(run.truth))
    if case == "step30":
        # Identical observations if the sample, rather than the instrument, changed globally.
        target = np.array([prop(spectra[r, c] * 0.7) for r, c in run.coords])
        result["sample_original"] = error(run.prediction, target)
        result["sample_alternate"] = error(alt, target)
    else:
        result["sample_original"] = result["sample_alternate"] = ""
    return result


def report(rows):
    for case in CASES + ("sample",):
        base = "step30" if case == "sample" else case
        col = "sample_" if case == "sample" else ""
        group = [r for r in rows if r["case"] == base]
        raw, alt = [
            np.array([float(r[col + c]) for r in group])
            for c in ("original", "alternate")
        ]
        delta = alt - raw
        print(
            case,
            len(group),
            sum(int(r["adjusted"]) for r in group),
            "adjusted",
            "improved",
            sum(delta < 0),
            "original %.5f alternate %.5f delta %+.5f SE %.5f"
            % (
                raw.mean(),
                alt.mean(),
                delta.mean(),
                delta.std(ddof=1) / len(delta) ** 0.5,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(
                pool.map(
                    trial,
                    [(case, seed) for case in CASES for seed in range(41000, 41100)],
                )
            )
        with OUTPUT.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with OUTPUT.open() as f:
        report(list(csv.DictReader(f)))
