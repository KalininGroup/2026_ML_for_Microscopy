"""Paired abrupt gain drops and a spatially uniform negative control."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drift_benchmark import ROOT, recording
from novelty import run_checked
from transfer import DriftGuard, ReferenceGuard, TipReplay
from twin import ArrayTwin


def trial(seed):
    onset = int(np.random.default_rng([seed, 83]).integers(11, 37))
    image, spectra, voltage = recording(seed % 2 == 0)
    band = (voltage >= 1.) & (voltage <= 1.25)

    def prop(curve):
        return float(np.log10(max(curve[band].mean(), 1e-13)))

    # Keep the overview for acquisition, but remove all spatial variation in current.
    uniform = np.broadcast_to(np.linspace(0., 1e-10, len(voltage)), spectra.shape)
    rows = []
    for sample, curves in (("recording", spectra), ("uniform", uniform)):
        for gain in (1., .70, .10):
            for method, factory in (("local", lambda: None), ("fixed", ReferenceGuard),
                                    ("adaptive", DriftGuard)):
                guard = factory()
                sensor = TipReplay(ArrayTwin(image, curves, voltage), onset, gain, seed,
                                   jitter=.05, ramp_calls=1)
                run = run_checked(sensor, prop, "spread", seed=seed, guard=guard)
                if not rows:
                    start = run.measured[:10]
                np.testing.assert_array_equal(run.measured[:10], start)
                stop = getattr(guard, "alarm", None)
                signal = getattr(guard, "warning", stop)
                assert sensor.n_measured == len(run.roles) == (stop or 50)
                calls = np.arange(1, len(run.roles) + 1)
                # Use the same scoring window for the no-loss counterfactual.
                window = calls >= onset
                retained = window & run.used
                novel = retained & (np.array(run.decisions) == "novelty")
                # Count initiating points separately from their agreeing neighbours.
                events = novel & (np.array(run.roles) != "neighbour")
                before = calls < signal if signal else np.zeros_like(window)
                after = calls > signal if signal else np.zeros_like(window)
                rows.append(dict(seed=seed, sample=sample, planted=int(sample == "recording" and seed % 2 == 0),
                                 gain=gain, method=method, onset=onset, signal=signal or "", stop=stop or "",
                                 calls=len(calls), refs=run.roles.count("reference"),
                                 quarantine=run.decisions.count("quarantine"), kept=retained.sum(),
                                 kept_before=(retained & before).sum(), kept_after=(retained & after).sum(),
                                 novel_points=novel.sum(), events=events.sum(),
                                 events_before=(events & before).sum(), events_after=(events & after).sum(),
                                 rmse=run.rmse, relative_rmse=run.rmse / run.truth.std() if sample == "recording" else ""))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (ROOT / "results" / "step.csv").open("w", newline="") as f:
        for i, rows in enumerate(pool.map(trial, range(1100, 1180))):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
