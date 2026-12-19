"""Reproduce the 3.14 transfer and instrument stress tests from the repository root."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from novelty import ArtifactTwin, check_shape, plant_regions, run_checked
from sampling import run_experiment
from transfer import ReferenceGuard, TipReplay, cyclic_check, loop_span
from twin import ArrayTwin, MexpsimuTwin

PTO = ("PTO_BEPS_1d3um", "PTO_BEPS_1d7um", "PTO_BEPS_3um")
CAFM = "artificial_defect_cAFM"


@lru_cache(None)
def data(name):
    raw = MexpsimuTwin(name, channel="image")
    if name == CAFM:
        raw, _ = plant_regions(raw, [(34, 15, 3, 20.), (12, 18, 3, 0.1)])
    return raw.overview(), raw.full_spectra_for_scoring(), raw.energy


def trial(job):
    name, seed, condition = job
    image, spectra, voltage = data(name)
    pto = name in PTO
    band = (voltage >= 1.) & (voltage <= 1.25)
    prop = loop_span if pto else lambda c: float(np.log10(max(c[band].mean(), 1e-13)))
    onset = int(np.random.default_rng([seed, 83]).integers(11, 37))
    rate = 0.05 if condition in ("transient", "mixed") else 0.
    gain = {"weak": 0.1, "mild": 0.7, "mixed": 0.25}.get(condition, 1.)
    if condition == "variable":
        rng = np.random.default_rng([seed, 94])
        onset = int(rng.integers(11, 51))
        gain = rng.uniform(0.1, 0.9)
        rate = 0.05
    strategies = ("plain", "original", "cyclic") if pto else ("original", "guard")
    rows = []
    for method in strategies:
        twin = ArrayTwin(image, spectra, voltage)
        if not pto:
            twin = TipReplay(twin, onset, gain, seed)
        stream = ArtifactTwin(twin, seed=seed, rate=rate)
        guard = ReferenceGuard() if method == "guard" else None
        if method == "plain":
            run = run_experiment(stream, prop, "spread", n_seed=10, budget=40, seed=seed)
            rmse, roles = run.rmse[-1], ["sample"] * 50
            decisions, used = np.full(50, "normal"), np.ones(50, dtype=bool)
        else:
            run = run_checked(stream, prop, "spread", seed=seed, guard=guard,
                              shape_fn=cyclic_check(voltage) if method == "cyclic" else check_shape)
            rmse, roles = run.rmse, run.roles
            decisions, used = np.array(run.decisions), run.used
        if not rows:
            start = run.measured[:10]
        np.testing.assert_array_equal(run.measured[:10], start)
        n = len(stream.log)
        assert n == len(roles) <= 50 and (n == 50 or (guard and guard.alarm))
        if guard:
            assert "reference" in roles, "guard was not exercised"
        injected = np.array([kind is not None for _, _, kind in stream.log])
        failed = (np.arange(1, n + 1) >= onset) & (gain < 1)
        alarm = guard.alarm if guard else None
        rows.append(dict(dataset=name, seed=seed, condition=condition, method=method,
                         measurements=n, gain=gain, onset=onset if gain < 1 else "", alarm=alarm or "",
                         ref=roles.count("reference"), neighbour=roles.count("neighbour"),
                         injected=injected.sum(), caught=(injected & (decisions == "artifact")).sum(),
                         clean_reject=(~injected & ~failed & (decisions == "artifact")).sum(),
                         quarantine=(decisions == "quarantine").sum(),
                         weak_kept=(failed & used).sum(), weak_novel=(failed & (decisions == "novelty")).sum(),
                         retained=used.sum(), relative_rmse=rmse/run.truth.std()))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "transfer.csv")
    args = parser.parse_args()
    jobs = [(name, seed, condition) for seed in range(args.seeds)
            for name in (CAFM, *PTO)
            for condition in (("healthy", "weak", "transient", "mixed", "mild") if name == CAFM else ("transient",))]
    jobs.extend((CAFM, seed, "variable") for seed in range(100, 100 + 4 * args.seeds))
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", newline="") as f:
        for i, rows in enumerate(pool.map(trial, jobs)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
