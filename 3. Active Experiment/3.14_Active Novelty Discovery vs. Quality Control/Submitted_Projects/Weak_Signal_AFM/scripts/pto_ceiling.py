"""How much better could the PTO map get if every artifact were caught?

On the PTO scans our cycle checks catch more artifacts, but the map is not better than without any check. Here a perfect
check, which knows the label of every added artifact, shows how much there is to gain.

    python scripts/pto_ceiling.py              # all runs, writes results/pto-ceiling.csv
    python scripts/pto_ceiling.py --report     # the tables
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from novelty import ARTIFACT_KINDS, ArtifactTwin, corrupt, run_checked
from sampling import run_experiment
from transfer import cyclic_check, loop_span
from transfer_benchmark import CAFM, PTO, data
from twin import ArrayTwin

FILE = ROOT / "results" / "pto-ceiling.csv"
METHODS = ("no artifacts", "no checks", "perfect check", "perfect check, neighbours", "cycle checks")
PUBLISHED, NEW = range(20), range(100, 200)  # the seeds of results/transfer.csv, and new ones


def perfect_check(stream):
    """A shape check that looks up whether the newest measurement got an artifact. "spike" is a verdict the loop acts on at once."""
    return lambda curve: "spike" if stream.log[-1][2] is not None else None


def trial(job):
    name, seed = job
    image, spectra, voltage = data(name)
    rows = []
    for method in METHODS:
        stream = ArtifactTwin(ArrayTwin(image, spectra, voltage), seed=seed, rate=0.0 if method == "no artifacts" else 0.05)
        if method in ("no artifacts", "no checks"):
            run = run_experiment(stream, loop_span, "spread", n_seed=10, budget=40, seed=seed)
            rmse, rejected, neighbours = run.rmse[-1], np.zeros(len(stream.log), dtype=bool), 0
        else:
            shape = cyclic_check(voltage) if method == "cycle checks" else perfect_check(stream)
            # A limit that nothing reaches: no reading is a surprise, so no neighbour is asked.
            limit = {"z": np.inf} if method == "perfect check" else {}
            run = run_checked(stream, loop_span, "spread", seed=seed, shape_fn=shape, **limit)
            rmse, rejected, neighbours = run.rmse, np.array(run.decisions) == "artifact", run.roles.count("neighbour")
        injected = np.array([kind is not None for *_, kind in stream.log])
        rows.append(dict(dataset=name, seed=seed, method=method, measurements=len(stream.log), neighbours=neighbours,
                         injected=int(injected.sum()), caught=int((injected & rejected).sum()),
                         clean_reject=int((~injected & rejected).sum()), relative_rmse=float(rmse / run.truth.std())))
    return rows


def artifact_shift(name, n=400, seed=0):
    """Typical change (root mean square) of the mapped number by one artifact, in standard deviations of the true map."""
    _, spectra, voltage = data(name)
    band = (voltage >= 1.0) & (voltage <= 1.25)
    value = loop_span if name in PTO else lambda curve: float(np.log10(max(curve[band].mean(), 1e-13)))
    curves = spectra.reshape(-1, spectra.shape[-1])
    truth, rng = np.array([value(curve) for curve in curves]), np.random.default_rng(seed)
    pick = rng.choice(len(curves), n)
    change = {kind: np.array([value(corrupt(curves[i], kind, rng)) - truth[i] for i in pick]) / truth.std() for kind in ARTIFACT_KINDS}
    change["all"] = np.concatenate(list(change.values()))
    return {kind: float(np.sqrt(np.mean(c**2))) for kind, c in change.items()}


def load():
    with FILE.open(newline="") as f:
        return list(csv.DictReader(f))


def report():
    rows = load()
    for title, seeds in (("Seeds 100-199 (new)", NEW), ("Seeds 0-19 (those of transfer.csv)", PUBLISHED)):
        print(f"\n{title}\n\n| Method | " + " | ".join(PTO) + " | All | Against no checks (± SE) | Caught | Normal curves rejected | Neighbours per run |")
        print("|---" * (len(PTO) + 6) + "|")
        error = {(r["dataset"], int(r["seed"]), r["method"]): float(r["relative_rmse"]) for r in rows}
        for method in METHODS:
            table = np.array([[error[name, s, method] for s in seeds] for name in PTO])
            gap = (table - np.array([[error[name, s, "no checks"] for s in seeds] for name in PTO])).ravel()
            own = [r for r in rows if r["method"] == method and int(r["seed"]) in seeds]
            total = {key: sum(int(r[key]) for r in own) for key in ("caught", "injected", "clean_reject", "neighbours", "measurements")}
            change = "-" if method == "no checks" else f"{gap.mean():+.3f} ± {gap.std(ddof=1) / gap.size ** 0.5:.3f}"
            print(f"| {method} | " + " | ".join(f"{x:.3f}" for x in table.mean(axis=1)) + f" | {table.mean():.3f} | {change} | "
                  f"{total['caught']:,} of {total['injected']:,} | {total['clean_reject']:,} of {total['measurements'] - total['injected']:,} | "
                  f"{total['neighbours'] / len(own):.1f} |")
    print("\nChange of the mapped number by one artifact, in standard deviations of the true map\n")
    print("| Data | " + " | ".join(ARTIFACT_KINDS) + " | all |\n" + "|---" * (len(ARTIFACT_KINDS) + 2) + "|")
    for name in (*PTO, CAFM):
        print(f"| {name} | " + " | ".join(f"{x:.2f}" for x in artifact_shift(name).values()) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [row for part in pool.map(trial, [(name, seed) for name in PTO for seed in (*PUBLISHED, *NEW)]) for row in part]
        with FILE.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    report()
