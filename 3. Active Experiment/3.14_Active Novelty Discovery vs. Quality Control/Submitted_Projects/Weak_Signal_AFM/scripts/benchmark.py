"""Reproduce the numbers and figures in the README:  python scripts/benchmark.py path/to/test_stem.h5"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plots
import sampling
from twin import ArrayTwin, StemTwin

BANDS = {"dipole mode, 0.35-0.55 eV": (0.35, 0.55), "edge mode, 0.60-0.75 eV": (0.60, 0.75), "bulk mode, 0.80-1.00 eV": (0.80, 1.00)}
N_SEED, BUDGET, REPEATS, CHECKPOINTS = 10, 60, 10, (20, 30, 40, 70)


def main(path):
    twin = StemTwin(path)
    image, spectra, energy = twin.overview(), twin.full_spectra_for_scoring(), twin.energy
    lines = [f"Map error after n spectra, relative to always guessing the average. Mean of {REPEATS} runs, {N_SEED} shared starting points each.", ""]
    for title, band in BANDS.items():
        _, runs = sampling.compare(lambda: ArrayTwin(image, spectra, energy), sampling.band_sum(energy, *band), n_seed=N_SEED, budget=BUDGET, seeds=range(REPEATS))
        error = {s: np.array([r.rmse for r in g]) / g[0].truth.std() for s, g in runs.items()}
        lines += [f"**{title}**", "", "| Strategy | " + " | ".join(f"n = {n}" for n in CHECKPOINTS) + " | Runs better than random at n = 40 | Runs that found the strongest pixel |", "|---|" + "---|" * (len(CHECKPOINTS) + 2)]
        for s in runs:
            wins = "-" if s == "random" else f"{int((error[s][:, 40 - N_SEED] < error['random'][:, 40 - N_SEED]).sum())} of {REPEATS}"
            found = sum(r.gap[-1] == 0 for r in runs[s])
            lines.append(f"| {s} | " + " | ".join(f"{error[s][:, n - N_SEED].mean():.3f}" for n in CHECKPOINTS) + f" | {wins} | {found} of {REPEATS} |")
        lines.append("")
        if band == (0.35, 0.55):
            plots.learning_curves(runs, "rmse").savefig(ROOT / "results" / "map-error.png", dpi=130)
            plots.learning_curves(runs, "gap").savefig(ROOT / "results" / "search.png", dpi=130)
            plots.maps(image, runs["uncertainty"][0]).savefig(ROOT / "results" / "maps.png", dpi=130)
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1])
