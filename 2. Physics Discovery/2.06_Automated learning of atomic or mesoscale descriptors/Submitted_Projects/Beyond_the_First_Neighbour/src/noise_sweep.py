"""Reproduce the 31-level noise validation in Beyond the First Neighbour.

Run from the repository root. By default, summarize the saved per-seed counts.
Use --simulate to generate a new CSV in a separate location for comparison.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

import beyond_first_shell as sim
import pilot

SEEDS = range(22, 46)
FAMILIES = {"knight": sim.KNIGHT, "diagonal": sim.DIAG}
NOISES = tuple(i / 100 for i in range(0, 61, 2))
SOURCE = .12
N_FIT, N_REF, N_TEST = 6, 6, 10
COPIES = N_FIT + N_REF + N_TEST
SAVED = Path(__file__).resolve().parents[1] / "results" / "noise_sweep.csv"


def render_tiles(spins, noise, seed):
    # Reuse the same amplitude fluctuations and standardized noise across levels.
    rng = np.random.default_rng((2000 + seed) ^ 100)
    return np.concatenate([pilot.tiles(pilot.render(b, rng, noise))
                           for b in np.split(spins, COPIES)])


def fit(tiles, end):
    """Learn both filters from the same unlabeled subset and shuffled scale."""
    template = tiles[:end].mean((0, 1, 2))
    z = pilot.project(tiles, template)

    def centered(train):
        weights = pilot.conditional_weights(train)
        return weights - weights.mean(0)

    rng = np.random.default_rng(10)
    flat = z[:end].reshape(end, -1)
    null = []
    for _ in range(50):
        shuffled = rng.permuted(flat, axis=1).reshape(z[:end].shape)
        null.append(np.linalg.svd(centered(shuffled), compute_uv=False)[0])
    tau = 1.25 * np.quantile(null, .95)
    _, s, vt = np.linalg.svd(centered(z[:end]), full_matrices=False)
    hard = vt[s > tau].T
    if s[0] <= np.finfo(float).eps or tau == 0:
        soft = np.eye(vt.shape[1])
    else:
        gain = s**2 / (s**2 + tau**2)
        soft = (vt.T * gain) @ vt  # rotate back without changing distances
    return template, pilot.correlations(z), soft, hard, s, tau


def counts(C, L, hard, grid):
    """Correct counts on the 90 tests. Retain every seed via the hard fallback."""
    result = {}
    for name, features in (("full", C), ("hard_or_full", C @ hard if hard.shape[1] else C),
                           ("soft", C @ L)):
        if not np.isfinite(features).all():
            raise ValueError(f"Invalid features for {name}")
        result[name] = round(sim.score(features, grid, N_REF, N_TEST)["hidden"]
                             * len(grid) * N_TEST)
    return result


def compare(case):
    family, seed = case
    far = FAMILIES[family]
    w = .8 / len(far)
    grid = np.array(list(product([.10, .25, .40], [-w, 0., w])))
    a, b = np.tile(grid, (COPIES, 1)).T
    spins, _ = sim.simulate(a, b, far, np.random.default_rng(2000 + seed), sweeps=150)
    fit_end = N_FIT * len(grid)
    test_start = (N_FIT + N_REF) * len(grid)
    base = fit(render_tiles(spins, SOURCE, seed), fit_end)
    template, base_corr, base_L, base_hard, _, _ = base
    rows = []
    for noise in NOISES:
        if noise == SOURCE:
            _, C, L, hard, sv, cutoff = base
            projected = base_corr
        else:
            tiles = render_tiles(spins, noise, seed)
            _, C, L, hard, sv, cutoff = fit(tiles, fit_end)
            projected = pilot.correlations(pilot.project(tiles, template))
        # For full freezing, use source references and target tests only.
        frozen = np.concatenate((base_corr[:test_start], projected[test_start:]))
        row = dict(family=family, seed=seed, noise=noise, trials=N_TEST*len(grid),
                   rank=hard.shape[1], source_rank=base_hard.shape[1],
                   s1=sv[0], s2=sv[1], cutoff=cutoff)
        for mode, data, soft, basis in (("matched", C, L, hard),
                                        ("frozen", frozen, base_L, base_hard),
                                        ("recalibrated", projected, base_L, base_hard)):
            for name, hits in counts(data, soft, basis, grid).items():
                row[f"{mode}_{name}"] = hits
        rows.append(row)
    return rows


def generate(path, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(compare, product(FAMILIES, SEEDS)) for row in batch]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    index = {(r["family"], int(r["seed"]), float(r["noise"])): r for r in rows}
    if set(index) != set(product(FAMILIES, SEEDS, NOISES)) or len(rows) != len(index):
        raise ValueError("Incomplete sweep or duplicate rows")
    samples = np.random.default_rng(415).integers(len(SEEDS), size=(10000, len(SEEDS)))
    for family in FAMILIES:
        def band(key):
            return np.array([np.mean([100 * int(index[family, seed, n][key]) /
                                      int(index[family, seed, n]["trials"])
                                      for n in NOISES if .30 <= n <= .50])
                             for seed in SEEDS])

        print(family, "mean accuracy (%) over noise 0.30 to 0.50")
        for name in ("matched_hard_or_full", "matched_soft", "frozen_soft", "recalibrated_soft"):
            print(f"  {name} {band(name).mean():.2f}")
        # Bootstrap whole seed trajectories, preserving all within-seed pairings.
        for a, b in (("matched_soft", "matched_hard_or_full"),
                     ("recalibrated_soft", "frozen_soft")):
            diff = band(a) - band(b)
            lo, hi = np.quantile(diff[samples].mean(1), [.025, .975])
            print(f"  {a} minus {b} {diff.mean():.2f} points (95% CI {lo:.2f}, {hi:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", type=Path, metavar="OUTPUT_CSV")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.simulate:
        generate(args.simulate, args.workers)
    summarize(args.simulate or SAVED)
