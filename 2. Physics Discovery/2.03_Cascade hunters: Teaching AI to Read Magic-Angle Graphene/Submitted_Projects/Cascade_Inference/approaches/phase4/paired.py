"""Exploratory geometry-matched checks on theory only. No experimental inputs."""
import argparse
from collections import defaultdict

import numpy as np

from .ledger import HERE, checked, job, load, save, sha
from .matching import library
from .observables import NU, correlation, energy_grid, nearest, sample_energy
from .qmc import SETTINGS, distribution, reference, source

EPS = (6., 10.)
MESH = np.arange(7, 22) / 10
TOLERANCE = .025
METRICS = ("rho", "fraction_4", "first_exit", "R1", "local_end", "W1", "J1", "de70")


def sampled(nu):
    return bool(np.max(abs(nu[nearest(nu, MESH)] - MESH)) <= TOLERANCE)


def mirror_check(nu, y):
    """Separate symmetry of the solver from different neighbor choices at a missing node."""
    picks = nu[nearest(nu, NU)]
    same = abs(picks[31:] + picks[29::-1]) < 1.e-9
    if not np.allclose(y[31:][same], y[29::-1, ::-1][same], rtol=1.e-7, atol=1.e-8):
        raise ValueError("Inconsistent IPT spectra at mirrored nodes")
    return int(sum(~same))


def paired(rows):
    """Pair within each geometry. Never substitute a different angle or tunneling ratio."""
    groups = defaultdict(dict)
    for (theta, eps, ratio), row in rows:
        if eps in EPS:
            by_eps = groups[theta, ratio]
            if eps in by_eps:
                raise ValueError("Duplicate material")
            by_eps[eps] = row
    pairs = [(g[EPS[0]], g[EPS[1]]) for g in groups.values() if set(g) == set(EPS)]
    result = dict(n_geometries=len(groups), n_unpaired=len(groups) - len(pairs))
    for name in ("all", "well_sampled"):
        use = [(a, b) for a, b in pairs if name == "all" or (a["sampled"] and b["sampled"])]
        out = {"n": len(use)}
        for key in METRICS:
            diff = [b[key] - a[key] for a, b in use if a[key] is not None and b[key] is not None]
            out[key] = dict(**distribution(diff), positive=sum(x > 1.e-10 for x in diff),
                            negative=sum(x < -1.e-10 for x in diff))
        result[name] = out
    return result


def compare(previous):
    nu, w, a = source(2)
    indices = nearest(nu, NU)
    results = {}
    for name, (limit, sigma) in SETTINGS.items():
        energy = energy_grid(limit)
        obs = sample_energy(w, a[indices], energy, sigma)
        points, tables = library(energy, {p: (p, sigma) for p in ("f", "total")})
        results[name] = {}
        for projection, cases in tables.items():
            rows = []
            offsets, differences = [], defaultdict(int)
            for point, table in zip(points, cases, strict=True):
                if point[1] not in EPS:
                    continue
                y, readout = reference(energy, NU, table)
                features = readout["electrons"]
                offsets.append(mirror_check(table[0], y))
                for key, v in features.items():
                    other = readout["holes"][key]
                    if v != other and (v is None or other is None or abs(v - other) > 1.e-8):
                        differences[key] += 1
                r, width = features["R1"], features["W1"]
                end = r + width if r is not None and width is not None else None
                rows.append((point, dict(**features, rho=correlation(obs, y),
                                         local_end=end, sampled=sampled(table[0]))))
            for eps in EPS:
                best = max(row["rho"] for p, row in rows if p[1] == eps)
                if abs(best - previous[name][projection]["eps_profile"][str(eps)]) > 1.e-12:
                    raise ValueError("Did not reproduce QMC profile")
            results[name][projection] = paired(rows)
            results[name][projection]["mirror"] = dict(
                templates=len(rows), unpaired_nodes=sum(offsets),
                templates_with_unpaired_nodes=sum(x > 0 for x in offsets),
                side_difference_counts=dict(differences))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qmc_run")
    args = ap.parse_args()
    with job("paired", "Exploratory group 2 comparison at fixed geometry",
             previous=args.qmc_run, seeds="none", plan_sha256=sha(HERE / "log.md"),
             config=dict(epsilon=EPS, mesh=MESH.tolist(), tolerance=TOLERANCE,
                         metrics=METRICS, settings=SETTINGS)) as (folder, record):
        prior, _ = checked(args.qmc_run, "qmc")
        record["qmc_sha256"] = sha(prior / "qmc.json")
        results = compare(load(prior / "qmc.json")["2"])
        record["excluded"] = "Counts by matched support and by defined metric in paired.json"
        record["n"] = results["standard"]["total"]["all"]["n"]
        save(folder / "paired.json", results)
        for setting, values in results.items():
            for name, d in values.items():
                print(setting, name, d["all"]["rho"], d["well_sampled"]["J1"])


if __name__ == "__main__":
    main()
