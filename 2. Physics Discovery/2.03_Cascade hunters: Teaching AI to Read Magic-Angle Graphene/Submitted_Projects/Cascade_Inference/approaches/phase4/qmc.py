"""Filling-matched solver stress test, deliberately separate from experimental prediction."""
from pathlib import Path

import cascade_hunters as ch
import numpy as np

from .ledger import job, save, load
from .matching import library
from .observables import NU, correlation, energy_grid, nearest, sample_energy, summarize

SETTINGS = {"standard": (36, 1.5), "broad": (36, 3.), "wide": (60, 1.5)}


def rectangular(values, is_nu):
    """Honor the source README. Occupations can deviate from ideal filling nodes."""
    occ, w, spectrum = values.T
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite columns")
    n = occ if is_nu else occ - 12.
    # Conversion controls floating-point subtraction only, never assignment to a nominal mesh.
    nus, i = np.unique(np.round(n, 8), return_inverse=True)
    energy, j = np.unique(w, return_inverse=True)
    if (len(nus) * len(energy) != len(occ)
            or len(np.unique(i * len(energy) + j)) != len(occ)):
        raise ValueError("Not one datum per spectral bin")
    arr = np.empty((len(nus), len(energy)))
    arr[i, j] = spectrum
    return nus, energy, arr


def madrid(nu, w, a, second):
    # The first group includes overlapping energy meshes and two distinct
    # spectra at nu=-2. Keep both filling choices as separate sensitivity cases.
    u, first, count = np.unique(np.round(w, 9), return_index=True, return_counts=True)
    for coord in u[count > 1]:
        if np.ptp(a[:, np.round(w, 9) == coord], axis=1).max() > 1e-8:
            raise ValueError("Conflicting duplicate frequencies")
    v, multiplicity = np.unique(nu, return_counts=True)
    if not np.array_equal(v[multiplicity > 1], [-2.]) or (nu == -2.).sum() != 2:
        raise ValueError("Unexpected repeated fillings")
    take = np.ones(len(nu), dtype=bool)
    take[np.flatnonzero(nu == -2.)[0 if second else 1]] = False
    return nu[take], u, a[take][:, first]


def source(group):
    second = group == "1b"
    if second:
        group = 1
    path = ch.data_dir() / "theory/qmc" / f"cascade_plot_{group}"
    if group == 1:
        nu, w, a = [np.loadtxt(path / f"{name}.dat") for name in ("nu", "w", "cascades_full")]
        nu, w, a = madrid(nu, w, a, second)
    elif group == 5:
        nu, w, a = rectangular(np.loadtxt(path / "A_tot.csv", delimiter=",", skiprows=1), True)
        nu, a = nu[nu <= 0], a[nu <= 0]
    elif group in (2, 3, 6):
        filename = "aw_tot.dat" if group != 6 else "Aw_tot.dat"
        nu, w, a = rectangular(np.loadtxt(path / filename), False)
    else:
        raise ValueError("Unsupported observable")
    if a.shape != (len(nu), len(w)) or not np.isfinite(a).all():
        raise ValueError("Invalid spectrum")
    i, j = np.argsort(nu), np.argsort(w)
    nu, w = nu[i], w[j]
    if np.any(np.diff(nu) <= 0) or np.any(np.diff(w) <= 0):
        raise ValueError("Nonunique axis")
    return nu, w, a[np.ix_(i, j)]


def flatten(desc):
    """All diagnostic keys carry their units in the readout guide."""
    out = {k: desc[k] for k in ("central", "asym", "multiple", "edge", "median_abs")}
    for tol, values in desc["pin"].items():
        out["fraction_" + tol] = values["fraction"]
        complete = [r["width"] for r in values["runs"] if not (r["left_censored"] or r["right_censored"])]
        out["longest_" + tol] = max(complete, default=None)
    # A threshold exit is distinct from a return into the low-energy interval.
    exits = [r["end"] for r in desc["pin"]["4"]["runs"] if not r["right_censored"]]
    out["first_exit"] = exits[0] if exits else None
    out.update({k: desc["landmarks"][k] for k in
                ("R1", "R2", "W1", "P1", "J1", "J2", "de70", "dep1", "dep2")})
    return out


def distribution(xs):
    v = [x for x in xs if x is not None]
    if not v:
        return dict(n=0)
    return dict(n=len(v), lo=min(v), median=float(np.median(v)), hi=max(v))


def increments(points, observations):
    """Local finite differences per epsilon unit, only adjacent pairs within (theta,r)."""
    slices = {}
    for i, (angle, eps, ratio) in enumerate(points):
        slices.setdefault((angle, ratio), []).append((eps, i))
    output = {}
    for metric in observations[0]:
        slopes = []
        for pairs in slices.values():
            pairs = sorted(pairs)
            for (lo, i), (hi, j) in zip(pairs, pairs[1:]):
                a, b = observations[i][metric], observations[j][metric]
                if a is not None and b is not None:
                    slopes.append((b - a) / (hi - lo))
        output[metric] = dict(**distribution(slopes), positive=sum(v > 1e-10 for v in slopes),
                              negative=sum(v < -1e-10 for v in slopes))
    return output


def reference(energy, grid, table):
    y = table[1][nearest(table[0], grid)]
    desc = summarize(energy, grid, y)
    # Theoretical sides should be mirror-related. Keep separate comparisons.
    features = {side: flatten(v) for side, v in desc.items() if side != "mirror"}
    return y, features


def scan(points, references, obs, readout):
    scores = np.array([correlation(obs, y) for y, _ in references])
    if not np.isfinite(scores).all():
        raise ValueError("Undefined spectral similarity")
    order = np.argsort(-scores, kind="stable")
    best = order[0]
    out = dict(top=[dict(point=points[k], rho=float(scores[k])) for k in order[:5]],
               eps_profile={str(eps): float(max(s for s, p in zip(scores, points) if p[1] == eps))
                            for eps in sorted(set(p[1] for p in points))})
    for side in ("holes", "electrons"):
        if side not in readout:
            continue
        target = flatten(readout[side])
        rows = [features[side] for _, features in references]
        comparisons = {}
        for metric, x in target.items():
            dist = distribution([f[metric] for f in rows])
            value = rows[best][metric]
            delta = None if x is None or value is None else value - x
            comparisons[metric] = dict(qmc=x, best=value, ipt_minus_qmc=delta, **dist)
        out[side] = dict(metrics=comparisons, slopes=increments(points, rows))
    return out


def process(groups):
    outputs, missing = {}, {}
    raw = {}
    for group in [*groups, "1b"]:
        nu, w, a = source(group)
        grid = NU[(NU >= nu.min() - .005) & (NU <= nu.max() + .005)]
        ix = nearest(nu, grid)
        if (group == 5 and np.any(grid > 0)) or grid.size < 20:
            raise ValueError("Unexpected reference range")
        info = dict(n_nu=len(nu), n_w=len(w), first=float(nu.min()), last=float(nu.max()),
                    maximum_filling_distance=float(abs(grid - nu[ix]).max()),
                    minimum_meV=float(w.min()), maximum_meV=float(w.max()),
                    on_grid=len(grid), negative_fraction=float((a < 0).mean()))
        print("QMC", group, info, flush=True)
        raw[group] = (grid, w, a[ix])
        outputs[str(group)] = dict(info=info)
    for key, (limit, sigma) in SETTINGS.items():
        energy = energy_grid(limit)
        points, tables = library(energy, {p: (p, sigma) for p in ("f", "total")})
        cache = {}
        for group, (grid, w, a) in raw.items():
            if w.min() > -limit or w.max() < limit:
                missing[f"{group}/{key}"] = "insufficient energy support"
                continue
            obs = sample_energy(w, a, energy, sigma)
            desc = summarize(energy, grid, obs)
            data = {"readout": desc}
            for projection in ("total", "f"):
                idx = (projection, tuple(grid))
                if idx not in cache:
                    cache[idx] = [reference(energy, grid, t) for t in tables[projection]]
                data[projection] = scan(points, cache[idx], obs, desc)
            outputs[str(group)][key] = data
            print(group, key, {k: v["top"][0] for k, v in data.items() if k != "readout"}, flush=True)
    return outputs, missing


def main():
    cfg = load(Path("configs/phase4/study.json"))
    with job("qmc", "Reference theory only, five local QMC groups vs 86 IPT templates",
             previous="p4-d2257567646e45518efabde85e1881a9",
             seeds="none", config=SETTINGS, groups=cfg["qmc_groups"]) as (folder, record):
        results, missing = process(cfg["qmc_groups"])
        record["excluded"] = missing
        record["n"] = len(results)
        save(folder / "qmc.json", results)


if __name__ == "__main__":
    main()
