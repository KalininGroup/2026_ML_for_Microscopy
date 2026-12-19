"""Theory-only input diagnostics following rejection of repeated coordinates."""
import cascade_hunters as ch
import numpy as np

from .ledger import job, save


def describe(x, rows):
    coords, counts = np.unique(x, return_counts=True)
    repeats = []
    for v in coords[counts > 1]:
        y = rows[x == v]
        repeats.append(dict(coord=float(v), n=len(y), max_range=float(np.ptp(y, axis=0).max()),
                            equal=bool((y[0] == y).all())))
    return dict(n=len(x), n_unique=len(coords), first=float(coords[0]), last=float(coords[-1]),
                step=np.quantile(np.diff(coords), [0, .5, 1]).tolist(), repeats=repeats)


def main():
    with job("qmc_input", "Identify repeated coordinates and validate five public theory layouts",
             previous="p4-ea6ee21e905b477ba629e77e4ade6133", seeds="none") as (folder, rec):
        base = ch.data_dir() / "theory/qmc"
        path = base / "cascade_plot_1"
        nu, w, a = [np.loadtxt(path / f"{name}.dat") for name in ("nu", "w", "cascades_full")]
        results = {1: dict(nu=describe(nu, a), w=describe(w, a.T))}
        print("group 1", str(results[1])[:900])
        for i in (2, 3, 5, 6):
            path = base / f"cascade_plot_{i}"
            if i == 5:
                values = np.loadtxt(path / "A_tot.csv", delimiter=",", skiprows=1)
            else:
                values = np.loadtxt(path / ("aw_tot.dat" if i != 6 else "Aw_tot.dat"))
            nu, w, a = values.T
            nu = nu if i == 5 else nu - 12.
            info = dict(n=len(nu), n_nu=len(np.unique(nu)), n_w=len(np.unique(w)),
                        n_pairs=len(np.unique(np.stack([nu, w], 1), axis=0)),
                        min_nu=float(nu.min()), max_nu=float(nu.max()),
                        min_w=float(w.min()), max_w=float(w.max()),
                        max_gap=float(np.diff(np.unique(nu)).max()),
                        finite=bool(np.isfinite(a).all()))
            results[i] = info
            print(i, info)
        rec["n"] = len(results)
        save(folder / "structure.json", results)


if __name__ == "__main__":
    main()
