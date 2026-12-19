"""P6/P7 paired scoring: original vs smooth target, iso vs wide GP, with/without current prior."""
import csv
import glob

import numpy as np

from density_check import secondary
from full_reference import build
from layered import score, test_columns, reconstruct
from prescan import OUT, jobs, covariates


def p5_rows(cache, name):
    return np.load(glob.glob(str(cache / "9d0aa9*" / name))[0])["rows"]


def main():
    cache, native, params = build()
    sets = {"test": test_columns(), "secondary": secondary()}
    results = []

    def add(label, seconds, ny, nx, rows, variant, cov=None, extra=0.0):
        for set_name, ij in sets.items():
            s = score(rows, cache, native, params, ij=ij, variant=variant, covariate=cov)
            results.append(dict(seconds=seconds, grid=f"{ny}x{nx}", sites=len(rows), method=label,
                                prescan_s=round(extra, 4), eval=set_name, n_eval=len(ij),
                                **{k: round(v, 4) for k, v in s.items()},
                                prior_layers=(sum(c >= 0 for c in reconstruct.last_choice) if cov else 0)))
            print(results[-1], flush=True)

    raw = p5_rows(cache, "8-8-25.6-0.npz")
    add("classic raw 8x8 (P3 rule)", 25.6, 8, 8, raw[:, [0, 1, 2, 4, 3, 5]], "iso")
    for path, ny, nx, b in jobs(cache):
        settled = p5_rows(cache, f"{ny}-{nx}-{b}-0.001.npz")
        add("P5 settled + iso GP", b, ny, nx, settled, "iso")
        add("P5 settled + wide GP (P6)", b, ny, nx, settled, "wide")
        with np.load(path) as d:
            data = {k: d[k] for k in d.files}
        cands = covariates(data)
        add("prescan scan + wide GP", b, ny, nx, data["rows"], "wide", extra=float(data["overhead"]))
        add("prescan scan + wide GP + current prior (P7)", b, ny, nx, data["rows"], "wide", cands,
            float(data["overhead"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
