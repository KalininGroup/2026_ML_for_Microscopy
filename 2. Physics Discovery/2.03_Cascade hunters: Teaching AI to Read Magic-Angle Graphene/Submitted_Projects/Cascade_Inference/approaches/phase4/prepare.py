"""Custodian step. Never pass filenames, source metadata or loader objects to a predictor."""
import os
from pathlib import Path
import secrets

import numpy as np

from .ledger import job, plain, save, sha

PANELS = (("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"),
          ("oh2021", "fig1c"), ("choi2021natphys", "fig4a"))
KEYS = ("bias", "gate", "didv")


def stripped(path):
    with np.load(plain(path), allow_pickle=False) as z:
        if any(z.files.count(k) != 1 or z[k].dtype.kind not in "fiu" for k in KEYS):
            raise ValueError("Ambiguous physical field")
        b, g, d = (np.array(z[k], dtype="<f8", order="C", copy=True) for k in KEYS)
    if b.ndim != 1 or g.ndim != 1 or d.shape != (len(b), len(g)) or min(d.shape) < 2:
        raise ValueError("Invalid bias × gate map")
    if not all(np.isfinite(v).all() for v in (b, g, d)):
        raise ValueError("Nonfinite map")
    i, j = np.argsort(b), np.argsort(g)
    if np.any(np.diff(b[i]) <= 0) or np.any(np.diff(g[j]) <= 0):
        raise ValueError("Nonunique axes")
    return dict(bias=b[i], gate=g[j], didv=d[np.ix_(i, j)])


def inventory(sample):
    def axis(x):
        return [len(x), *np.round([x[0], x[-1], *np.quantile(np.diff(x), [0, .5, 1])], 6)]
    y = sample["didv"]
    return dict(bias=axis(sample["bias"]), gate=axis(sample["gate"]),
                negative=float((y < 0).mean()), scale=np.quantile(y, [.1, .5, .9]).tolist())


def theory_formats(root):
    for i in (1, 2, 3, 5, 6):
        for p in sorted((root / "theory/qmc" / f"cascade_plot_{i}").iterdir()):
            if p.suffix in (".csv", ".dat"):
                with p.open() as f:
                    first = f.readline().strip()
                    print(i, p.name, len(first.split()), first[:76], 1 + sum(1 for line in f if line.strip()))


def main():
    with job("prepare", "Four STM panels specified in plan, no fit. QMC text formats.",
             seeds="SystemRandom for opaque assignment only") as (folder, record):
        root = Path(os.environ["CASCADE_HUNTERS_DATA"])
        panels = list(PANELS)
        secrets.SystemRandom().shuffle(panels)
        private, summaries = [], []
        for i, (source, panel) in enumerate(panels):
            path = plain(root / "experiment" / source / (panel + ".npz"))
            sample = stripped(path)
            with (folder / f"map{i}.npz").open("xb") as stream:
                np.savez(stream, **sample)
            private.append(dict(source=source, panel=panel, original_sha256=sha(path)))
            summaries.append(inventory(sample))
        save(folder / "association.json", private)
        record["n"] = len(private)
        record["excluded"] = "see plan.md"
        # Do not expose the order of the private key, even for support inspection.
        for summary in sorted(summaries, key=lambda d: d["bias"]):
            print(summary)
        theory_formats(root)


if __name__ == "__main__":
    main()
