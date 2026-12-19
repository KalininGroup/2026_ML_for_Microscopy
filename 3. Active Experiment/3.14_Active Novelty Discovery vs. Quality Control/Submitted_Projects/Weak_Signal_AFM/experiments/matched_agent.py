"""Compare final decisions on the identical first ten curves of scans 13 to 36."""

import os, sys, csv
from pathlib import Path
from collections import Counter

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
import agent_microscope as scope
from novelty import run_checked
from transfer import DriftGuard


class Capture:
    def __init__(self, twin):
        self.twin = twin
        self.curves = []

    def __getattr__(self, name):
        return getattr(self.twin, name)

    def measure(self, row, col):
        c = self.twin.measure(row, col)
        self.curves.append(c.copy())
        return c


def rows(number):
    scan = scope.Scan(number)
    seed, onset, twin, masks, prop = scope.scene(number)
    captured = Capture(twin)
    run = run_checked(
        captured, prop, "spread", n_seed=10, budget=40, seed=seed, guard=DriftGuard()
    )
    assert scan.state["done"] and (onset is None or onset > 10)
    assert np.array_equal(captured.curves[:10], scan.curves[:10])
    assert twin.log[:10] == scan.twin.log[:10]
    for k, (r, c, kind) in enumerate(twin.log[:10]):
        group = (
            "unmodified"
            if kind is None
            else ("other" if kind in scope.NEW_KINDS else "original")
        )
        yield dict(
            scan=number,
            reading=k + 1,
            row=r,
            col=c,
            group=group,
            injection=kind or "none",
            agent=scan.label(k),
            rules=run.decisions[k],
            agent_excluded=int(k not in scan.kept()),
            rules_excluded=int(not run.used[k]),
        )


if __name__ == "__main__":
    data = [d for n in range(13, 37) for d in rows(n)]
    with Path(__file__).with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    for g in ("original", "other", "unmodified"):
        part = [r for r in data if r["group"] == g]
        print(
            g,
            len(part),
            "across",
            len(set(r["scan"] for r in part)),
            "scans",
            "excluded by agent, rules",
            Counter((r["agent_excluded"], r["rules_excluded"]) for r in part),
        )
        print(Counter((r["agent"], r["rules"]) for r in part))
