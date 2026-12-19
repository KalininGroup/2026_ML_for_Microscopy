"""One-command reproduction.

    python -m trustatoms.pipeline            # full: 96 validation + 404 test scenes (~1.5 h on 4 cores)
    python -m trustatoms.pipeline --quick    # 24 validation + 40 test scenes (~10 min)

Assumes the starter's prepared data exist (see README): data/prepared/experimental
and data/prepared/ladder-all (all 500 noise-ladder scenes).
"""

import argparse
from pathlib import Path

from atoms_challenge.data import read_manifest

from . import audit, evaluate, figures, sweep

BOOT = ["raw", "gauss0.5", "gauss1", "gauss2", "median3", "tv", "wavelet", "nlm"]


def main(root=".", quick=False, workers=4):
    root = Path(root)
    exp = root / "data/prepared/experimental"
    lad = root / "data/prepared/ladder-all"
    tag = "quick" if quick else "full"
    sw = root / "outputs" / tag / "sweep"
    jobs = [("experimental", exp, None, None), ("ladder-val", lad, "validation", 24 if quick else None), ("ladder-test", lad, "test", 40 if quick else None)]
    for name, data, split, n in jobs:
        d = sw / name
        if not (d / "images.parquet").exists():
            groups = None
            if n:
                groups = set(sorted({r["group_id"] for r in read_manifest(data, split)})[:n])
            sweep.run(data, d, list(sweep.core.ENHANCERS), split, groups, BOOT, 12, workers)
        if not (d / "audit.parquet").exists():
            audit.run(data, d, d / "audit.parquet", workers)
    rep = root / "outputs" / tag / "report"
    wei = root / "data/prepared/wei-experimental"
    if (wei / "manifest.csv").exists():  # optional Wei transfer set
        d = sw / "wei"
        if not (d / "images.parquet").exists():
            sweep.run(wei, d, list(sweep.core.ENHANCERS), None, None, BOOT, 12, workers)
        if not (d / "audit.parquet").exists():
            audit.run(wei, d, d / "audit.parquet", workers)
    summary = evaluate.main(
        sw / "ladder-val", sw / "ladder-test", sw / "experimental", rep, lad, exp,
        (sw / "wei") if (wei / "manifest.csv").exists() else None, wei if (wei / "manifest.csv").exists() else None,
    )
    figures.all_figures(rep, exp, lad, rep / "figures")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(quick=a.quick, workers=a.workers)
