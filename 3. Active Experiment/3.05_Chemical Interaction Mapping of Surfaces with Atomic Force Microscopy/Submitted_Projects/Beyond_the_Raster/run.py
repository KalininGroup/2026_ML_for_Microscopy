"""Run from the repository root with the pinned environment; see README."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "analyse", "replicate", "all"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--methods", nargs="+", default=["raster", "uniform", "fixed", "adaptive"])
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed logs (same code only)")
    options = parser.parse_args()
    from afm.setup import verify, RUNS
    from afm.experiment import protocol, collect
    verify()
    if options.stage in ("prepare", "all"):
        import numpy as np
        from afm import characterize, reference
        characterize.main()
        reference.make_synthetic()
        np.save(RUNS / "reference.npy", reference.dense(protocol())["total"])
    if options.stage in ("acquire", "all"):
        collect(options)
    if options.stage in ("analyse", "all"):
        from afm.report import analyse
        analyse(options.dev)
    if options.stage in ("replicate", "all") and not options.dev:
        from afm.replicate import replicate
        replicate(options.workers)


if __name__ == "__main__":
    main()
