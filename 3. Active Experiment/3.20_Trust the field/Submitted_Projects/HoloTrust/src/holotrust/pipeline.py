"""Reproduce every number and figure in the report.

    python -m holotrust.pipeline          # full: ~8 min on 4 CPU cores
    python -m holotrust.pipeline --quick  # smoke run: small scene counts

Order: validation replay (development), frozen test replay, failure
diagnostics, real vacuum noise-budget check (needs
``python -m holo_challenge.download`` first), figures and headline numbers.
"""

import argparse
from pathlib import Path

from . import diagnose, evaluate, experimental, figures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    out = a.output
    w = str(a.workers)
    val, test, per_fault, boot = (14, 28, 4, 8) if a.quick else (140, 350, 24, 16)
    evaluate.main(["--split", "validation", "--scenes", str(val), "--output", out, "--workers", w])
    evaluate.main(["--split", "test", "--scenes", str(test), "--output", out, "--workers", w])
    diagnose.main(["--per-fault", str(per_fault), "--output", out, "--workers", w])
    if Path("data/public/manifest.json").exists():
        experimental.main(["--output", f"{out}/experimental", "--n-boot", str(boot)])
        figures.main(["--outputs", out])
    else:
        print("Public vacuum data not found: run `python -m holo_challenge.download`, then rerun.")


if __name__ == "__main__":
    main()
