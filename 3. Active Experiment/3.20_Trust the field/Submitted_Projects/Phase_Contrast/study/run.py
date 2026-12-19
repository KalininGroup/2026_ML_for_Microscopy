"""Run the offline Holography interface from any directory."""
import os
from pathlib import Path
import sys


def run():
    if not __debug__:
        print("Keep consistency checks enabled. Remove -O or -OO.", file=sys.stderr)
        return 2
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from holography.cli import main
    return main()


if __name__ == "__main__":
    raise SystemExit(run())
