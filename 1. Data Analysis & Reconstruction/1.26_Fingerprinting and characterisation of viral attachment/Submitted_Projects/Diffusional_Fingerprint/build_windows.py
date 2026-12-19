"""
Build data/spotfp_W<w>.parquet for every window in the sensitivity grid.

    python build_windows.py 15 20 30 60 80 150

Existing files are kept; only missing windows are computed. Each window is one
pass over the 275 spot files on the drive.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spotfp  # noqa: E402

GRID = (15, 20, 30, 60, 80, 150)


def main(windows):
    (HERE / "data").mkdir(exist_ok=True)
    for w in windows:
        f = HERE / "data" / f"spotfp_W{w}.parquet"
        if f.exists():
            print(f"W={w:<4} exists, skipping")
            continue
        t0 = time.time()
        fp = spotfp.compute_all(window=w, verbose=False)
        fp.to_parquet(f)
        print(f"W={w:<4} {len(fp):>7,} tracks  {time.time() - t0:5.1f}s -> {f.name}",
              flush=True)


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]] or list(GRID)
    main(args)
