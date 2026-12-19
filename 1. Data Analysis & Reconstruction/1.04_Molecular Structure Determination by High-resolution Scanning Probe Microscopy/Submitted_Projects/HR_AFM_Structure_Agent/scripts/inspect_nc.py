"""Summarise GXSM .nc scans in a folder: scan number, channel, size, value range, comment.
Usage: python scripts/inspect_nc.py data/raw/HRAFM-exp-images/TOAT-Cl-2Br [--n 6]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, "src")
from hrafm.io import gxsm_meta, pair_channels

ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()
pairs = pair_channels(a.folder)
print(f"{len(pairs)} scans in {a.folder}; channels per scan e.g. {list(next(iter(pairs.values())).keys()) if pairs else []}")
files = sorted(Path(a.folder).glob("*.nc"))[: a.n]
for f in files:
    m = gxsm_meta(f)
    print(f"\n{m['file']}\n  scan {m['scan']} {m['direction']} channel={m['channel']} unit={m.get('unit')!r} "
          f"shape={m['shape']} layers={m['layers']}\n  range x,y,z = {m.get('rangex')}, {m.get('rangey')}, {m.get('rangez')}  "
          f"dx,dy,dz = {m.get('dx')}, {m.get('dy')}, {m.get('dz')}\n  values {m['min']:.4g} .. {m['max']:.4g}"
          f"\n  title={m.get('title')!r} date={m.get('dateofscan')!r}\n  comment={m.get('comment', '')[:200]!r}")
