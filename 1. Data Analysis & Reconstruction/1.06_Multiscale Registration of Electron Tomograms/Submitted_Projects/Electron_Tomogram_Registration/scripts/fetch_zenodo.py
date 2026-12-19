"""Download just the needed tomograms from the Zenodo archives (vcc01), stopping early.

The archives are 26-117 GB, but the tomograms we need sit near the start, so the stream is
read only until every wanted file has been saved. Needs curl and zstd.

Example:
    python scripts/fetch_zenodo.py --sets medium_isonet high_isonet --out data
writes data/medium_isonet/*.mrc and data/high_isonet/*.mrc (flat folders).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

MEDIUM = ("24981332", "20261103_VC001_TS_IsonetProcessed_NJ_G04_L15_MediumMag.tar.zst")
HIGH = ("24986409", "20261103_VC001_TS_IsonetProcessed_NJ_G04_L15_HighMag.tar.zst")
LOW = ("24980867", "20261103_VC001_TS_IsonetProcessed_NJ_G04_L15_LowMag.tar.zst")
SETS = {  # name: (archive, member-name pattern, expected count)
    "low_isonet": (LOW, r"corrected_tomos/.*_iter30\.mrc$", 1),
    "medium_isonet": (MEDIUM, r"corrected_tomos/.*_iter30\.mrc$", 1),
    "medium_deconv": (MEDIUM, r"/deconv/.*_40__00Apx\.mrc$", 1),
    "high_isonet": (HIGH, r"^HighMag/warp_tiltseries/reconstruction/corrected_tomos/.*_iter30\.mrc$", 14),
    "high_raw": (HIGH, r"warp_selected_tiltseries/.*/reconstruction/G04_L15_ts_\d+_11__00Apx\.mrc$", 14),
    "high_deconv": (HIGH, r"warp_selected_tiltseries/.*/reconstruction/deconv/.*\.mrc$", 14),
}


def fetch(archive: tuple[str, str], wants: dict[str, tuple[str, int]], out: str, max_gb: float = 0.0) -> dict[str, int]:
    rec, fname = archive
    url = f"https://zenodo.org/records/{rec}/files/{fname}?download=1"
    proc = subprocess.Popen(f'curl -fsSL --retry 5 -A curl/8 "{url}" | zstd -dc', shell=True,
                            stdout=subprocess.PIPE, start_new_session=True)
    got, t0, seen, shown = {k: 0 for k in wants}, time.time(), 0, 0
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for m in tf:
                seen += m.size
                if m.isfile() and m.name.endswith(".mrc") and shown < 40:  # for diagnosis
                    print(f"  seen {m.name}  ({m.size / 1e6:.0f} MB)", flush=True)
                    shown += 1
                if max_gb and seen > max_gb * 1e9:
                    print(f"[{fname[:40]}] stopping: read limit of {max_gb} GB reached", flush=True)
                    break
                if m.isfile():
                    for k, (rx, n) in wants.items():
                        if got[k] < n and re.search(rx, m.name):
                            os.makedirs(f"{out}/{k}", exist_ok=True)
                            with tf.extractfile(m) as s, open(f"{out}/{k}/{os.path.basename(m.name)}", "wb") as d:
                                shutil.copyfileobj(s, d, 16 << 20)
                            got[k] += 1
                            print(f"[{fname[:40]}] {time.time() - t0:5.0f}s {seen / 1e9:5.1f} GB read  "
                                  f"{k} {got[k]}/{n}  {os.path.basename(m.name)}", flush=True)
                            break
                if all(got[k] >= n for k, (_, n) in wants.items()):
                    break
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)  # stop the download once we have everything
        except ProcessLookupError:
            pass
    return got


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", required=True, choices=sorted(SETS))
    p.add_argument("--out", default="data")
    p.add_argument("--max-gb", type=float, default=0.0, help="stop reading an archive after this many GB (0 = no limit)")
    args = p.parse_args()

    by_archive: dict[tuple[str, str], dict[str, tuple[str, int]]] = {}
    for s in args.sets:
        archive, rx, n = SETS[s]
        by_archive.setdefault(archive, {})[s] = (rx, n)
    with ThreadPoolExecutor(len(by_archive)) as ex:
        results = list(ex.map(lambda a: fetch(a, by_archive[a], args.out, args.max_gb), by_archive))
    got = {k: v for r in results for k, v in r.items()}
    print("fetched:", got)
    missing = {s: (got.get(s, 0), SETS[s][2]) for s in args.sets if got.get(s, 0) != SETS[s][2]}
    if missing:
        raise SystemExit(f"incomplete: {missing}")


if __name__ == "__main__":
    main()
