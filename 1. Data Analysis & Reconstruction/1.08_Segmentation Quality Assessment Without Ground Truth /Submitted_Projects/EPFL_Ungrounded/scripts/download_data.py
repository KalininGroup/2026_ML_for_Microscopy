"""Download and unzip the hackathon datasets. Standard library only, works on Linux, macOS and Windows.

Run it before `uv sync` if you like:
    python scripts/download_data.py fibsem          # FIB-SEM 2D, 1.1 GB
    python scripts/download_data.py s1              # all of subject 1, about 14 GB
    python scripts/download_data.py all --dest /scratch/data

Downloads resume if interrupted. Files go to $DATA_DIR (default ./data).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

Z = "https://zenodo.org/records"
DATASETS = {
    "fibsem": ("s1_fibsem", [f"{Z}/24786597/files/{f}?download=1"
                             for f in ("data.zip", "data.csv", "labels.csv", "key.csv", "data_preview.png")]),
    "cryoet": ("s1_cryoet", [f"{Z}/24830753/files/CryoET_Synaptic_Vesicle.zip?download=1"]),
    "placenta": ("s1_placenta", [f"{Z}/24831145/files/dataset.zip?download=1"]),
}
GROUPS = {"s1": ["fibsem", "cryoet", "placenta"], "all": list(DATASETS)}


def fetch(url: str, out: Path) -> None:
    done = out.stat().st_size if out.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "hackathon-downloader"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # already complete
            print(f"  {out.name}: already complete")
            return
        raise
    with resp:
        if done and resp.status != 206:  # server ignored the range, start again
            done = 0
        total = int(resp.headers.get("Content-Length", 0)) + done
        with open(out, "ab" if done else "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {out.name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()


def unzip(zpath: Path) -> None:
    marker = zpath.with_suffix(".unzipped")
    if marker.exists():
        return
    print(f"  unzipping {zpath.name}")
    with zipfile.ZipFile(zpath) as zf:
        members = [m for m in zf.namelist() if "__MACOSX" not in m and not m.endswith(".DS_Store")]
        zf.extractall(zpath.parent, members=members)
    marker.touch()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="+", choices=[*DATASETS, *GROUPS])
    ap.add_argument("--dest", default=os.environ.get("DATA_DIR", "data"))
    ap.add_argument("--keep-zip", action="store_true", help="keep the zips after unzipping (needs twice the disk)")
    args = ap.parse_args()

    names = [n for w in args.which for n in GROUPS.get(w, [w])]
    dest = Path(args.dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"free disk at {dest}: {shutil.disk_usage(dest).free / 1e9:.0f} GB")

    for name in dict.fromkeys(names):
        folder, urls = DATASETS[name]
        out_dir = dest / folder
        out_dir.mkdir(exist_ok=True)
        print(f"[{name}] -> {out_dir}")
        for url in urls:
            out = out_dir / url.rsplit("/", 1)[1].split("?")[0]
            if out.with_suffix(".unzipped").exists():
                print(f"  {out.name}: already unzipped")
                continue
            fetch(url, out)
            if out.suffix == ".zip":
                unzip(out)
                if not args.keep_zip:
                    out.unlink()
    print("done. Set DATA_DIR to", dest.resolve())


if __name__ == "__main__":
    sys.exit(main())
