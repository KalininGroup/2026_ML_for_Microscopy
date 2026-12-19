"""Download challenge data from Zenodo.  Examples:
  python scripts/download_data.py --list                      # show files and sizes only
  python scripts/download_data.py --dataset fibsem --out data  # download one dataset
  python scripts/download_data.py --dataset all --out data
"""
import argparse, sys
sys.path.insert(0, ".")
from src.data_loader.zenodo import DATASETS, list_files, download_record

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="fibsem", choices=list(DATASETS) + ["all"])
ap.add_argument("--out", default="data")
ap.add_argument("--list", action="store_true", help="only list files and sizes")
ap.add_argument("--include", nargs="*", help="only files whose name contains one of these strings")
ap.add_argument("--no-extract", action="store_true")
a = ap.parse_args()
names = list(DATASETS) if a.dataset == "all" else [a.dataset]
for n in names:
    rid = DATASETS[n]
    if a.list:
        items, title = list_files(rid)
        print(f"\n{n} (record {rid}): {title}\n  {len(items)} files, {sum(i['size'] for i in items) / 1e9:.2f} GB total")
        for i in items[:40]:
            print(f"  {i['size'] / 1e6:10.1f} MB  {i['key']}")
        continue
    last = {}
    def prog(key, done, total):
        pct = f"{100 * done / total:5.1f}%" if total else f"{done / 1e6:.0f} MB"
        print(f"\r{n}: {key[:50]:50s} {pct}", end="", flush=True)
    res = download_record(rid, f"{a.out}/{n}", a.include, not a.no_extract, prog)
    print(f"\nDone: {len(res['files'])} files in {a.out}/{n}; extracted: {res['extracted']}")
