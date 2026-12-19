"""Run T9 flat tops (code/team/shape_tests.py) on all cached train/val scans and
summarise by class and sample type. ANALYSIS ONLY: uses sample_category and
tip_params (to split flat-ended vs round fractures), which the detector never may.

Window as in Eryn's notebooks/flat_top_test.py: every 3rd line from 100, scored
from onset+50 (clean: from line 200). Gratings are flagged by is_grating (data);
pores by sample_category (no data gate for pores works yet).

Usage: python tools/run_t9_all.py [--workers 4] [--limit N]
Writes cache/t9_all.csv (per scan) and prints the summary tables.
"""
import argparse, csv, json, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from team.shape_tests import averaged, is_grating, _window_rise  # noqa: E402

GRID = range(100, 1024, 3)


def one(sid):
    d = np.load(ROOT / "cache" / "rows" / f"{sid}.npz")
    on = int(d["onset_line"]); pix = float(d["pixel_size_nm"]); cls = int(d["degradation_class"])
    z = averaged(d["trace"], d["retrace"])
    a0 = on + 50 if on >= 0 else 200
    zs = _window_rise(z, pix, [y for y in GRID if y >= a0], 2, context_lines=GRID, per_line=True)
    tp = json.loads(str(d["tip_params"]))
    sub = ""
    if cls == 2:
        sub = "flat" if tp.get("plateau_radius_nm", 0) > 0 else "round"
    return dict(scan_id=sid, split=str(d["split"]), cls=cls, sub=sub, sample=str(d["sample_category"]),
                pix=pix, grating=is_grating(z), median_z=float(np.median(zs)) if zs.size else np.nan,
                share_gt3=float(np.mean(zs > 3)) if zs.size else np.nan, n_lines=int(zs.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ids = [e["scan_id"] for e in json.load(open(ROOT / "cache" / "rows" / "index.json"))]
    if a.limit:
        ids = ids[:a.limit]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, ids))
    print(f"{len(rows)} scans in {time.time() - t0:.0f} s")
    if not a.limit:
        with open(ROOT / "cache" / "t9_all.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    names = {0: "clean", 1: "blunting", 2: "fracture", 3: "double", 4: "debris"}

    def label(r):
        return names[r["cls"]] + (f"-{r['sub']}" if r["sub"] else "")

    def fmt(rs):
        v = np.array([r["median_z"] for r in rs]); v = v[np.isfinite(v)]
        if not v.size:
            return "   -"
        return f"{int(np.sum(v > 3)):2d}/{v.size:<2d} z>3, median {np.median(v):+.1f}"

    ok = [r for r in rows if not r["grating"] and r["sample"] != "pores"]
    print("\n== T9 median z after onset+50, non-grating non-pore scans ==")
    print(f"{'class':16s} {'train':28s} {'val':28s}")
    for lab in ["clean", "blunting", "fracture-flat", "fracture-round", "double", "debris"]:
        rs = [r for r in ok if label(r) == lab]
        print(f"{lab:16s} {fmt([r for r in rs if r['split'] == 'train']):28s} {fmt([r for r in rs if r['split'] == 'val']):28s}")

    print("\n== train+val, by sample type (scans with median z > 3 / n) ==")
    labs = ["clean", "blunting", "fracture-flat", "fracture-round", "double", "debris"]
    print(f"{'sample':18s}" + "".join(f"{l[:10]:>12s}" for l in labs))
    by = defaultdict(list)
    for r in rows:
        by[r["sample"] + (" [gate:grating]" if r["grating"] and r["sample"] != "grating" else "")].append(r)
    for s in sorted(by):
        cells = []
        for lab in labs:
            v = np.array([r["median_z"] for r in by[s] if label(r) == lab]); v = v[np.isfinite(v)]
            cells.append(f"{int(np.sum(v > 3))}/{v.size}" if v.size else "-")
        print(f"{s[:18]:18s}" + "".join(f"{c:>12s}" for c in cells))

    print("\n== clean scans: share of scored lines with z > 3 (alarm risk), by sample ==")
    cl = defaultdict(list)
    for r in rows:
        if r["cls"] == 0 and np.isfinite(r["share_gt3"]):
            cl[r["sample"]].append(r["share_gt3"])
    for s in sorted(cl):
        v = np.array(cl[s])
        print(f"{s:18s} n={v.size:2d}  mean {v.mean():.0%}  max {v.max():.0%}")
    print(f"\ngating check: is_grating flags {sum(r['grating'] for r in rows)} scans; "
          f"{sum(r['grating'] and r['sample'] == 'grating' for r in rows)} of them are gratings "
          f"(of {sum(r['sample'] == 'grating' for r in rows)})")


if __name__ == "__main__":
    main()
