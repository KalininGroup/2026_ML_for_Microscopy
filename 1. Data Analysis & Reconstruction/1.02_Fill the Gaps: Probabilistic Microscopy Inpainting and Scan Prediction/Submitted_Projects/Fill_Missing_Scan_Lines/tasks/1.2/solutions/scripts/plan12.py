"""Task 1.2 next-frame line planning. For each test frame t, take the previous frame t-1 of the same SICM series,
scan it with 25% random rows skipped, reconstruct it (linear), and score every row by how badly it is predicted
from its neighbours (leave-one-row-out curvature |P_r - (P_r-1 + P_r+1)/2|, rows-mean). In frame t, skip the
25% of rows with the lowest score (no two adjacent). Compared at the SAME budget against random rows (the official
scar25 mask) and regular rows (every 4th row). Writes scarred sets in the scar.py format so evaluate.py scores them.
usage: plan12.py --out run12/plan25
"""
import sys, csv, json, argparse, shutil
from pathlib import Path
import numpy as np, tifffile
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent)); import lib12 as L
sys.path.insert(0, str(L.ROOT / "kit12")); import scar

def predecessor(name):
    g, o = L._series_key(name)
    files = sorted((L._series_key(p.name)[1], p.name) for p in L.IMG_DIR.iterdir()
                   if p.suffix.lower() in (".png", ".tif", ".tiff") and L._series_key(p.name) and L._series_key(p.name)[0] == g
                   and "(2)" not in p.name)
    prev = [n for oo, n in files if oo < o]
    return prev[-1] if prev else None

def row_scores(prev, frac, seed):
    ch = np.mean([c for c in L.channels(prev)], 0); H = ch.shape[0]
    m = scar.make_mask(ch.shape, [("random_rows", {"fraction": frac})], seed=seed)
    rec = L.linear_fill(ch, m)
    s = np.full(H, np.inf); s[1:-1] = np.abs(rec[1:-1] - 0.5 * (rec[:-2] + rec[2:])).mean(1)
    return s

def adaptive_mask(shape, s, frac):
    H, W = shape; n = int(round(frac * H)); skip = np.zeros(H, bool)
    for r in np.argsort(s):
        if skip.sum() >= n: break
        if np.isinf(s[r]) or skip[max(r-1, 0)] or skip[min(r+1, H-1)]: continue
        skip[r] = True
    m = np.zeros(shape, bool); m[skip] = True; return m

def blockwise_mask(shape, s, k=4):
    """one skipped row per block of k rows (budget 1/k), placed at the row with the lowest score in the block,
    never adjacent to the previous skipped row."""
    H = shape[0]; skip = np.zeros(H, bool); last = -10
    for b in range(0, H, k):
        cand = [r for r in range(b, min(b + k, H)) if r - last > 1 and np.isfinite(s[r])]
        if not cand: continue
        r = min(cand, key=lambda r: s[r]); skip[r] = True; last = r
    m = np.zeros(shape, bool); m[skip] = True; return m

def write_set(out, rows):
    (out / "masks").mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["source", "output", "mask", "label", "coverage"])
        for src, stem, img, m, lab in rows:
            sc = img.astype(np.float32).copy(); sc[m] = np.nan
            tifffile.imwrite(out / f"{stem}.tif", sc); Image.fromarray((m * 255).astype(np.uint8)).save(out / "masks" / f"{stem}_mask.png")
            w.writerow([src, f"{stem}.tif", f"masks/{stem}_mask.png", lab, f"{m.mean():.4f}"])

def main(a):
    sp = L.get_split(); inv = {v: k for k, v in sp["test_sources"].items()}
    off = {r["source"]: r for r in csv.DictReader(open(L.ROOT / "run12" / "scar25" / "manifest.csv"))}
    sets = {"random": [], "regular": [], "adaptive": [], "adaptive_block": [], "oracle_block": []}; info = []
    for tname in sorted(inv):
        src = f"run12/clean/{tname}"; img = L.load(L.ROOT / src); pn = predecessor(inv[tname])
        if pn is None: info.append((tname, None)); continue
        prev = L.load(L.IMG_DIR / pn)
        if prev.shape != img.shape: info.append((tname, "shape")); continue
        r = np.corrcoef(np.mean(L.channels(prev), 0).ravel(), np.mean(L.channels(img), 0).ravel())[0, 1]
        info.append((tname, pn, round(float(r), 3)))
        mo = L.load(L.ROOT / "run12" / "scar25" / off[src]["mask"]); mo = (mo[..., 0] if mo.ndim == 3 else mo) > 127
        H = img.shape[0]; mr = np.zeros(img.shape[:2], bool); mr[np.arange(H) % 4 == 2] = True
        ma = adaptive_mask(img.shape[:2], row_scores(prev, a.frac, seed=7), a.frac)
        sc = row_scores(prev, a.frac, seed=7); mb = blockwise_mask(img.shape[:2], sc)
        cur = np.mean(L.channels(img), 0); so = np.full(H, np.inf)       # ORACLE: scores from the current frame itself
        so[1:-1] = np.abs(cur[1:-1] - 0.5 * (cur[:-2] + cur[2:])).mean(1); mob = blockwise_mask(img.shape[:2], so)
        stem = Path(tname).stem
        for k, m in (("random", mo), ("regular", mr), ("adaptive", ma), ("adaptive_block", mb), ("oracle_block", mob)): sets[k].append((src, f"{stem}__{k}", img, m, k))
    for k, rows in sets.items(): write_set(Path(a.out) / k, rows)
    print(json.dumps(info)); print({k: len(v) for k, v in sets.items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="run12/plan25"); ap.add_argument("--frac", type=float, default=0.25)
    main(ap.parse_args())
