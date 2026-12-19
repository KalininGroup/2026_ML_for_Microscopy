"""R-group workflow for one molecule (the core of challenge 1.4).

Give a crop of ONE molecule and its core SMILES with R positions marked [*:1], [*:2], ...
The script enumerates side-group options, checks chemistry + MS formula range, simulates each
candidate at several tip heights with ppafm (one run per candidate) and ranks them with probabilities.

    python scripts/run_rgroups.py data/raw/HRAFM-exp-images/meteorite1/<file>.png \
        --core "[*:1]c1ccc2ccc3cccc4ccc1c2c34" --options H,CH3,OH,NH2 --max 8

Output: results/rgroups/<image>_ranking.csv (+ printed table). ~1 min per candidate on a laptop CPU.
Tip: crop the molecule first (or use --bbox x y w h) so the simulation and image cover the same area.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hrafm.io import load_image  # noqa: E402
from hrafm.analysis import preprocess  # noqa: E402
from hrafm.rank import R_GROUPS, enumerate_r_groups, ms_check, rank  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--core", required=True, help="SMILES with [*:1], [*:2] ... at R positions")
ap.add_argument("--options", default="H,CH3,OH,NH2", help=f"comma list from {list(R_GROUPS)}")
ap.add_argument("--max", type=int, default=8)
ap.add_argument("--bbox", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
ap.add_argument("--T", type=float, default=0.02, help="softmax temperature (calibrate on references)")
ap.add_argument("--out", default="results/rgroups")
a = ap.parse_args()

img = preprocess(load_image(a.image))
if a.bbox:
    x, y, w, h = a.bbox
    img = img[y: y + h, x: x + w]
opts = {k: R_GROUPS[k] for k in a.options.split(",")}
cands = enumerate_r_groups(a.core, opts, a.max)
print(f"{len(cands)} candidates")
labels = {s: l for l, s in cands}
ranked = rank(img, [s for _, s in cands], Path(a.out) / Path(a.image).stem, T=a.T)
rows = [{"R": labels.get(r["smiles"], ""), "p": r["p"], "ssim": r.get("ssim"),
         "best_height": r.get("best_height"), **ms_check(r["smiles"]), "smiles": r["smiles"],
         "note": r.get("reason", "")} for r in ranked]
df = pd.DataFrame(rows)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"{Path(a.image).stem}_ranking.csv", index=False)
print(df[["R", "p", "ssim", "best_height", "formula", "DBE", "in_ms_range"]].to_string(index=False))
