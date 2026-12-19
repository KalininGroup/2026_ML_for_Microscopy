"""Oracle test of the PHYSICS step alone (no Claude, no API cost).

For each known molecule, offer the true structure plus decoys (the other known molecules and two PAHs)
and let ppafm + the matched comparison rank them against Zahl's crop. If the true structure ranks first,
the physics validation works and remaining errors come from the proposal step (Claude).

  python scripts/oracle_rank.py --per-folder 1
-> results/oracle/oracle.csv and a printed table
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
from hrafm.io import load_image  # noqa: E402
from hrafm.analysis import log_radii  # noqa: E402
from hrafm.rank import rank  # noqa: E402

PAHS = {"pyrene": "c1cc2ccc3cccc4ccc(c1)c2c34",
        "coronene": "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67"}

ap = argparse.ArgumentParser()
ap.add_argument("--cases", default="references/benchmark_cases.csv")
ap.add_argument("--scores", default="data/raw/HRAFM-exp-images/afm-scores.json")
ap.add_argument("--split", default="dev")
ap.add_argument("--per-folder", type=int, default=1)
a = ap.parse_args()

known = {r["folder"]: r["smiles"] for r in csv.DictReader(open("references/known_molecules.csv")) if r.get("smiles")}
dxmap = {Path(k).name: (v.get("dx"), v.get("verdict")) for k, v in json.loads(Path(a.scores).read_text()).items()}
rows, seen = [], {}
for r in csv.DictReader(open(a.cases)):
    if r["ref_kind"] != "exact" or not r["image"] or (a.split != "all" and r["split"] != a.split):
        continue
    dx, verdict = dxmap.get(Path(r["image"]).name, (None, None))
    if verdict not in ("good", None) or seen.get(r["folder"], 0) >= a.per_folder:
        continue
    seen[r["folder"]] = seen.get(r["folder"], 0) + 1
    img = load_image(r["image"]); img = (img - img.min()) / (np.ptp(img) + 1e-9)
    truth = known[r["folder"]]
    decoys = [s for f, s in known.items() if f != r["folder"]] + list(PAHS.values())
    ranked = rank(img.astype(np.float32), [truth] + decoys, Path("results/oracle") / r["case_id"],
                  allowed={"C", "H", "N", "O", "S", "Cl", "Br"}, exp_dx=dx, sim_filter=log_radii(r["image"]))
    order = [x["smiles"] for x in ranked]
    pos = order.index(truth) + 1 if truth in order else None
    top = ranked[0]
    rows.append({"case_id": r["case_id"], "truth_rank": pos, "n_candidates": len(order),
                 "truth_p": round(next((x.get("p", 0) for x in ranked if x["smiles"] == truth), 0), 3),
                 "truth_score": round(next((x.get("ssim", 0) or 0 for x in ranked if x["smiles"] == truth), 0), 3),
                 "winner": top["smiles"], "winner_score": round(top.get("ssim", 0) or 0, 3)})
    print(f"{r['case_id']:18s} true structure ranked {pos} of {len(order)}  "
          f"(score {rows[-1]['truth_score']} vs winner {rows[-1]['winner_score']})")
Path("results/oracle").mkdir(parents=True, exist_ok=True)
if rows:
    with open("results/oracle/oracle.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\ntrue structure ranked FIRST in {sum(r['truth_rank'] == 1 for r in rows)} of {len(rows)} cases "
          f"-> results/oracle/oracle.csv")
