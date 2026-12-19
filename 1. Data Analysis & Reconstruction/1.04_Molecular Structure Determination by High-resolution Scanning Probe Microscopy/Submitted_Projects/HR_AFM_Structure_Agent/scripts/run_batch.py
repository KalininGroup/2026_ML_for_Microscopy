"""Run the structure agent over many images, under a budget, and build one results table.

    python scripts/run_batch.py data/raw/HRAFM-exp-images/PTCDA --per-folder 3 --dry-run
    python scripts/run_batch.py data/raw/HRAFM-exp-images/{PTCDA,H2Pc,TOAT_exp,TOAT-Cl-2Br} --per-folder 4
    python scripts/run_batch.py data/raw/HRAFM-exp-images/meteorite1 --per-folder 5 --hard

--dry-run asks the API only to COUNT tokens (no model call) and prints optimistic / expected /
worst-case cost per molecule and how many molecules fit in today's budget.
Known folders (references/known_molecules.csv) get a 'correct' column: top-1 and top-3 vs the true SMILES.
Output: results/batch/<timestamp>/results.csv + summary.txt
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from hrafm.io import list_images  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folders", nargs="+")
ap.add_argument("--per-folder", type=int, default=3, help="images per folder (evenly spaced)")
ap.add_argument("--hard", action="store_true")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--max-rounds", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=1200)
ap.add_argument("--out", default=None)
a = ap.parse_args()

from anthropic import Anthropic  # noqa: E402
from hrafm.cost_guard import Guard, scenarios, DAILY_CAP, MOLECULE_CAP  # noqa: E402
from hrafm.agent import run_frame  # noqa: E402
from hrafm.models import pick  # noqa: E402

guard = Guard(Anthropic(), dry_run=a.dry_run)
model = pick("hard" if a.hard else "default")


def canon(smi):
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi or "")
        return Chem.MolToSmiles(m) if m else None
    except Exception:
        return None


known = {}
kf = Path("references/known_molecules.csv")
if kf.exists():
    for r in csv.DictReader(kf.open()):
        if r.get("smiles"):
            known[r["folder"]] = canon(r["smiles"])

jobs = []
for f in a.folders:
    imgs = list_images(f)
    if not imgs:
        print("no images in", f); continue
    step = max(1, len(imgs) // a.per_folder)
    jobs += [(Path(f).name, p) for p in imgs[::step][: a.per_folder]]
print(f"{len(jobs)} images, model {model}, caps: ${MOLECULE_CAP}/molecule, ${DAILY_CAP}/day, "
      f"spent today ${guard.ledger.used_today():.2f}")

if a.dry_run:
    est = None
    for folder, img in jobs[:1]:
        run_frame(img, "results/dryrun", limit=1, hard=a.hard, guard=guard)
        est = getattr(guard, "last_estimate", None)
    if not est:
        sys.exit("could not estimate (check the API key and config/pricing.json)")
    sc = scenarios(est["input_tokens"], est["cacheable"], a.max_tokens, a.max_rounds, guard.rates(model))
    per = {k: min(v, MOLECULE_CAP) for k, v in sc.items()}
    left = DAILY_CAP - guard.ledger.used_today()
    print(f"\nfirst call: {est['input_tokens']} input tokens ({est['cacheable']} cacheable)")
    for k in ("optimistic", "expected", "worst"):
        print(f"  {k:10s} ${per[k]:.4f}/molecule  -> batch ${per[k] * len(jobs):.2f}")
    print(f"molecules that fit in today's remaining ${left:.2f}: {math.floor(left / per['expected'])} (expected)")
    sys.exit(0)

out = Path(a.out or f"results/batch/{time.strftime('%Y%m%d-%H%M%S')}")
out.mkdir(parents=True, exist_ok=True)
rows = []
for i, (folder, img) in enumerate(jobs, 1):
    res = run_frame(img, out / "runs", limit=1, hard=a.hard, guard=guard)
    ag = res[0]["agent"] if res else {}
    cost = ag.get("cost", {})
    cands = ag.get("candidates") or []
    top = [c.get("smiles") for c in cands]
    if ag.get("ranking"):  # simulation ranking wins over the model's own guess
        top = [r["smiles"] for r in ag["ranking"]] or top
    truth = known.get(folder)
    tops = [canon(s) for s in top]
    row = {"folder": folder, "image": img.name, "model": model,
           "top1": top[0] if top else "", "p_top1": (cands[0].get("p") if cands else None),
           "class": ag.get("class"), "correct_top1": (tops[:1] == [truth]) if truth else "",
           "correct_top3": (truth in tops[:3]) if truth else "",
           "stop_reason": cost.get("stop_reason"), "cost_usd": cost.get("spend_usd"),
           "rounds": cost.get("rounds"), "cache_hit_ratio": cost.get("cache_hit_ratio"),
           "warnings": "; ".join(cost.get("warnings", []))[:300]}
    rows.append(row)
    print(f"[{i}/{len(jobs)}] {folder}/{img.name}: {row['top1'][:40]} "
          f"correct={row['correct_top1']} ${row['cost_usd']} {row['stop_reason']}")
    if row["stop_reason"] == "daily_budget_reached":
        print("daily budget reached: stopping batch"); break

with (out / "results.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())) if rows else None
    if w:
        w.writeheader(); w.writerows(rows)
k = [r for r in rows if r["correct_top1"] != ""]
lines = [f"images: {len(rows)}  total cost: ${sum((r['cost_usd'] or 0) for r in rows):.3f}  "
         f"mean per image: ${sum((r['cost_usd'] or 0) for r in rows) / max(len(rows), 1):.4f}"]
if k:
    t1 = sum(bool(r["correct_top1"]) for r in k); t3 = sum(bool(r["correct_top3"]) for r in k)
    lines.append(f"known molecules: top-1 {t1}/{len(k)}, top-3 {t3}/{len(k)}")
(out / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n" + "\n".join(lines) + f"\n-> {out}")
