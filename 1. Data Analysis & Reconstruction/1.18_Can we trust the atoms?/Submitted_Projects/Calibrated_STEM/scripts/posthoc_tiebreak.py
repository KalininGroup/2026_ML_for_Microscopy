"""POST-HOC (post-freeze) change: break ties in the image confidence by predicted precision.

The frozen image confidence is an isotonic map of the expected F1. Isotonic regression is a step
function, so about half of all synthetic images share the top value (0.999964) and the official
selective curve then orders them by file order. This script writes ``<method>-tb`` predictions in
which

    image_confidence = clip(iso(E[F1]) - 1e-4 * mean(sigma_px), 0, 1)

i.e. among images predicted equally reliable for *detection*, those with a smaller predicted
positional uncertainty (calibrated Cramér-Rao sigma, already part of the frozen output) rank first.
The shift is <= 5e-4, so it only reorders images inside an isotonic plateau. Column positions,
column confidences and sigmas are unchanged, so full-coverage metrics are identical.

The rule and the 1e-4 scale were chosen on the ladder *validation* split only
(``scratch/ties_val.py``); it is declared as a post-hoc change with before/after numbers.
"""

import argparse
import csv
import shutil
from collections import defaultdict

from trustatoms.data import ROOT

EPS = 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", default="fused,heatmap,fstar")
    args = ap.parse_args()
    pdir = ROOT / "outputs" / "predictions" / f"{args.dataset}-{args.split}"
    for m in args.methods.split(","):
        ex = list(csv.DictReader(open(pdir / f"{m}.extras.csv", newline="")))
        sig = defaultdict(list)
        for r in ex:
            sig[r["image_id"]].append(float(r["sigma_px"]))
        new = {}
        for path in (pdir / f"{m}.csv", pdir / f"{m}.extras.csv"):
            with open(path, newline="") as f:
                rd = csv.DictReader(f)
                fields, rows = rd.fieldnames, list(rd)
            for r in rows:
                s = sig.get(r["image_id"])
                if s:
                    v = float(r["image_confidence"]) - EPS * (sum(s) / len(s))
                    r["image_confidence"] = f"{min(max(v, 0.0), 1.0):.7f}"
                    new[r["image_id"]] = r["image_confidence"]
            out = path.with_name(path.name.replace(m, f"{m}-tb", 1))
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
        er = pdir / f"{m}.erased.csv"
        if er.exists():
            shutil.copy(er, pdir / f"{m}-tb.erased.csv")
        print(m, "->", f"{m}-tb", len(new), "images re-ranked")


if __name__ == "__main__":
    main()
