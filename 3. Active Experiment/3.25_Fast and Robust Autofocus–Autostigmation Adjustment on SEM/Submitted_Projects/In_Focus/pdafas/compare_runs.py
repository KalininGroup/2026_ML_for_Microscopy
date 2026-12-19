"""Compare two result folders run for run.

    python -m pdafas.compare_runs results_cv5 results_other [--methods pd_phys phys_hill] [--out FILE.md]

Both folders hold ``episodes/{method}_fold{k}.csv`` written by ``pdafas.run_eval``. Runs are
matched on (volume, start point), whatever fold file they are in, so the same script serves two
purposes:

  * a repeat of the same evaluation (same split): "identical" should equal "shared starts";
  * the same start points under a different split (for example leave-one-session-out against
    the random 5-fold split): the paired difference, with a bootstrap interval over volumes.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .summarize import boot_ratio

FIELDS = ("final_iz", "final_ix", "final_iy", "steps", "outcome", "success")


def load(folder):
    eps = defaultdict(dict)
    for f in sorted(glob.glob(str(Path(folder).expanduser() / "episodes" / "*_fold*.csv"))):
        method = Path(f).stem.rsplit("_fold", 1)[0]
        with open(f) as fh:
            for r in csv.DictReader(fh):
                eps[method][(r["volume_id"], int(r["start_iz"]), int(r["start_ix"]), int(r["start_iy"]))] = r
    return eps


def bands(folder, folds_json):
    """Refine band used for each held-out volume: fold membership from the split file, band from the fold's model."""
    out = {}
    for f in json.loads(Path(folds_json).expanduser().read_text())["folds"]:
        band = json.loads((Path(folder).expanduser() / "models" / f"fold{f['fold']}_band.json").read_text())["band"]
        out.update({v: tuple(band) for v in f["val"]})
    return out


def compare(a, b, exclude=()):
    keys = sorted(k for k in set(a) & set(b) if k[0] not in exclude)
    vols = sorted({k[0] for k in keys})
    sa, sb, ia, ib, n = Counter(), Counter(), Counter(), Counter(), Counter()
    same = 0
    for k in keys:
        same += all(a[k][f] == b[k][f] for f in FIELDS)
        sa[k[0]] += int(a[k]["success"])
        sb[k[0]] += int(b[k]["success"])
        ia[k[0]] += int(a[k]["steps"])
        ib[k[0]] += int(b[k]["steps"])
        n[k[0]] += 1
    A, B, IA, IB, N = (np.array([c[v] for v in vols], float) for c in (sa, sb, ia, ib, n))
    return {"shared": len(keys), "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a)), "identical": same,
            "volumes": len(vols), "success_a": A.sum() / N.sum(), "success_b": B.sum() / N.sum(),
            "ci_a": boot_ratio(A, N), "ci_b": boot_ratio(B, N),
            "diff": (B - A).sum() / N.sum(), "diff_ci": boot_ratio(B - A, N, seed=1),
            "images_a": IA.sum() / N.sum(), "images_b": IB.sum() / N.sum(),
            "b_higher": int((B / N > A / N).sum()), "a_higher": int((A / N > B / N).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--exclude", nargs="*", default=[], help="also report each method without these volumes")
    ap.add_argument("--folds", nargs=2, default=None, metavar=("A_FOLDS", "B_FOLDS"),
                    help="split files of A and B: also report each method on the volumes whose refine band is the same in both")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ea, eb = load(a.a), load(a.b)
    changed = []
    if a.folds:
        ba, bb = bands(a.a, a.folds[0]), bands(a.b, a.folds[1])
        changed = sorted(v for v in set(ba) | set(bb) if ba.get(v) != bb.get(v))
    methods = a.methods or sorted(set(ea) & set(eb))
    if not methods:
        raise SystemExit("no method has episode files in both folders")
    L = [f"A = {a.a}, B = {a.b}. Runs matched on (volume, start point); intervals are bootstrap over volumes.", "",
         "| method | shared runs | identical runs | A: success (95% CI) | B: success (95% CI) | B − A (points, 95% CI) | "
         "A: images | B: images | volumes where B / A is higher |", "|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        if m not in ea or m not in eb:
            raise SystemExit(f"{m}: missing in one of the folders")
        c = compare(ea[m], eb[m])
        if c["only_a"] or c["only_b"]:
            print(f"note: {m} has {c['only_a']} runs only in A and {c['only_b']} only in B")
        rows = [(m, c)] + ([(f"{m} without {', '.join(a.exclude)}", compare(ea[m], eb[m], set(a.exclude)))] if a.exclude else [])
        if a.folds:
            rows.append((f"{m}, volumes with the same refine band in A and B", compare(ea[m], eb[m], set(changed))))
        for m, c in rows:
          L.append(f"| {m} | {c['shared']} | {c['identical']} | {100 * c['success_a']:.1f}% ({100 * c['ci_a'][0]:.1f}-{100 * c['ci_a'][1]:.1f}) | "
                 f"{100 * c['success_b']:.1f}% ({100 * c['ci_b'][0]:.1f}-{100 * c['ci_b'][1]:.1f}) | "
                 f"{100 * c['diff']:+.1f} ({100 * c['diff_ci'][0]:+.1f} to {100 * c['diff_ci'][1]:+.1f}) | "
                 f"{c['images_a']:.1f} | {c['images_b']:.1f} | {c['b_higher']} / {c['a_higher']} of {c['volumes']} |")
    if a.folds:
        L += ["", f"Refine band differs between A and B in {len(changed)} volumes: {', '.join(changed)}."]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
