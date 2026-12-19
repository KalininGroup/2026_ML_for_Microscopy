"""Where does the controller end up when it fails?

    python -m pdafas.failures --results results_cv5 --out final

Every failed episode of a hill-climbing controller is put in one of six classes, using the
mid-band power (the band chosen for the episode's fold) of the setting it stopped on:

  higher neighbour   stopped one lattice step from the expert label, on a setting whose mid-band
                     power is at least as high as the label's (the label is not the maximum)
  higher elsewhere   stopped more than one step from the label, on a setting whose power is at
                     least as high as the label's (again the label is not the maximum)
  local maximum      stopped on a strict local maximum (no +-1 neighbour is higher) whose power is
                     lower than the label's
  margin             stopped outside the recorded lattice, in the simulator's synthesized margin
  left area          stepped beyond the margin, which ends the episode
  other              anything else

Writes failures.md with the totals and, for every volume below 60% success, where it stops most.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .model import load_table
from .physctrl import band_power

CLASSES = ["higher neighbour", "higher elsewhere", "local maximum", "margin", "left area", "other"]


def classify(row, S):
    if row["outcome"] == "left_area":
        return "left area"
    o = (int(row["final_iz"]), int(row["final_ix"]), int(row["final_iy"]))
    if o not in S:
        return "margin"
    if S[o] >= S[(0, 0, 0)]:
        return "higher neighbour" if sum(abs(v) for v in o) == 1 else "higher elsewhere"
    nb = []
    for a in range(3):
        for d in (1, -1):
            q = list(o)
            q[a] += d
            nb.append(S.get(tuple(q)))
    if all(v is None or v < S[o] for v in nb) and S[o] < S[(0, 0, 0)]:
        return "local maximum"
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder with episodes/, models/ and tables_v2/")
    ap.add_argument("--repo", default=None, help="unused; kept so older command lines still work")
    ap.add_argument("--method", default="pd_phys")
    ap.add_argument("--out", default="final")
    ap.add_argument("--name", default="failures.md")
    a = ap.parse_args(argv)
    res, out = Path(a.results).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    total, n_runs, per_vol, ends, succ = Counter(), 0, defaultdict(Counter), defaultdict(Counter), Counter()
    cache = {}
    for f in sorted(glob.glob(str(res / "episodes" / f"{a.method}_fold*.csv"))):
        fold = int(re.search(r"_fold(\d+)\.csv$", f).group(1))       # the band is the one chosen for this fold
        with open(f) as fh:
            for r in csv.DictReader(fh):
                v = r["volume_id"]
                n_runs += 1
                per_vol[v]["runs"] += 1
                if int(r["success"]):
                    succ[v] += 1
                    continue
                if v not in cache:
                    band = tuple(json.loads((res / "models" / f"fold{fold}_band.json").read_text())["band"])
                    lut, F, half = load_table(res / "tables_v2", v)
                    cache[v] = ({o: band_power(F[i], band) for o, i in lut.items()
                                 if all(abs(o[k]) <= half[k] for k in range(3))}, band)
                c = classify(r, cache[v][0])
                total[c] += 1
                per_vol[v][c] += 1
                if c != "left area":
                    ends[v][(int(r["final_iz"]), int(r["final_ix"]), int(r["final_iy"]))] += 1

    if not n_runs:
        raise SystemExit(f"no {a.method}_fold*.csv under {res / 'episodes'}")
    n_fail = sum(total.values())
    L = [f"{a.method}: {n_runs} runs, {n_fail} failures ({100 * n_fail / n_runs:.1f}%).", "",
         "| where the failed run ended | runs | share of failures |", "|---|---|---|"]
    for c in CLASSES:
        L.append(f"| {c} | {total[c]} | {100 * total[c] / max(n_fail, 1):.1f}% |")
    L += ["", "Volumes below 60% success:", "",
          "| volume | band | success | " + " | ".join(CLASSES) + " | most frequent end points (focus, stigX, stigY) |",
          "|---" * (len(CLASSES) + 4) + "|"]
    for v in sorted(per_vol, key=lambda v: succ[v] / per_vol[v]["runs"]):
        n = per_vol[v]["runs"]
        if succ[v] / n >= 0.6:
            continue
        band = cache[v][1]
        top = ", ".join(f"{o} x{c}" for o, c in ends[v].most_common(3))
        L.append(f"| {v} | [{band[0]},{band[1]}) | {100 * succ[v] / n:.0f}% | " +
                 " | ".join(str(per_vol[v][c]) for c in CLASSES) + f" | {top} |")
    (out / a.name).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
