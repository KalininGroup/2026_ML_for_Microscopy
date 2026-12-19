"""Exploratory (after the v5 results): is the all-arm pool's result robust to which arms
are pooled? Every 4-arm pool and the 5-arm pool, same decision layer and instrument test.

  python pool_robustness_v5.py --runs results_v5/runs results_v4/instrument_runs --out results_v5
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import combine_v5 as K
import decision_v4 as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True,
                    help="folders holding the run folders (B and C reruns: results_v4/instrument_runs)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    arms = "BCDEF"
    K.POOLS = {f"pool({','.join(c)})": "".join(c) for k in (4, 5) for c in combinations(arms, k)}
    C, groups = K.build(a.runs, list(arms))
    folds = sorted(C["B"]["test"])
    res = {}
    for name in K.POOLS:
        fixed, pol = K.evaluate(C[name], folds)
        s = K.summarize(fixed, pol, {})
        it = K.instruments(C[name], folds, groups)["crop"]
        res[name] = dict(bl_sl_mae=s["fixed"]["bse_low+se_low"]["mae"],
                         heldout={t: [s["stop"][t]["accepted"], s["stop"][t]["wrong"]] for t in s["stop"]},
                         instruments={t: [it[f"stop@{t}"]["accepted"], it[f"stop@{t}"]["wrong_stops"]]
                                      for t in ("10", "7.5", "5")})
        print(f"{name:18s} BL+SL {res[name]['bl_sl_mae']:5.2f} held-out {res[name]['heldout']} "
              f"instruments {res[name]['instruments']}")
    (a.out / "pool_robustness_v5.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
