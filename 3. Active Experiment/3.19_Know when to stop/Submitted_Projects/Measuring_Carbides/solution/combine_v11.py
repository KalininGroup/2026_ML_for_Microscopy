"""v11: improve v4 arm B (V11_PLAN.md). CPU only, from saved runs.

Post-hoc. Candidates: v4 B, B-shift (new runs), B-BN16 (v8 runs, fraction_bn16), B-soft
(v10 runs, fraction_soft); selection by combine_v6's training-row loss. Secondary:
pool-Bshift (the v5 pool with B's runs replaced by B-shift's). Held-out labels only score.

  python combine_v11.py --out results_v11
  python combine_v11.py --out results_v11/replication --seeds 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import combine_v6 as C6
import combine_v8 as C8
import instruments_v4 as I

HERE = Path(__file__).resolve().parent
B_FAMILY = ("v4 B", "B-shift", "B-BN16", "B-soft")
SECONDARY = ("pool", "pool-Bshift")


def dirs_for(seeds):
    """Run folders per candidate component for seeds 0-4 (main) or 5-9 (replication)."""
    rep = seeds[0] >= 5
    B = HERE / ("results_v6/fresh_runs" if rep else "results_v4/instrument_runs")
    E = HERE / ("results_v6/fresh_runs" if rep else "results_v5/runs")
    five = range(5)
    return {
        "B": [B / f"inst_v4B_s{s}" for s in seeds],
        "B-shift": [HERE / f"results_v11/runs/v11bshift_s{s}" for s in seeds],
        "B-BN16": ([HERE / f"results_v8/runs/v8bn_B_s{s}" for s in seeds], "fraction_bn16"),
        "B-soft": ([HERE / f"results_v10/runs/v10soft_B_s{s}" for s in seeds], "fraction_soft"),
        "C": [HERE / f"results_v4/instrument_runs/inst_v4C_s{s}" for s in five],
        "D": [HERE / f"results_v5/runs/v5D_s{s}" for s in five],
        "E": [E / f"v5E_s{s}" for s in seeds],
        "F": [HERE / f"results_v5/runs/v5F_s{s}" for s in five],
    }


def build(seeds, tmp, dirs=None):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    d = dirs or dirs_for(seeds)
    for k, rs in d.items():  # the saved runs (reading copies hold only the tables)
        for r in (rs[0] if isinstance(rs, tuple) else rs):
            assert (r / "summary.json").exists(), r
    for k in ("B-BN16", "B-soft"):
        runs, col = d[k]
        d[k] = [C8.reading_dir(r, col, Path(tmp) / k) for r in runs]
    load = lambda ds: C6.load_set(ds, dwell, groups)
    other = d["C"] + d["D"] + d["E"] + d["F"]
    S = {"v4 B": load(d["B"]), "B-shift": load(d["B-shift"]), "B-BN16": load(d["B-BN16"]),
         "B-soft": load(d["B-soft"]), "O": load(other),
         "pool": load(d["B"] + other), "pool-Bshift": load(d["B-shift"] + other)}
    return S, groups, {k: [r.name for r in rs] for k, rs in d.items()}


def main(dirs=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=C6.seeds_arg, default=range(5))
    ap.add_argument("--replication", action="store_true", help="no selection (V11_PLAN.md)")
    a = ap.parse_args()
    names = list(B_FAMILY) + list(SECONDARY)
    with tempfile.TemporaryDirectory() as tmp:
        S, groups, used = build(a.seeds, tmp, dirs)
        res = dict(runs=used, lam=C6.LAM)
        if not a.replication:
            fam = list(B_FAMILY)
            cv = C6.training_cv(S, fam)
            best = min(fam, key=lambda n: (cv[n]["loss"], fam.index(n)))
            if best != "v4 B" and cv[best]["loss"] >= cv["v4 B"]["loss"] - C6.A_OVER_W:
                best = "v4 B"
            res.update(training_cv=cv, selected=best)
        rows = C6.heldout(S, names)
        res["heldout"] = C6.summarize_heldout(rows, names)
        res["fixed_mae"] = C6.fixed(S, names)
        res["instrument_test"] = C6.instruments(S, groups, names)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v11.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v11.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | "
             "Other microscopes, 10 / 7.5 / 5 pp | MAE BL / BL+SL / all four |", "|---|---:|---|---:|---|---|"]
    for n in names:
        h, it, fm = res["heldout"][n], res["instrument_test"][n], res["fixed_mae"][n]
        cvl = res.get("training_cv", {}).get(n, {}).get("loss", "–")
        lines.append(f"| {n} | {cvl} | " + ", ".join(f"{h[t]['accepted']} / {h[t]['wrong']}" for t in ("5", "7.5", "10"))
                     + f" | {h['10']['mean_cost_x']}× | "
                     + ", ".join(f"{it[t]['accepted']} / {it[t]['wrong_stops']}" for t in ("10", "7.5", "5"))
                     + " | " + " / ".join(f"{v:.1f}" for v in fm.values()) + " |")
    (a.out / "candidates_v11.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "instrument_wrong_stops_v11.csv", "w", newline="") as f:
        cols = ["rule", "tol", "sem", "voltage", "group", "decided_by", "views", "estimate", "ref",
                "error_pp", "f_B", "f_O", "f_P", "u_P"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(C6.WRONG)
    print("\n".join(lines))
    if not a.replication:
        print("selected:", res["selected"])
        print(json.dumps({n: {k: res["training_cv"][n][k] for k in ("loss", "accepted", "wrong")}
                          for n in res["training_cv"]}, indent=1))


if __name__ == "__main__":
    main()
