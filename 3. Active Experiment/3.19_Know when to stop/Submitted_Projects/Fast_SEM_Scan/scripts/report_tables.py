"""Per-specimen results, wrong-stop rates, random-upgrade control and file IDs, from saved results.

Nothing is run or chosen here: every number is recomputed from the per-field rows of E4, D2, E9,
E11 and E12, and checked against the saved summaries where they exist.

    python scripts/report_tables.py                    # writes results/report_tables/
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path("results/report_tables")
TOL = 5.0
SPEC = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row(specimen, roi, accepted, error, cost, cost_low):
    return {"specimen": specimen, "roi": roi, "accepted": accepted in (True, "True"), "error": float(error),
            "slow": float(cost) > 5 * float(cost_low), "cost": float(cost), "low": float(cost_low)}


def e4(folder, policy, seed):
    rows = [row(r["specimen"], r["roi"], r["accepted"], r["error_pp"], r["cost_charged"], r["cost_bse_low"])
            for r in read_csv(Path(folder) / "policy_results.csv") if r["policy"] == policy and int(r["seed"]) == seed]
    s = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))["per_seed"][str(seed)][policy]
    t = stats(rows)
    for a, b in ((t["error_all"], s["mae_all_pp"]), (t["error_acc"], s["mae_accepted_pp"]),
                 (t["wrong"] / 12, s["wrong_stop_fraction_of_all"]), (t["acc"] / 12, s["coverage"])):
        if abs(a - b) > 1e-9:
            raise SystemExit(f"{folder} {policy} seed {seed}: {a} differs from summary.json {b}")
    return rows


def e9(run_start, seed):
    return [row(r["specimen"], r["roi"], r["accepted"], r["error_pp"], r["cost"], r["cost_bse_low"])
            for r in read_csv("results/e9_guard/guard_regions.csv")
            if r["run"].startswith(run_start) and r["arm"] == "bse_only" and r["level"] == "B100"
            and r["rule"] != "no guard" and int(r["seed"]) == seed]


def low_costs():
    return {r["roi"]: (r["specimen"], float(r["cost_bse_low"]), float(r["cost_charged"]))
            for r in read_csv("results/e4_bse_low_bse_high/policy_results.csv")
            if r["policy"] == "always_high" and r["seed"] == "0"}


def e11():
    cost = low_costs()
    by = {}
    for r in read_csv("results/e11_seed_spread_rule/main_fields.csv"):
        by.setdefault(r["roi"], {})[r["state"]] = r
    out = []
    for roi, d in by.items():
        spec, low, both = cost[roi]
        fast = d["bse_low"]
        if fast["accepted"] == "True":
            out.append(row(spec, roi, True, fast["error_pp"], low, low))
        else:
            slow = d["bse_low+bse_high"]
            out.append(row(spec, roi, slow["accepted"], slow["error_pp"], both, low))
    return out


def e12(tau="2.5"):
    return [row(r["specimen"], r["roi"], r["accepted"], r["error_pp"], r["cost_charged"], r["cost_fast"])
            for r in read_csv("results/e12_seed_agreement_rule/main_fields_rows.csv") if r["tau_pp"] == tau]


def stats(rows):
    """Counts, and errors averaged within a specimen and then over specimens (starter's summarize)."""
    spec = [s for s in SPEC if any(r["specimen"] == s for r in rows)]
    acc = [r for r in rows if r["accepted"]]
    wrong = [r for r in acc if r["error"] > TOL]

    def macro(sel):
        v = [np.mean([r["error"] for r in sel if r["specimen"] == s]) for s in spec
             if any(r["specimen"] == s for r in sel)]
        return float(np.mean(v)) if v else float("nan")

    return {"n": len(rows), "acc": len(acc), "wrong": len(wrong), "error_all": macro(rows), "error_acc": macro(acc),
            "slow": sum(r["slow"] for r in rows), "beam": sum(r["cost"] for r in rows) / sum(r["low"] for r in rows)}


def random_upgrades(rows, fast, fused):
    """Every way to give each specimen the same number of slow scans; every field is answered."""
    per = []
    for s in SPEC:
        rois = [r["roi"] for r in rows if r["specimen"] == s]
        n = sum(r["slow"] for r in rows if r["specimen"] == s)
        per.append([[fused[x] if x in pick else fast[x] for x in rois] for pick in itertools.combinations(rois, n)])
    err, wrong = [], []
    for combo in itertools.product(*per):
        err.append(float(np.mean([np.mean(c) for c in combo])))
        wrong.append(sum(e > TOL for c in combo for e in c))
    ours = stats(rows)["error_all"]
    return {"n": len(err), "mean": float(np.mean(err)), "min": min(err), "max": max(err),
            "wrong": float(np.mean(wrong)), "wrong_min": min(wrong), "wrong_max": max(wrong),
            "as_good": sum(e <= ours + 1e-9 for e in err)}


def errors(folder, policy, seed):
    return {r["roi"]: float(r["error_pp"]) for r in read_csv(Path(folder) / "policy_results.csv")
            if r["policy"] == policy and int(r["seed"]) == seed}


def main():
    bse, pre = "results/e4_bse_low_bse_high", "results/e4"
    d2 = {s: f"results/e4_seed{s}_bse_low_bse_high" for s in (1, 2)}
    runs = []
    for label, folder, policy in (("Always fast BSE", bse, "always_low"),
                                  ("Always fast + slow BSE, fused", bse, "always_high"),
                                  ("Primary: preregistered rule", pre, "ours@B100"),
                                  ("D1: BSE-only rule", bse, "ours@B100")):
        runs += [(label, s, e4(folder, policy, s)) for s in (0, 1, 2)]
    runs += [("D2: BSE-only rule, refitted per seed", s, e4(d2[s], "ours@B100", s)) for s in (1, 2)]
    runs += [("E9: D1/D2 + extrapolation guard", s, e9("primary" if s == 0 else f"D2  seed {s}", s)
              or e9(f"D2, seed {s}", s)) for s in (0, 1, 2)]
    runs += [("E11: three trainings, SD <= 1 pp", "all", e11()), ("E12: three trainings, range <= 2.5 pp", "all", e12())]
    for label, seed, rows in runs:
        if len(rows) != 12 or len({r["roi"] for r in rows}) != 12:
            raise SystemExit(f"{label} seed {seed}: {len(rows)} rows")

    OUT.mkdir(parents=True, exist_ok=True)
    flat = []
    L = ["# Per-specimen results, wrong-stop rates, random upgrades and file IDs", "",
         "Made by `scripts/report_tables.py` from the saved per-field rows; largest budget (B100). Counts are fields. "
         "\"Wrong accept\": accepted and more than 5 pp off. \"Error, all\" scores abstained fields with the estimate "
         "in hand. D2 seed 0 is D1 seed 0. D2, E9, E11 and E12 are post hoc.", "",
         "## All 12 fields", "",
         "| Policy | Seed | Accepted | Abstained | Wrong accepts, of all | Wrong accepts, of accepted | Error, all (pp) "
         "| Error, accepted (pp) | Slow scans | Beam (x fast) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for label, seed, rows in runs:
        t = stats(rows)
        L.append(f"| {label} | {seed} | {t['acc']}/12 | {12 - t['acc']}/12 | {t['wrong']}/12 ({t['wrong'] / 12:.0%}) "
                 f"| {t['wrong']}/{t['acc']} ({t['wrong'] / t['acc']:.0%}) | {t['error_all']:.2f} | {t['error_acc']:.2f} "
                 f"| {t['slow']}/12 | {t['beam']:.2f} |")
        flat.append(["all", label, seed, *t.values()])
    L += ["", "## Per specimen (held out)", "",
          "| Specimen | Policy | Seed | Accepted | Wrong accepts | Error, all (pp) | Error, accepted (pp) | Slow scans "
          "| Beam (x fast) |", "|---|---|---|---|---|---|---|---|---|"]
    for s in SPEC:
        for label, seed, rows in runs:
            t = stats([r for r in rows if r["specimen"] == s])
            acc = "n/a" if not t["acc"] else f"{t['error_acc']:.2f}"
            L.append(f"| {s} | {label} | {seed} | {t['acc']}/4 | {t['wrong']}/4 | {t['error_all']:.2f} | {acc} "
                     f"| {t['slow']}/4 | {t['beam']:.2f} |")
            flat.append([s, label, seed, *t.values()])

    L += ["", "## Random upgrades at the same beam", "",
          "Slow scans given to random fields, the same number per specimen as the rule, every field answered. All "
          "assignments are enumerated, so there is no sampling seed. E12 uses the means of three trainings.", "",
          "| Rule | Seed | Rule: error, all (pp) | Random: mean (best to worst) | Assignments | At least as good as the rule "
          "| Rule: wrong accepts | Random: wrong, mean (range) |", "|---|---|---|---|---|---|---|---|"]
    e12rows = [r for r in read_csv("results/e12_seed_agreement_rule/main_fields_rows.csv") if r["tau_pp"] == "2.5"]
    for label, seed, rows in runs:
        if label.startswith(("D1", "D2", "E9")):
            fast, fused = errors(bse, "always_low", seed), errors(bse, "always_high", seed)
        elif label.startswith("E12"):
            fast = {r["roi"]: abs(float(r["fast_estimate"]) - float(r["reference_fraction"])) * 100 for r in e12rows}
            fused = {r["roi"]: abs(np.mean([float(r[f"fused_fraction_seed{k}"]) for k in (0, 1, 2)])
                                   - float(r["reference_fraction"])) * 100 for r in e12rows}
        else:
            continue
        q, t = random_upgrades(rows, fast, fused), stats(rows)
        L.append(f"| {label} | {seed} | {t['error_all']:.2f} | {q['mean']:.2f} ({q['min']:.2f} to {q['max']:.2f}) "
                 f"| {q['n']} | {q['as_good']} of {q['n']} | {t['wrong']}/{t['acc']} | {q['wrong']:.2f} ({q['wrong_min']} to "
                 f"{q['wrong_max']}) of 12 |")
        if label.startswith("D1"):
            ref = json.loads((Path(bse) / "summary.json").read_text(encoding="utf-8"))["equal_cost_random"][str(seed)]
            ref = ref["B100"]["charged"]["exact"]["mae_all_pp"]
            if any(abs(q[k] - ref[k]) > 1e-9 for k in ("mean", "min", "max")):
                raise SystemExit(f"D1 seed {seed}: random arm differs from summary.json")

    sel = read_csv("data/selection.csv")
    views = ("bse_low", "bse_high", "se_low", "se_high")
    L += ["", "## File IDs: the 48 starter images (`data/selection.csv`)", "",
          "These are the only images any model was trained on. The fold named after a specimen trains on the 32 images of "
          "the other two specimens and is tested on its 16; the inner models train on the 16 images of one specimen.", "",
          "| Specimen | Field | " + " | ".join(views) + " |", "|---|---|---|---|---|---|"]
    for roi in sorted({r["roi"] for r in sel}):
        ids = {r["view"]: r["file_id"] for r in sel if r["roi"] == roi}
        L.append(f"| {next(r['specimen'] for r in sel if r['roi'] == roi)} | {roi} | " + " | ".join(ids[v] for v in views)
                 + " |")
    other = [r for r in read_csv("results/other_sem/downloads.csv") if r["kind"] == "image"]
    starter = {r["file_id"] for r in sel}
    if len(sel) != 48 or len(starter) != 48 or starter & {r["file_id"] for r in other}:
        raise SystemExit("file-ID check failed")
    L += ["", f"## File IDs: the {len(other)} other-microscope test images (never trained on)", "",
          "Full list with hashes: `results/other_sem/downloads.csv`. No ID is shared with the 48 above.", "",
          "| SEM | Images | File IDs |", "|---|---|---|"]
    for sem in sorted({r["sem"] for r in other}):
        ids = sorted(int(r["file_id"]) for r in other if r["sem"] == sem)
        L.append(f"| {sem} | {len(ids)} | {', '.join(map(str, ids))} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["specimen", "policy", "seed", "n", "accepted", "wrong_accepts", "error_all_pp", "error_accepted_pp",
                    "slow_scans", "raw_beam"])
        w.writerows(flat)
    print("\n".join(L))


if __name__ == "__main__":
    main()
