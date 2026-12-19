"""E9: the stop rule with an extrapolation guard (post hoc, found after the D2 replication).

Choices fixed before this was run: logs/e9_choices_before_run.md.

Guard: a field is accepted at a stage only if the predicted error is at most the tolerance and no
feature of the fold's chosen risk model is flagged `extrapolated_<feature>` in heldout.csv (the
field's value lies outside the range of that feature over the fold's 8 calibration fields). A
blocked field is treated like a rejected one: next view if the budget level allows, else abstain.

Nothing is refitted and no model is run. The script reads heldout.csv (E3) and policy_results.csv
(E4, for region order and view costs), replays the stop rule, checks that without the guard it
reproduces every `ours@` row of policy_results.csv, and then replays it with the guard.

    python scripts/e9_extrapolation_guard.py            # writes results/e9_guard/
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
from collections import defaultdict
from pathlib import Path

TOLERANCE_PP = 5.0
HIGH_CAP = {"B0": 0, "B1": 0, "B25": 1, "B50": 2, "B100": 4}
ARMS = {
    "preregistered": ["bse_low", "se_low", "bse_high"],
    "bse_only": ["bse_low", "bse_high"],
}
RUNS = [  # label, E3 folder, E4 folder per arm
    ("primary (risk models of inner seed 0)", "results/e3",
     {"preregistered": "results/e4", "bse_only": "results/e4_bse_low_bse_high"}),
    ("D2, seed 1 (risk models of inner seed 1)", "results/e3_seed1",
     {"preregistered": "results/e4_seed1", "bse_only": "results/e4_seed1_bse_low_bse_high"}),
    ("D2, seed 2 (risk models of inner seed 2)", "results/e3_seed2",
     {"preregistered": "results/e4_seed2", "bse_only": "results/e4_seed2_bse_low_bse_high"}),
]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blocked_features(row):
    """Features of the chosen model flagged as outside the calibration range."""
    return [f for f in row["chosen_model"].split("+") if row.get(f"extrapolated_{f}") == "True"]


def replay(heldout, order, costs, arm, seed, level, guard):
    """Stop rule for one seed, arm and budget level. Returns one dict per region."""
    out = []
    for fold, rois in order.items():
        used_high = 0
        for roi in rois:
            k = 1
            while True:
                row = heldout[(seed, roi, "+".join(arm[:k]))]
                predicted = float(row["predicted_error_chosen_pp"])
                blocked = blocked_features(row) if guard else []
                if predicted <= TOLERANCE_PP and not blocked:
                    accepted = True
                    break
                nxt = arm[k] if k < len(arm) else None
                if nxt is None or level == "B0":
                    accepted = False
                    break
                if nxt.endswith("_high"):
                    if used_high >= HIGH_CAP[level]:
                        accepted = False
                        break
                    used_high += 1
                k += 1
            views = arm[:k]
            out.append({
                "seed": seed, "fold": fold, "specimen": row["held_out_specimen"], "roi": roi,
                "final_state": "+".join(views), "accepted": accepted,
                "predicted_error_pp": predicted, "blocked_by": "+".join(blocked),
                "error_pp": float(row["error_pp"]), "signed_error_pp": float(row["signed_error_pp"]),
                "n_high": sum(v.endswith("_high") for v in views),
                "cost": sum(costs[roi][v] for v in views), "cost_bse_low": costs[roi]["bse_low"],
            })
    return out


def specimen_mean(rows):
    """Mean of the absolute error within a specimen, then over specimens (starter summarize())."""
    by = defaultdict(list)
    for r in rows:
        by[r["specimen"]].append(r["error_pp"])
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else float("nan")


def metrics(rows):
    acc = [r for r in rows if r["accepted"]]
    return {
        "n": len(rows),
        "wrong_accepts": sum(r["error_pp"] > TOLERANCE_PP for r in acc),
        "coverage": len(acc) / len(rows),
        "forced_error_pp": specimen_mean(rows),
        "accepted_error_pp": specimen_mean(acc),
        "slow_scans": sum(r["n_high"] for r in rows),
        "beam_ratio": sum(r["cost"] for r in rows) / sum(r["cost_bse_low"] for r in rows),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/e9_guard")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    summary_rows, region_rows, inputs, checked = [], [], [], 0
    for label, e3, e4 in RUNS:
        held = read_csv(Path(e3) / "heldout.csv")
        heldout = {(int(r["seed"]), r["roi"], r["state"]): r for r in held}
        seeds = sorted({int(r["seed"]) for r in held})
        inputs.append((str(Path(e3) / "heldout.csv"), sha256(Path(e3) / "heldout.csv")))
        for arm_name, arm in ARMS.items():
            pol = read_csv(Path(e4[arm_name]) / "policy_results.csv")
            inputs.append((str(Path(e4[arm_name]) / "policy_results.csv"),
                           sha256(Path(e4[arm_name]) / "policy_results.csv")))
            first = [r for r in pol if r["policy"] == "ours@B0" and int(r["seed"]) == seeds[0]]
            order = defaultdict(list)
            for r in sorted(first, key=lambda r: (r["fold"], int(r["position"]))):
                order[r["fold"]].append(r["roi"])
            costs = {}
            for r in pol:
                c = costs.setdefault(r["roi"], {"bse_low": float(r["cost_bse_low"])})
                extra = float(r["cost_charged"]) - float(r["cost_bse_low"])
                if r["policy"] == "always_high":
                    c["bse_high"] = extra
                elif r["policy"] == "always_bse_se_low":
                    c["se_low"] = extra
            for seed in seeds:
                for level in HIGH_CAP:
                    plain = replay(heldout, order, costs, arm, seed, level, guard=False)
                    ref = {r["roi"]: r for r in pol
                           if r["policy"] == f"ours@{level}" and int(r["seed"]) == seed}
                    for r in plain:  # the unguarded replay must equal the E4 files
                        q = ref[r["roi"]]
                        same = (q["final_state"] == r["final_state"]
                                and (q["accepted"] == "True") == r["accepted"]
                                and abs(float(q["cost_charged"]) - r["cost"]) < 1e-6
                                and abs(float(q["error_pp"]) - r["error_pp"]) < 1e-9)
                        if not same:
                            raise SystemExit(f"replay without the guard differs from {e4[arm_name]}: "
                                             f"seed {seed} {level} {r['roi']}: {r} against {q}")
                        checked += 1
                    guarded = replay(heldout, order, costs, arm, seed, level, guard=True)
                    for name, rows in (("no guard", plain), ("guard", guarded)):
                        summary_rows.append({"run": label, "arm": arm_name, "seed": seed, "level": level,
                                             "rule": name, **metrics(rows)})
                        for r in rows:
                            region_rows.append({"run": label, "arm": arm_name, "level": level,
                                                "rule": name, **r})

    fields = ["run", "arm", "seed", "level", "rule", "n", "wrong_accepts", "coverage", "forced_error_pp",
              "accepted_error_pp", "slow_scans", "beam_ratio"]
    with open(out / "guard_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)
    rfields = ["run", "arm", "level", "rule", "seed", "fold", "specimen", "roi", "final_state", "accepted",
               "predicted_error_pp", "blocked_by", "error_pp", "signed_error_pp", "n_high", "cost",
               "cost_bse_low"]
    with open(out / "guard_regions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rfields)
        w.writeheader()
        w.writerows(region_rows)

    now = dt.datetime.now().astimezone()
    md = ["# E9: stop rule with an extrapolation guard (post hoc, found after D2)", "",
          "Guard: accept only if the predicted error is at most 5 pp and no feature of the chosen risk "
          "model lies outside the range seen on the fold's 8 calibration fields; a blocked field is treated "
          "like a rejected one. Nothing is refitted. The guard was designed after the D2 wrong accepts had "
          "been seen to be extrapolations, so the wrong accepts it removes in the BSE-only order are not "
          "evidence; its cost in coverage and beam is the new information. Choices fixed before the "
          "computation: `logs/e9_choices_before_run.md`.", "",
          f"Check: without the guard the replay equals all {checked} `ours@` rows of the E4 "
          "`policy_results.csv` files (final state, accepted, cost, error).", "",
          "Error = forced-answer error over all 12 fields (pp), mean within specimen then over specimens. "
          "Beam = sum of the cost of the views taken / sum of the cost of the 12 fast BSE images.", ""]
    for arm_name in ARMS:
        md += [f"## Order: {' -> '.join(ARMS[arm_name])} -> abstain", "",
               "| Run | Seed | Budget | Rule | Wrong accepts | Coverage | Error (pp) | Accepted only (pp) | "
               "Slow scans | Beam (x fast scan) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in summary_rows:
            if r["arm"] == arm_name and r["level"] in ("B0", "B100"):
                md.append(f"| {r['run']} | {r['seed']} | {r['level']} | {r['rule']} | {r['wrong_accepts']} | "
                          f"{r['coverage']:.2f} | {r['forced_error_pp']:.2f} | {r['accepted_error_pp']:.2f} | "
                          f"{r['slow_scans']} | {r['beam_ratio']:.2f} |")
        md.append("")
        md.append("Wrong accepts that remain with the guard (B100):")
        left = [r for r in region_rows if r["arm"] == arm_name and r["level"] == "B100" and r["rule"] == "guard"
                and r["accepted"] and r["error_pp"] > TOLERANCE_PP]
        md += [f"- {r['run']}, seed {r['seed']}: {r['roi']} at {r['final_state']}, "
               f"{r['signed_error_pp']:+.2f} pp, predicted {r['predicted_error_pp']:.2f} pp" for r in left] or ["- none"]
        md.append("")
        md.append("Fields within 5 pp that the guard abstained on at B100 (accepted without the guard):")
        plain_acc = {(r["run"], r["seed"], r["roi"]) for r in region_rows if r["arm"] == arm_name
                     and r["level"] == "B100" and r["rule"] == "no guard" and r["accepted"]}
        lost = [r for r in region_rows if r["arm"] == arm_name and r["level"] == "B100" and r["rule"] == "guard"
                and not r["accepted"] and r["error_pp"] <= TOLERANCE_PP
                and (r["run"], r["seed"], r["roi"]) in plain_acc]
        md += [f"- {r['run']}, seed {r['seed']}: {r['roi']} at {r['final_state']}, "
               f"{r['signed_error_pp']:+.2f} pp, blocked by {r['blocked_by']}" for r in lost] or ["- none"]
        md.append("")
    md += ["---", "Inputs (sha256): " + "; ".join(f"{p} {h}" for p, h in dict(inputs).items()) + ".",
           f"Written {now.isoformat(timespec='seconds')} by scripts/e9_extrapolation_guard.py."]
    (out / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"unguarded replay equals the E4 files on {checked} rows; wrote {out / 'table.md'}, "
          f"{out / 'guard_results.csv'}, {out / 'guard_regions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
