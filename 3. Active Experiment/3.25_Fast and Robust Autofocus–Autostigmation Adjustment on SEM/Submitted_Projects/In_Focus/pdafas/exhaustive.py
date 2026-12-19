"""Every-start comparison: our controllers against the retrained PPO's own exhaustive evaluation.

    python -m pdafas.exhaustive --ours results_exh --ppo-runs ~/SEM-FASTGym/outputs/runs/cv5_plain47_64_64_32 \
        --data ~/SEM-FASTGym/data/sem_fastgym_v1 --out final

``--ours`` holds episodes written by ``run_eval --starts 0`` (every recorded start point of every
held-out volume). ``--ppo-runs`` is the output of the SEM-FASTGym repository's ``scripts/run_cv5.py``:
one ``seed*/..._fold*/eval_val_final.csv`` per seed and fold, the repository's own deterministic,
exhaustive held-out evaluation.

PPO success is reported two ways:
  strict     the repository's rule: an episode that reaches the step cap without a STOP action is
             "truncated", a failure, wherever it ends. Every headline number uses this.
  on-optimum additionally counts the truncated episodes whose last position is the optimum. This
             is close to, but not the same as, what our simulator adapter does in the 64-start
             table: the adapter stops after 49 moves (50 images including the start image), the
             repository's environment after 50 moves, so the two can end on different settings.
Our controllers always stop by themselves, so the distinction does not arise for them.

Image counts follow the simulator's convention (the start image is image 1). The repository's
step count equals it for episodes that end with STOP; for episodes that leave the lattice it is
one lower, so 1 is added to those. Episodes truncated at the repository's cap of 50 moves are
counted as 50, the simulator's image budget (they acquired 51 images including the start).

Confidence intervals: bootstrap over volumes, 20,000 resamples, fixed seed.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .summarize import BUDGETS, boot_ratio, budget_figure, per_volume_figure

OURS = {"pd_phys": "Jump + mid-band refine (ours)", "phys_hill": "Mid-band hill climb, no classifier (ours)"}


def load_ours(d):
    eps = defaultdict(dict)
    for f in sorted(glob.glob(str(Path(d).expanduser() / "episodes" / "*_fold*.csv"))):
        method = Path(f).stem.rsplit("_fold", 1)[0]
        with open(f) as fh:
            for r in csv.DictReader(fh):
                key = (r["volume_id"], int(r["start_iz"]), int(r["start_ix"]), int(r["start_iy"]))
                eps[method][key] = {"ok": int(r["success"]), "steps": int(r["steps"]), "outcome": r["outcome"]}
    return eps


def load_ppo(runs, data):
    """{seed: {start key: episode}} from the repository's eval_val_final.csv files."""
    step = {}
    with open(Path(data).expanduser() / "volumes.csv") as fh:
        for r in csv.DictReader(fh):
            step[r["volume_id"]] = (float(r["step_dz_dac"]), float(r["step_dsx_dac"]), float(r["step_dsy_dac"]))
    seeds = defaultdict(dict)
    for f in sorted(glob.glob(str(Path(runs).expanduser() / "seed*" / "*_fold*" / "eval_val_final.csv"))):
        seed = int(re.fullmatch(r"seed(\d+)", Path(f).parts[-3]).group(1))
        with open(f) as fh:
            for r in csv.DictReader(fh):
                sz, sx, sy = step[r["grid_id"]]
                key = (r["grid_id"], round(int(r["start_z"]) / sz), round(int(r["start_x"]) / sx), round(int(r["start_y"]) / sy))
                strict = int(r["outcome"] == "success")
                lenient = int(strict or (r["outcome"] == "truncated" and int(r["final_distance"]) == 0))
                steps = int(r["steps"]) + (r["outcome"] == "left_area")      # count the start image, as the simulator does
                seeds[seed][key] = {"ok": strict, "ok_lenient": lenient, "steps": steps, "outcome": r["outcome"],
                                    "final_distance": int(r["final_distance"])}
    return dict(seeds)


def seed_mean(ppo):
    """One pseudo-episode per start point: success and images averaged over the seeds."""
    seeds = sorted(ppo)
    keys = set(ppo[seeds[0]]).intersection(*[set(ppo[s]) for s in seeds])
    return {k: {"ok": float(np.mean([ppo[s][k]["ok"] for s in seeds])),
                "ok_lenient": float(np.mean([ppo[s][k]["ok_lenient"] for s in seeds])),
                "steps": float(np.mean([ppo[s][k]["steps"] for s in seeds])), "outcome": "mean of seeds"} for k in sorted(keys)}


def describe(eps, field="ok"):
    by = defaultdict(list)
    for k, e in eps.items():
        by[k[0]].append(e[field])
    vols = sorted(by)                           # fixed order: the interval does not depend on file order
    per_vol = np.array([np.mean(by[v]) for v in vols])
    ci = boot_ratio([np.sum(by[v]) for v in vols], [len(by[v]) for v in vols])
    return {"n": len(eps), "n_volumes": len(by), "success": float(np.mean([e[field] for e in eps.values()])),
            "success_ci95": ci, "macro_success": float(per_vol.mean()),
            "images": float(np.mean([e["steps"] for e in eps.values()])),
            "outcomes": dict(Counter(e["outcome"] for e in eps.values()))}


def paired(a, b_list, field_b="ok"):
    """Ours minus PPO (mean over the given seeds) on shared start points, bootstrap over volumes."""
    keys = sorted(set(a).intersection(*[set(b) for b in b_list]))
    vols = sorted({k[0] for k in keys})
    ds, di, n = Counter(), Counter(), Counter()
    for k in keys:
        ds[k[0]] += a[k]["ok"] - np.mean([b[k][field_b] for b in b_list])
        di[k[0]] += a[k]["steps"] - np.mean([b[k]["steps"] for b in b_list])
        n[k[0]] += 1
    ds, di, n = (np.array([c[v] for v in vols], float) for c in (ds, di, n))
    ia = np.mean([a[k]["steps"] for k in keys])
    ib = np.mean([np.mean([b[k]["steps"] for b in b_list]) for k in keys])
    return {"n_shared_starts": len(keys), "success_diff": float(ds.sum() / n.sum()),
            "success_diff_ci95": boot_ratio(ds, n, seed=1), "images_diff": float(di.sum() / n.sum()),
            "images_diff_ci95": boot_ratio(di, n, seed=2), "images_relative": float(ia / ib - 1)}


def budget_rows(a, b_list):
    """Success within an image budget on shared starts: ours, PPO (mean of seeds), paired difference.
    A run counts only if it stopped on the optimum having used at most that many images."""
    keys = sorted(set(a).intersection(*[set(b) for b in b_list]))
    vols = sorted({k[0] for k in keys})
    rows = {}
    for bud in BUDGETS:
        sa, sb, n = Counter(), Counter(), Counter()
        for k in keys:
            sa[k[0]] += int(a[k]["ok"] and a[k]["steps"] <= bud)
            sb[k[0]] += np.mean([int(b[k]["ok"] and b[k]["steps"] <= bud) for b in b_list])
            n[k[0]] += 1
        A, B, N = (np.array([c[v] for v in vols], float) for c in (sa, sb, n))
        rows[bud] = {"ours": float(A.sum() / N.sum()), "ppo": float(B.sum() / N.sum()),
                     "diff": float((A - B).sum() / N.sum()), "diff_ci95": boot_ratio(A - B, N, seed=1)}
    return rows


MAG_BINS = (("not recorded", None, None), ("3,500-5,000x", 3000, 6000), ("10,000x", 9000, 11000),
            ("15,000-20,000x", 14000, 21000), ("25,000-40,000x", 24000, 41000))


def magnification_rows(a, b_list, data):
    """Success by nominal magnification of the volume (from volumes.csv), ours and PPO (mean of seeds)."""
    mag = {}
    with open(Path(data).expanduser() / "volumes.csv") as fh:
        for r in csv.DictReader(fh):
            mag[r["volume_id"]] = float(r["magnification_x"]) if r["magnification_x"] else None
    keys = sorted(set(a).intersection(*[set(b) for b in b_list]))
    rows = []
    for label, lo, hi in MAG_BINS:
        ks = [k for k in keys if (mag[k[0]] is None if lo is None else (mag[k[0]] is not None and lo <= mag[k[0]] <= hi))]
        if ks:
            rows.append({"magnification": label, "volumes": len({k[0] for k in ks}), "starts": len(ks),
                         "ours": float(np.mean([a[k]["ok"] for k in ks])),
                         "ppo": float(np.mean([np.mean([b[k]["ok"] for b in b_list]) for k in ks])),
                         "ours_images": float(np.mean([a[k]["steps"] for k in ks])),
                         "ppo_images": float(np.mean([np.mean([b[k]["steps"] for b in b_list]) for k in ks]))})
    return rows


def budget_curve(eps_list):
    """Per-budget success with a volume-bootstrap interval; several seeds are averaged per start."""
    keys = sorted(set(eps_list[0]).intersection(*[set(e) for e in eps_list]))
    vols = sorted({k[0] for k in keys})
    out = {}
    for bud in BUDGETS:
        num, den = Counter(), Counter()
        for k in keys:
            num[k[0]] += np.mean([int(e[k]["ok"] and e[k]["steps"] <= bud) for e in eps_list])
            den[k[0]] += 1
        N, D = (np.array([c[v] for v in vols], float) for c in (num, den))
        out[bud] = {"success": float(N.sum() / D.sum()), "ci95": boot_ratio(N, D)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ppo-runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="final")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ours, ppo = load_ours(a.ours), load_ppo(a.ppo_runs, a.data)
    seeds = sorted(ppo)
    if not seeds:
        raise SystemExit(f"no seed*/*_fold*/eval_val_final.csv under {a.ppo_runs}")
    if "pd_phys" not in ours:
        raise SystemExit(f"no pd_phys_fold*.csv under {a.ours}/episodes")
    res = {"ours": {m: describe(ours[m]) for m in OURS if m in ours},
           "ppo": {s: {"strict": describe(ppo[s], "ok"), "lenient": describe(ppo[s], "ok_lenient")} for s in seeds}}

    L = ["| method | start points | exact success (95% CI over volumes) | mean of per-volume success | images per run |",
         "|---|---|---|---|---|"]
    for m, label in OURS.items():
        if m in ours:
            t = res["ours"][m]
            L.append(f"| {label} | {t['n']} | {100 * t['success']:.1f}% ({100 * t['success_ci95'][0]:.1f}-{100 * t['success_ci95'][1]:.1f}) | "
                     f"{100 * t['macro_success']:.1f}% | {t['images']:.1f} |")
    for s in seeds:
        t, tl = res["ppo"][s]["strict"], res["ppo"][s]["lenient"]
        L.append(f"| PPO retrained per fold, seed {s} | {t['n']} | {100 * t['success']:.1f}% ({100 * t['success_ci95'][0]:.1f}-{100 * t['success_ci95'][1]:.1f}); "
                 f"{100 * tl['success']:.1f}% if runs truncated on the optimum are counted | {100 * t['macro_success']:.1f}% | {t['images']:.1f} |")
    ppo_mean = seed_mean(ppo)
    if len(seeds) > 1:
        t, tl = describe(ppo_mean, "ok"), describe(ppo_mean, "ok_lenient")
        res["ppo"]["mean_of_seeds"] = {"strict": t, "lenient": tl}
        st = [res["ppo"][s]["strict"]["success"] for s in seeds]
        im = [res["ppo"][s]["strict"]["images"] for s in seeds]
        L.append(f"| PPO retrained per fold, mean of {len(seeds)} seeds | {t['n']} | {100 * t['success']:.1f}% ({100 * t['success_ci95'][0]:.1f}-{100 * t['success_ci95'][1]:.1f}); "
                 f"single seeds {100 * min(st):.1f}% to {100 * max(st):.1f}%; {100 * tl['success']:.1f}% if runs truncated on the optimum are counted | "
                 f"{100 * t['macro_success']:.1f}% | {t['images']:.1f} (single seeds {min(im):.1f} to {max(im):.1f}) |")

    res["paired"] = {}
    if "pd_phys" in ours and seeds:
        L += ["", f"Ours (jump + mid-band refine) minus PPO, paired over shared start points (PPO = mean of seeds {seeds}):", "",
              "| PPO success counted as | starts | success diff (points, 95% CI) | images diff per run (95% CI) | relative images |", "|---|---|---|---|---|"]
        for rule, field in (("STOP on the optimum (repository's rule)", "ok"), ("the same, plus runs truncated on the optimum", "ok_lenient")):
            p = paired(ours["pd_phys"], [ppo[s] for s in seeds], field)
            res["paired"][field] = p
            L.append(f"| {rule} | {p['n_shared_starts']} | {100 * p['success_diff']:+.1f} ({100 * p['success_diff_ci95'][0]:+.1f} to {100 * p['success_diff_ci95'][1]:+.1f}) | "
                     f"{p['images_diff']:+.2f} ({p['images_diff_ci95'][0]:+.2f} to {p['images_diff_ci95'][1]:+.2f}) | {100 * p['images_relative']:+.1f}% |")
        bud = budget_rows(ours["pd_phys"], [ppo[s] for s in seeds])
        res["within_budget"] = bud
        L += ["", "Exact success within an image budget, every start point (a run counts only if it stopped on the "
              "optimum having used at most that many images; PPO = mean of seeds, repository's stop rule):", "",
              "| | " + " | ".join(str(b) for b in BUDGETS) + " |", "|---" * (len(BUDGETS) + 1) + "|",
              "| ours | " + " | ".join(f"{100 * bud[b]['ours']:.1f}%" for b in BUDGETS) + " |",
              "| PPO retrained | " + " | ".join(f"{100 * bud[b]['ppo']:.1f}%" for b in BUDGETS) + " |",
              "| difference (points) | " + " | ".join(
                  f"{100 * bud[b]['diff']:+.1f} ({100 * bud[b]['diff_ci95'][0]:+.1f} to {100 * bud[b]['diff_ci95'][1]:+.1f})"
                  for b in BUDGETS) + " |"]
        budget_figure({"pd_phys": budget_curve([ours["pd_phys"]]), "rl_cv": budget_curve([ppo[s] for s in seeds])},
                      out / "budget.png", title=f"Success under a tighter image budget (held-out volumes, all {len(ours['pd_phys']):,} starts)")
        seed0 = ppo_mean
        who = f"seed {seeds[0]}" if len(seeds) == 1 else f"mean of {len(seeds)} seeds"
        per_volume_figure({k: {"success": e["ok"]} for k, e in ours["pd_phys"].items()},
                          {k: {"success": e["ok"]} for k, e in seed0.items()}, out / "per_volume.png",
                          label_b=f"PPO retrained per fold ({who})")
        va, vb = defaultdict(list), defaultdict(list)
        for k in sorted(set(ours["pd_phys"]) & set(seed0)):
            va[k[0]].append(ours["pd_phys"][k]["ok"])
            vb[k[0]].append(seed0[k]["ok"])
        A = np.array([np.mean(va[v]) for v in sorted(va)])
        B = np.array([np.mean(vb[v]) for v in sorted(va)])
        res["per_volume"] = {"ours_at_100": int((A == 1).sum()), "ours_at_or_below_25": int((A <= 0.25).sum()),
                             "ppo_at_100": int((B == 1).sum()), "ppo_at_or_below_25": int((B <= 0.25).sum()),
                             "ours_below_60": int((A < 0.6).sum()), "ppo_below_60": int((B < 0.6).sum()),
                             "ours_better": int((A > B).sum()), "ppo_better": int((A < B).sum()), "tied": int((A == B).sum()),
                             "by_volume": {v: [round(float(x), 4), round(float(y), 4)] for v, x, y in zip(sorted(va), A, B)}}
        pvs = res["per_volume"]
        L += ["", f"Per volume (ours / PPO {who}): at 100% on {pvs['ours_at_100']} / {pvs['ppo_at_100']} volumes, "
              f"at 25% or less on {pvs['ours_at_or_below_25']} / {pvs['ppo_at_or_below_25']}, below 60% on "
              f"{pvs['ours_below_60']} / {pvs['ppo_below_60']}; ours higher on {pvs['ours_better']}, PPO higher on "
              f"{pvs['ppo_better']}, tied on {pvs['tied']}."]
        mg = magnification_rows(ours["pd_phys"], [ppo[s] for s in seeds], a.data)
        res["by_magnification"] = mg
        L += ["", "By nominal magnification of the held-out volume, every start point:", "",
              "| magnification | volumes | start points | ours: success | PPO retrained: success | ours: images | PPO: images |",
              "|---|---|---|---|---|---|---|"]
        for r in mg:
            L.append(f"| {r['magnification']} | {r['volumes']} | {r['starts']} | {100 * r['ours']:.1f}% | {100 * r['ppo']:.1f}% | "
                     f"{r['ours_images']:.1f} | {r['ppo_images']:.1f} |")
    (out / "exhaustive.md").write_text("\n".join(L) + "\n")
    (out / "exhaustive.json").write_text(json.dumps(res, indent=2))
    print("\n".join(L))
    print(f"wrote {out / 'exhaustive.md'}")


if __name__ == "__main__":
    main()
