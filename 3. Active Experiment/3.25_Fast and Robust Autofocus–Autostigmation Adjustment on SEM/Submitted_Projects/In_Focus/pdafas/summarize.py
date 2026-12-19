"""Pool per-episode CSVs from any number of result folders into one table and figure.

    python -m pdafas.summarize results_cv5 --out final

Writes results.md / results.json / results.png: the per-method table of the 64-start runs, the
paired comparisons over shared start points, success within an image budget and the image
count by starting distance. The every-start tables come from pdafas.exhaustive and the smaller
figures quoted in the README text from pdafas.side_numbers.

Episodes are de-duplicated by (method, volume, start), so re-running a method in another
folder never double-counts. Per-method fold coverage is reported, so a method evaluated
on fewer folds can't be silently compared with one evaluated on all five.

All confidence intervals are bootstrap over VOLUMES (the real unit of variation), 20,000
resamples, fixed seed.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N_BOOT = 20000
ORDER = ["stop", "hill", "phys_hill", "pd", "pd_verify", "pd_phys", "rl_cv", "pd_rl_cv", "rl", "pd_rl"]
LABELS = {
    "stop": "Stop at start",
    "hill": "Naive hill climb (high/low ratio)",
    "phys_hill": "Mid-band hill climb (no classifier)",
    "pd": "Phase-diversity jump",
    "pd_verify": "Defocus-pair jump, up to 4 rounds, no refine",
    "pd_phys": "Jump + mid-band refine",
    "rl_cv": "PPO, retrained per fold (held-out, seed 0)",
    "pd_rl_cv": "Jump + held-out PPO",
    "rl": "PPO, authors' bundle (saw test volumes)*",
    "pd_rl": "Jump + authors' PPO*",
}
PAIRS = [("pd_phys", "rl_cv"), ("pd_phys", "rl"), ("rl_cv", "rl"), ("pd_phys", "phys_hill")]


def load(dirs):
    eps = defaultdict(dict)
    folds = defaultdict(set)
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "episodes" / "*_fold*.csv"))):
            stem = Path(f).stem
            method, fold = stem.rsplit("_fold", 1)
            folds[method].add(int(fold))
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    key = (r["volume_id"], r["start_iz"], r["start_ix"], r["start_iy"])
                    r["fold"] = int(fold)
                    eps[method][key] = r
    return eps, folds


def boot_ratio(num, den, seed=0, n=N_BOOT):
    """95% interval of sum(num)/sum(den) when whole volumes are resampled with replacement."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    lo, hi = np.percentile(num[idx].sum(1) / den[idx].sum(1), [2.5, 97.5])
    return [float(lo), float(hi)]


def stats(rows):
    ok = np.array([int(r["success"]) for r in rows])
    st = np.array([int(r["steps"]) for r in rows])
    vol = defaultdict(list)
    for r in rows:
        vol[r["volume_id"]].append(int(r["success"]))
    vids = sorted(vol)                          # fixed order: the interval does not depend on file order
    per_vol = np.array([np.mean(vol[v]) for v in vids])
    ci = boot_ratio([np.sum(vol[v]) for v in vids], [len(vol[v]) for v in vids])
    outcomes = Counter(r["outcome"] for r in rows)
    return {
        "n_episodes": int(len(rows)), "n_volumes": len(vol),
        "success": float(ok.mean()), "success_ci95": ci,
        "macro_success": float(per_vol.mean()),
        "images": float(st.mean()), "images_when_successful": float(st[ok == 1].mean()) if ok.any() else float("nan"),
        "wrong_stop": outcomes["wrong_stop"] / len(rows),
        "left_area": outcomes["left_area"] / len(rows),
        "outcomes": dict(outcomes),
        "volumes_at_or_below_25pct": int((per_vol <= 0.25).sum()),
    }


def paired(ea, eb):
    """Method a minus method b over the start points both were run from."""
    keys = sorted(set(ea) & set(eb))
    vols = sorted({k[0] for k in keys})
    ds, di, n = Counter(), Counter(), Counter()
    for k in keys:
        ds[k[0]] += int(ea[k]["success"]) - int(eb[k]["success"])
        di[k[0]] += int(ea[k]["steps"]) - int(eb[k]["steps"])
        n[k[0]] += 1
    ds, di, n = (np.array([c[v] for v in vols], float) for c in (ds, di, n))
    ia = np.mean([int(ea[k]["steps"]) for k in keys])
    ib = np.mean([int(eb[k]["steps"]) for k in keys])
    both = [k for k in keys if int(ea[k]["success"]) and int(eb[k]["success"])]
    return {
        "n_shared_starts": len(keys), "n_volumes": len(vols),
        "success_diff": float(ds.sum() / n.sum()), "success_diff_ci95": boot_ratio(ds, n, seed=1),
        "images_diff": float(di.sum() / n.sum()), "images_diff_ci95": boot_ratio(di, n, seed=2),
        "images_relative": float(ia / ib - 1),
        "volumes_a_better": int((ds > 0).sum()), "volumes_b_better": int((ds < 0).sum()),
        "volumes_tied": int((ds == 0).sum()),
        "both_succeed": len(both),
        "images_a_both_succeed": float(np.mean([int(ea[k]["steps"]) for k in both])) if both else float("nan"),
        "images_b_both_succeed": float(np.mean([int(eb[k]["steps"]) for k in both])) if both else float("nan"),
    }


def by_distance(rows, cap=10):
    """Mean images and episode count by starting L1 distance (cap = that many steps or more)."""
    g = defaultdict(list)
    for r in rows:
        g[min(int(r["initial_distance"]), cap)].append(int(r["steps"]))
    return {d: {"images": float(np.mean(v)), "min_images": int(min(v)), "n": len(v)} for d, v in sorted(g.items())}


BUDGETS = (10, 12, 15, 18, 20, 25, 30, 40, 50)


def within_budget(e, b):
    """1 if the run stopped on the optimum having used at most b images."""
    return int(int(e["success"]) and int(e["steps"]) <= b)


def budget_table(eps, methods):
    """Success within an image budget, from the same runs. Neither controller sees the budget, so a
    run that stopped on the optimum after n images is a success for every budget >= n."""
    out = {}
    for m in methods:
        vol = defaultdict(list)
        for k, e in eps[m].items():
            vol[k[0]].append(e)
        out[m] = {}
        for b in BUDGETS:
            num = [sum(within_budget(e, b) for e in v) for v in vol.values()]
            den = [len(v) for v in vol.values()]
            out[m][b] = {"success": float(sum(num) / sum(den)), "ci95": boot_ratio(num, den)}
    return out


def budget_paired(ea, eb, b):
    keys = sorted(set(ea) & set(eb))
    ds, n = Counter(), Counter()
    for k in keys:
        ds[k[0]] += within_budget(ea[k], b) - within_budget(eb[k], b)
        n[k[0]] += 1
    vols = sorted(n)
    d, n = np.array([ds[v] for v in vols], float), np.array([n[v] for v in vols], float)
    return {"diff": float(d.sum() / n.sum()), "ci95": boot_ratio(d, n, seed=1)}


def budget_figure(bt, path, title="Success under a tighter image budget (held-out volumes, 64 starts each)"):
    ink, muted = "#191919", "#666666"
    style = {"pd_phys": ("#257de0", "-", "o", "Jump + mid-band refine (ours)"),
             "rl_cv": ("#f47230", "-", "o", "PPO, retrained per fold"),
             "rl": ("#f47230", "--", "s", "PPO, authors' bundle (saw the test volumes)")}
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    for m, (c, ls, mk, label) in style.items():
        if m not in bt:
            continue
        bs = sorted(bt[m])
        y = np.array([100 * bt[m][b]["success"] for b in bs])
        if m != "rl":
            lo = np.array([100 * bt[m][b]["ci95"][0] for b in bs])
            hi = np.array([100 * bt[m][b]["ci95"][1] for b in bs])
            ax.fill_between(bs, lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(bs, y, color=c, ls=ls, lw=2, marker=mk, ms=5.5, mfc="white" if m == "rl" else c, label=label)
    ax.set_xlabel("image budget (a run counts only if it stopped on the optimum within this many images)", color=ink, fontsize=8.5)
    ax.set_ylabel("exact-optimum success, %", color=ink)
    ax.set_title(title, fontsize=10.5, color=ink)
    ax.set_xticks(sorted(next(iter(bt.values()))))
    ax.set_ylim(0, 100)
    ax.tick_params(colors=muted)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=ink)
    fig.text(0.01, 0.01, "Shaded: 95% bootstrap interval over volumes.", fontsize=6.5, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def per_volume_figure(ea, eb, path, label_a="our controller", label_b="PPO retrained per fold"):
    """One point per held-out volume: exact-optimum success of a (y) against b (x)."""
    va, vb = defaultdict(list), defaultdict(list)
    for k in set(ea) & set(eb):
        va[k[0]].append(float(ea[k]["success"]))
        vb[k[0]].append(float(eb[k]["success"]))
    vols = sorted(va)
    ya = np.array([100 * np.mean(va[v]) for v in vols])
    xb = np.array([100 * np.mean(vb[v]) for v in vols])
    ink, muted, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ax.plot([0, 100], [0, 100], color="0.8", lw=1, zorder=1)
    ax.scatter(xb, ya, s=46, color=blue, alpha=0.75, edgecolor="white", linewidth=1.2, zorder=3)
    groups = []                                   # label volumes that differ by >= 25 points or fail; merge overlapping points
    for v, x, y in sorted(zip(vols, xb, ya), key=lambda t: (t[2], t[1])):
        if abs(x - y) >= 25 or min(x, y) < 60:
            for g in groups:
                if abs(g[1] - x) < 4 and abs(g[2] - y) < 4:
                    g[0].append(v.replace("vol_", ""))
                    break
            else:
                groups.append([[v.replace("vol_", "")], x, y])
    for names, x, y in groups:
        below = y > 90                            # keep labels of the top row clear of the title
        ax.annotate(", ".join(names), (x, y), xytext=(x - 1 if below else x + 2.2, y - 6 if below else y - 1.2),
                    ha="center" if below else "left", fontsize=7.5, color=ink)
    ax.text(1, 86, f"{label_a} higher:\n{int((ya > xb).sum())} volumes", fontsize=8.5, color=muted, va="top")
    ax.text(52, 28, f"PPO higher: {int((ya < xb).sum())} volumes", fontsize=8.5, color=muted, ha="center", va="center")
    ax.set_xlim(-4, 104)
    ax.set_ylim(-4, 104)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{label_b}:\nexact success per volume (%)", color=ink)
    ax.set_ylabel(f"{label_a}: exact success per volume (%)", color=ink)
    ax.set_title(f"Similar average, different volumes ({len(vols)} held-out volumes, numbered)", fontsize=10, color=ink)
    ax.tick_params(colors=muted)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="final")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps, folds = load(a.dirs)
    methods = [m for m in ORDER if m in eps] + sorted(m for m in eps if m not in ORDER)
    table = {m: {**stats(list(eps[m].values())), "folds": sorted(folds[m])} for m in methods}
    pairs = {f"{x} - {y}": paired(eps[x], eps[y]) for x, y in PAIRS if x in eps and y in eps}
    if "pd_phys" in eps and "rl_cv" in eps and folds["pd_phys"] > {0}:
        # Fold 0 was looked at while the jump model was being designed; folds 1-4 were not.
        untouched = [{k: r for k, r in eps[m].items() if r["fold"] != 0} for m in ("pd_phys", "rl_cv")]
        pairs["pd_phys - rl_cv, folds 1-4 only"] = paired(*untouched)
        for m, e in zip(("pd_phys", "rl_cv"), untouched):
            pairs["pd_phys - rl_cv, folds 1-4 only"][f"success_{m}"] = float(np.mean([int(r["success"]) for r in e.values()]))
            pairs["pd_phys - rl_cv, folds 1-4 only"][f"images_{m}"] = float(np.mean([int(r["steps"]) for r in e.values()]))
    dist = {m: by_distance(list(eps[m].values())) for m in ("pd_phys", "rl_cv", "rl") if m in eps}
    bt = budget_table(eps, [m for m in ("pd_phys", "phys_hill", "rl_cv", "rl") if m in eps and len(folds[m]) >= 5])
    bp = {f"{x} - {y}": {b: budget_paired(eps[x], eps[y], b) for b in BUDGETS}
          for x, y in (("pd_phys", "rl_cv"), ("pd_phys", "rl")) if x in bt and y in bt}
    (out / "results.json").write_text(json.dumps({"methods": table, "paired": pairs, "by_start_distance": dist,
                                                  "within_budget": bt, "within_budget_paired": bp}, indent=2))

    lines = ["| method | folds | episodes | exact success (95% CI over volumes) | images per run | wrong stop | left area |",
             "|---|---|---|---|---|---|---|"]
    for m in methods:
        t = table[m]
        lines.append(f"| {LABELS.get(m, m)} | {','.join(map(str, t['folds']))} | {t['n_episodes']} | "
                     f"{100 * t['success']:.1f}% ({100 * t['success_ci95'][0]:.1f}-{100 * t['success_ci95'][1]:.1f}) | "
                     f"{t['images']:.1f} | {100 * t['wrong_stop']:.1f}% | {100 * t['left_area']:.1f}% |")
    if pairs:
        lines += ["", "Paired over shared start points (a - b; 95% CI over volumes):", "",
                  "| a - b | starts | success diff (points) | images diff per run | relative images | volumes a better / b better / tied | images when both succeed |",
                  "|---|---|---|---|---|---|---|"]
        for name, p in pairs.items():
            lines.append(
                f"| {name} | {p['n_shared_starts']} | {100 * p['success_diff']:+.1f} ({100 * p['success_diff_ci95'][0]:+.1f} to {100 * p['success_diff_ci95'][1]:+.1f}) | "
                f"{p['images_diff']:+.2f} ({p['images_diff_ci95'][0]:+.2f} to {p['images_diff_ci95'][1]:+.2f}) | {100 * p['images_relative']:+.1f}% | "
                f"{p['volumes_a_better']} / {p['volumes_b_better']} / {p['volumes_tied']} | "
                f"{p['images_a_both_succeed']:.2f} vs {p['images_b_both_succeed']:.2f} (n={p['both_succeed']}) |")
    if dist:
        ds = sorted({d for v in dist.values() for d in v})
        lines += ["", "Mean images by starting distance (L1 lattice steps; 10 = ten or more):", "",
                  "| method | " + " | ".join(str(d) for d in ds) + " |", "|---" * (len(ds) + 1) + "|"]
        for m, v in dist.items():
            lines.append(f"| {m} | " + " | ".join(f"{v[d]['images']:.1f}" if d in v else "" for d in ds) + " |")
        lines.append("| episodes | " + " | ".join(str(next(iter(dist.values()))[d]["n"]) for d in ds) + " |")
    if bt:
        lines += ["", "Exact success within an image budget (same runs; a run counts only if it stopped on the optimum "
                  "having used at most that many images; 95% CI over volumes):", "",
                  "| method | " + " | ".join(str(b) for b in BUDGETS) + " |", "|---" * (len(BUDGETS) + 1) + "|"]
        for m, v in bt.items():
            lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(f"{100 * v[b]['success']:.1f}%" for b in BUDGETS) + " |")
        for name, v in bp.items():
            lines.append(f"| {name} (points) | " + " | ".join(
                f"{100 * v[b]['diff']:+.1f} ({100 * v[b]['ci95'][0]:+.1f} to {100 * v[b]['ci95'][1]:+.1f})" for b in BUDGETS) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    shown = [m for m in methods if m != "stop"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for m in shown:
        t = table[m]
        star = m in ("rl", "pd_rl")
        ax.errorbar(t["images"], 100 * t["success"],
                    yerr=[[100 * (t["success"] - t["success_ci95"][0])], [100 * (t["success_ci95"][1] - t["success"])]],
                    fmt="s" if star else "o", ms=8, capsize=3, mfc="white" if star else None,
                    label=LABELS.get(m, m) + ("" if len(t["folds"]) >= 5 else f" (fold {','.join(map(str, t['folds']))} only)"))
    if "pd_phys - rl_cv" in pairs:
        a, b, p = table["pd_phys"], table["rl_cv"], pairs["pd_phys - rl_cv"]
        lo, hi = (100 * v for v in p["success_diff_ci95"])
        verdict = f"success {100 * p['success_diff']:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f})"
        ax.annotate("", xy=(a["images"] + 0.2, 100 * a["success"]), xytext=(b["images"] - 0.2, 100 * b["success"]),
                    arrowprops=dict(arrowstyle="->", color="0.25", lw=1.4))
        ax.text((a["images"] + b["images"]) / 2, 100 * max(a["success"], b["success"]) + 3,
                f"{-100 * p['images_relative']:.0f}% fewer images,\n{verdict}", ha="center", fontsize=8.5, color="0.15")
    ax.set_xlabel("images per run (lower is better)")
    ax.set_ylabel("exact-optimum success, % (higher is better)")
    ax.set_title("SEM autofocus + autostigmation on held-out volumes")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center")
    fig.text(0.01, 0.01, "*open markers: the authors' PPO bundle was trained on all 40 volumes, including the test volumes. "
             "Error bars: 95% bootstrap over volumes.", fontsize=6.5, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "results.png", dpi=170)
    plt.close(fig)
    if bt:
        budget_figure(bt, out / "budget_64starts.png")
    if "pd_phys" in eps and "rl_cv" in eps:
        per_volume_figure(eps["pd_phys"], eps["rl_cv"], out / "per_volume_64starts.png")
    print(f"wrote {out / 'results.md'}, {out / 'results.png'} and {out / 'per_volume_64starts.png'}")


if __name__ == "__main__":
    main()
