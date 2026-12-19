"""Error against raw beam cost of the stop rule and its fixed controls (E4), both arms.

    .venv/Scripts/python.exe scripts/fig_error_cost_raw.py [--out results/e4_figures]

Writes fig_error_cost_raw.png (two panels: the preregistered arm from results/e4, the BSE-only
arm from results/e4_bse_low_bse_high) and fig_error_cost_raw.md (every plotted number).

x: raw beam cost relative to one fast scan = the sum of cost_charged over the 12 held-out
   regions divided by the sum of their cost_bse_low (always_low = 1). table3.md's "low-view
   units" instead average the per-region ratio, so its cost numbers differ.
y: forced-answer error over all 12 regions = error_pp at each region's final estimate (abstained
   regions included), mean within specimen, then over specimens: summary.json's mae_all_pp,
   which this script recomputes from policy_results.csv and checks.
Equal-beam random arm at B100 (seed 0): summary.json equal_cost_random -> "0" -> B100 -> charged
-> per_fold; the per-fold exact mean, min and max of mae_all_pp averaged over the three folds.
Coverage: summary.json's coverage; wrong accepts: accepted regions with error_pp > 5.
numpy and matplotlib only; reads no label, map or model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ARMS = (("preregistered", "Preregistered arm: bse_low -> se_low -> bse_high", Path("results/e4")),
        ("bse_only", "BSE-only arm (deviation D1, post hoc): bse_low -> bse_high", Path("results/e4_bse_low_bse_high")))
LEVELS = ("B0", "B25", "B50", "B100")
SEEDS = (0, 1, 2)
TOLERANCE_PP = 5.0
CONTROLS = {"always_low": ("#E69F00", "s", "always_low (bse_low only)"),
            "always_bse_se_low": ("#CC79A7", "v", "always_bse_se_low (bse_low + se_low)"),
            "always_high": ("#009E73", "^", "always_high (bse_low + bse_high)")}
OURS = ("#0072B2", "o")
RANDOM = "#4D4D4D"
# where the coverage labels go, per arm, keyed by the first level of a group of levels at the same
# seed-0 point: ("offset", points from the marker) or ("data", a free spot, with a leader line)
LABELS = {"preregistered": {"B0": ("offset", (6, 10)), "B25": ("offset", (12, -26))},
          "bse_only": {"B0": ("offset", (6, -40)), "B25": ("data", (2.1, 1.2)), "B50": ("data", (4.2, 0.92))}}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def macro_mae(rows) -> float:
    specimens = sorted({r["specimen"] for r in rows})
    return float(np.mean([np.mean([float(r["error_pp"]) for r in rows if r["specimen"] == s]) for s in specimens]))


def point(rows, summary, policy: str, seed: int) -> dict:
    sel = [r for r in rows if r["policy"] == policy and int(r["seed"]) == seed]
    if len(sel) != 12:
        raise SystemExit(f"{policy} seed {seed}: {len(sel)} rows, expected 12")
    accepted = [r for r in sel if r["accepted"] == "True"]
    s = summary["per_seed"][str(seed)][policy]
    y = macro_mae(sel)
    if abs(y - s["mae_all_pp"]) > 1e-9 or abs(len(accepted) / 12 - s["coverage"]) > 1e-9:
        raise SystemExit(f"{policy} seed {seed}: recomputed MAE {y} or coverage does not match summary.json")
    return {"policy": policy, "seed": seed,
            "x": sum(float(r["cost_charged"]) for r in sel) / sum(float(r["cost_bse_low"]) for r in sel),
            "y": y, "coverage": s["coverage"], "n_accepted": len(accepted),
            "wrong": sum(float(r["error_pp"]) > TOLERANCE_PP for r in accepted)}


def random_b100(summary) -> dict:
    block = summary["equal_cost_random"]["0"]["B100"]["charged"]
    out = {k: float(np.mean([pf["mae_all_pp"][k] for pf in block["per_fold"]])) for k in ("mean", "min", "max")}
    if any(abs(out[k] - block["exact"]["mae_all_pp"][k]) > 1e-9 for k in out):
        raise SystemExit("per-fold average of the random arm differs from summary.json's exact block")
    return out


def load(arm_dir: Path) -> dict:
    rows = read_csv(arm_dir / "policy_results.csv")
    summary = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
    controls = [c for c in CONTROLS if c in summary["per_seed"]["0"]]
    pts = {(p, s): point(rows, summary, p, s) for p in [*controls, *(f"ours@{lv}" for lv in LEVELS)] for s in SEEDS}
    return {"points": pts, "controls": controls, "random": random_b100(summary)}


def figure(data: dict, out: Path) -> Path:
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    with matplotlib.rc_context({"font.size": 13}):
        fig = Figure(figsize=(13, 6.4), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2, sharey=True)
        for ax, (key, title, _) in zip(axes, ARMS):
            d = data[key]
            pts = d["points"]
            for c in d["controls"]:
                colour, marker, _ = CONTROLS[c]
                p0 = pts[(c, 0)]
                ax.scatter([p0["x"]], [p0["y"]], s=110, marker=marker, color=colour, edgecolors="#1a1a1a",
                           linewidths=0.7, zorder=4)
                for s in SEEDS[1:]:
                    p = pts[(c, s)]
                    ax.scatter([p["x"]], [p["y"]], s=45, marker=marker, facecolors="none", edgecolors=colour,
                               linewidths=1.4, zorder=3)
            colour, marker = OURS
            for s in SEEDS:
                xs = [pts[(f"ours@{lv}", s)]["x"] for lv in LEVELS]
                ys = [pts[(f"ours@{lv}", s)]["y"] for lv in LEVELS]
                if s == 0:
                    ax.plot(xs, ys, "-", color=colour, lw=2.2, zorder=5)
                    ax.scatter(xs, ys, s=95, marker=marker, color=colour, edgecolors="white", linewidths=1.0, zorder=6)
                else:
                    ax.plot(xs, ys, "-", color=colour, lw=0.9, alpha=0.55, zorder=2)
                    ax.scatter(xs, ys, s=40, marker=marker, facecolors="white", edgecolors=colour, linewidths=1.4,
                               zorder=3)
            groups = {}  # levels that give the same seed-0 point share one label
            for lv in LEVELS:
                p = pts[(f"ours@{lv}", 0)]
                groups.setdefault((round(p["x"], 9), round(p["y"], 9), p["coverage"], p["wrong"]), []).append(lv)
            for levels in groups.values():
                p = pts[(f"ours@{levels[0]}", 0)]
                text = f"{', '.join(levels)}: cov {p['coverage']:.2f}, {p['wrong']} wrong"
                kind, where = LABELS[key].get(levels[0], ("offset", (8, 8)))
                if kind == "offset":
                    ax.annotate(text, (p["x"], p["y"]), textcoords="offset points", xytext=where, fontsize=11.5,
                                color="#1a1a1a", zorder=7)
                else:
                    ax.annotate(text, (p["x"], p["y"]), textcoords="data", xytext=where, va="center", fontsize=11.5,
                                color="#1a1a1a", zorder=7,
                                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8, shrinkA=3, shrinkB=7))
            r, x100 = d["random"], pts[("ours@B100", 0)]["x"]
            ax.errorbar([x100], [r["mean"]], yerr=[[r["mean"] - r["min"]], [r["max"] - r["mean"]]], fmt="_",
                        ms=22, mew=2.2, color=RANDOM, ecolor=RANDOM, elinewidth=1.6, capsize=6, capthick=1.6, zorder=4)
            ax.set_xscale("log")
            ax.set_xlim(0.8, 36)
            ticks = [1, 2, 5, 10, 26]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:g}" for t in ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("beam cost relative to one fast scan (log scale)")
            ax.set_title(title, fontsize=13)
            ax.grid(color="#e6e6e6", lw=0.7)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0].set_ylabel("error over all 12 regions, forced answer (pp)")
        axes[0].set_ylim(bottom=0)
        handles = [Line2D([], [], color=c, marker=m, ls="", ms=10, mec="#1a1a1a", label=lab)
                   for c, m, lab in CONTROLS.values()]
        handles += [Line2D([], [], color=OURS[0], marker=OURS[1], lw=2.2, ms=9, label="stop rule ours@B0 -> B100"),
                    Line2D([], [], color=RANDOM, marker="_", ls="", ms=16, mew=2.2,
                           label="equal-beam random at B100, seed 0: exact mean (min-max)"),
                    Line2D([], [], color="#666666", marker="o", ls="", ms=9, label="outer seed 0 (filled)"),
                    Line2D([], [], color="#666666", marker="o", ls="", ms=6, mfc="white", mew=1.4,
                           label="outer seeds 1, 2 (hollow)")]
        fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=11.5)
        fig.suptitle("Error and beam cost of the stop rule and fixed controls, 12 held-out regions, budget levels "
                     "B0-B100", fontsize=14)
        path = out / "fig_error_cost_raw.png"
        fig.savefig(path, dpi=130)
    return path


def table(data: dict, inputs: list[Path], stamp: str) -> str:
    lines = ["# Error against raw beam cost (E4, both arms): the numbers in fig_error_cost_raw.png", "",
             "Beam cost = sum of `cost_charged` over the 12 held-out regions / sum of their `cost_bse_low` "
             "(always_low = 1). Error = forced-answer error over all 12 regions (pp): `error_pp` at each region's "
             "final estimate, abstained regions included, mean within specimen then over specimens; recomputed from "
             "`policy_results.csv` and equal to `summary.json` `mae_all_pp` (table3.md) for every row. Coverage = "
             "`summary.json` coverage; wrong accepts = accepted regions with error above 5 pp. table3.md's "
             "\"low-view units\" average the per-region cost ratio, so its cost column differs from this one. "
             "ours@B0 acquires bse_low only and is always_low by construction (same point).", ""]
    for key, title, _ in ARMS:
        d = data[key]
        lines += [f"## {title}", "", "| Policy | Seed | Beam cost (x fast scan) | Error, all 12 regions (pp) | "
                                    "Coverage | Accepted | Wrong accepts |", "|---|---|---|---|---|---|---|"]
        for policy in [*d["controls"], *(f"ours@{lv}" for lv in LEVELS)]:
            for s in SEEDS:
                p = d["points"][(policy, s)]
                lines.append(f"| {policy} | {s} | {p['x']:.2f} | {p['y']:.2f} | {p['coverage']:.2f} | "
                             f"{p['n_accepted']}/12 | {p['wrong']} |")
        r = d["random"]
        lines += ["", f"Equal-beam random arm at B100, seed 0, at beam cost {d['points'][('ours@B100', 0)]['x']:.2f}: "
                      f"exact mean {r['mean']:.2f} pp (min {r['min']:.2f}, max {r['max']:.2f}); per-fold exact "
                      "statistics averaged over the three folds (summary.json `equal_cost_random` -> 0 -> B100 -> "
                      "charged -> per_fold). Forced answer, coverage 1.", ""]
    lines += ["---", "Inputs: " + "; ".join(f"{p.as_posix()} sha256 {sha256(p)}" for p in inputs) + ".",
              f"Written {stamp} by scripts/fig_error_cost_raw.py."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="results/e4_figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    data = {key: load(d) for key, _, d in ARMS}
    out.mkdir(parents=True, exist_ok=True)
    path = figure(data, out)
    inputs = [d / f for _, _, d in ARMS for f in ("policy_results.csv", "summary.json")]
    t = datetime.now(timezone.utc)
    stamp = f"{t.astimezone().isoformat(timespec='seconds')} ({t.isoformat(timespec='seconds')})"
    (out / "fig_error_cost_raw.md").write_text(table(data, inputs, stamp), encoding="utf-8")
    for key, _, _ in ARMS:
        pts = data[key]["points"]
        for policy in ("always_low", "always_high", "ours@B100"):
            print(key, policy, " / ".join(f"{pts[(policy, s)]['y']:.2f} pp at {pts[(policy, s)]['x']:.2f}x"
                                          for s in SEEDS))
    print(f"wrote {path} and {out / 'fig_error_cost_raw.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
