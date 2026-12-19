"""E7 (hypothesis H3): how much high dwell reduces each region's error, against where the
low-dwell error lies (near phase boundaries or in the bulk).

    .venv/Scripts/python.exe scripts/e7_dwell_rescue.py [--input results/e6/region_summary.csv] [--out results/e7]

H3 (PREREGISTRATION.md section 3): "High dwell helps only regions whose low-dwell error comes
from noise at phase boundaries, not regions with a contrast- or etchant-driven bias."

Input: the E6 per-region table (one row per seed x region x view, single views, outer models).
For each seed x region:
  rescue_pp      = |signed error of bse_low| - |signed error of bse_high| (positive: high dwell is closer)
  near_share_kK  = |near_kK| / (|near_kK| + |bulk_kK|) of the bse_low signed error, K = 2 and 5, where
                   near_kK / bulk_kK are E6's signed errors from pixels within / beyond K px of the
                   other label class (they sum to the region's signed error).
Writes e7_rescue.csv (all rows), table_e7.md (numbers only) and figure_e7.png. No label, map or
model is read here; numpy, scipy and matplotlib only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

KS = (2, 5)
TOLERANCE_PP = 5.0
H3 = ("High dwell helps only regions whose low-dwell error comes from noise at phase boundaries, not regions "
      "with a contrast- or etchant-driven bias.")
FIELDS = ("seed", "fold", "specimen", "roi", "field", "etchant", "signed_error_bse_low_pp",
          "signed_error_bse_high_pp", "abs_error_bse_low_pp", "abs_error_bse_high_pp", "rescue_pp",
          *(f"{z}_k{k}_bse_low_pp" for k in KS for z in ("signed_near", "signed_bulk")),
          *(f"near_share_k{k}" for k in KS), "bse_low_error_above_5pp")
SPECIMEN_STYLE = {"AsCast": ("#0072B2", "o"), "Q980_0h_WC": ("#E69F00", "s"), "Q980_9h_AC": ("#009E73", "^")}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def share(near: float, bulk: float):
    total = abs(near) + abs(bulk)
    return None if total == 0 else abs(near) / total


def rescue_rows(table: list[dict]) -> list[dict]:
    by = {(r["seed"], r["roi"], r["view"]): r for r in table}
    rows = []
    for (seed, roi, view), low in by.items():
        if view != "bse_low":
            continue
        high = by.get((seed, roi, "bse_high"))
        if high is None:
            raise SystemExit(f"no bse_high row for seed {seed}, {roi}")
        el, eh = float(low["signed_error_pp"]), float(high["signed_error_pp"])
        row = {"seed": int(seed), **{k: low[k] for k in ("fold", "specimen", "roi", "field", "etchant")},
               "signed_error_bse_low_pp": el, "signed_error_bse_high_pp": eh,
               "abs_error_bse_low_pp": abs(el), "abs_error_bse_high_pp": abs(eh), "rescue_pp": abs(el) - abs(eh),
               "bse_low_error_above_5pp": abs(el) > TOLERANCE_PP}
        for k in KS:
            near, bulk = float(low[f"signed_near_k{k}_pp"]), float(low[f"signed_bulk_k{k}_pp"])
            if abs(near + bulk - el) > 1e-6:
                raise SystemExit(f"seed {seed} {roi}: near_k{k} + bulk_k{k} != signed error ({near} + {bulk} != {el})")
            row[f"signed_near_k{k}_bse_low_pp"], row[f"signed_bulk_k{k}_bse_low_pp"] = near, bulk
            row[f"near_share_k{k}"] = share(near, bulk)
        rows.append(row)
    return sorted(rows, key=lambda r: (r["seed"], r["roi"]))


def rho(rows, k):
    pairs = [(r[f"near_share_k{k}"], r["rescue_pp"]) for r in rows if r[f"near_share_k{k}"] is not None]
    if len(pairs) < 3:
        return None, len(pairs)
    x, y = zip(*pairs)
    return float(spearmanr(x, y).statistic), len(pairs)


def f(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


def s(x):
    return f"{x:+.2f}"


def table_md(rows, input_path: Path, input_sha: str, stamp: str) -> str:
    seeds = sorted({r["seed"] for r in rows})
    lines = ["# Table E7 (H3): high-dwell rescue against where the low-dwell error lies", "",
             f"H3 (preregistered): \"{H3}\"", "",
             "Per seed x region, single views of the outer models (E6 table). Rescue = |bse_low signed error| - "
             "|bse_high signed error| in pp (positive: bse_high is closer to the label fraction). Near / bulk: the "
             "bse_low signed error from pixels within / beyond k px of the other label class (they sum to the "
             "signed error); near share = |near| / (|near| + |bulk|).", "",
             f"## Seed {seeds[0]}, {sum(r['seed'] == seeds[0] for r in rows)} regions", "",
             "| Region | bse_low signed error (pp) | bse_high signed error (pp) | Rescue (pp) | near k2 (pp) | "
             "bulk k2 (pp) | near share k2 | near k5 (pp) | bulk k5 (pp) | near share k5 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["seed"] != seeds[0]:
            continue
        lines.append(f"| {r['roi']} | {s(r['signed_error_bse_low_pp'])} | {s(r['signed_error_bse_high_pp'])} | "
                     f"{s(r['rescue_pp'])} | {s(r['signed_near_k2_bse_low_pp'])} | {s(r['signed_bulk_k2_bse_low_pp'])} | "
                     f"{f(r['near_share_k2'])} | {s(r['signed_near_k5_bse_low_pp'])} | "
                     f"{s(r['signed_bulk_k5_bse_low_pp'])} | {f(r['near_share_k5'])} |")
    lines += ["", "## Spearman rank correlation of near share against rescue", "",
              "| Region-seeds | n | rho, k = 2 | rho, k = 5 |", "|---|---|---|---|"]
    groups = [(f"all seeds {', '.join(map(str, seeds))}", rows)] + [(f"seed {x}", [r for r in rows if r["seed"] == x])
                                                                   for x in seeds]
    for name, group in groups:
        (r2, n2), (r5, n5) = rho(group, 2), rho(group, 5)
        n = str(n2) if n2 == n5 else f"{n2} (k2), {n5} (k5)"
        lines.append(f"| {name} | {n} | {f(r2, 3)} | {f(r5, 3)} |")
    lines += ["", f"The {len(rows)} region-seeds are {len(rows) // len(seeds)} regions x {len(seeds)} outer seeds "
                  "(the same images and labels, three trained models), not independent regions. Spearman: "
                  "scipy.stats.spearmanr, average ranks for ties."]
    above = [r for r in rows if r["bse_low_error_above_5pp"]]
    lines += ["", f"## Region-seeds whose bse_low error exceeds {TOLERANCE_PP:g} pp ({len(above)} of {len(rows)})", "",
              "| Seed | Region | bse_low signed error (pp) | near k2 (pp) | bulk k2 (pp) | near share k2 | near k5 (pp) | "
              "bulk k5 (pp) | near share k5 | bse_high signed error (pp) | Rescue (pp) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in above:
        lines.append(f"| {r['seed']} | {r['roi']} | {s(r['signed_error_bse_low_pp'])} | "
                     f"{s(r['signed_near_k2_bse_low_pp'])} | {s(r['signed_bulk_k2_bse_low_pp'])} | {f(r['near_share_k2'])} | "
                     f"{s(r['signed_near_k5_bse_low_pp'])} | {s(r['signed_bulk_k5_bse_low_pp'])} | {f(r['near_share_k5'])} | "
                     f"{s(r['signed_error_bse_high_pp'])} | {s(r['rescue_pp'])} |")
    if not above:
        lines.append("| - | none | | | | | | | | | |")
    lines += ["", "---", f"Input: {input_path.as_posix()}, sha256 {input_sha}. Written {stamp} by "
                         "scripts/e7_dwell_rescue.py."]
    return "\n".join(lines) + "\n"


def figure(rows, out: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.0, 3.9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(KS), sharey=True)
    for ax, k in zip(axes, KS):
        for specimen, (colour, marker) in SPECIMEN_STYLE.items():
            pts = [r for r in rows if r["specimen"] == specimen and r[f"near_share_k{k}"] is not None]
            ax.scatter([r[f"near_share_k{k}"] for r in pts], [r["rescue_pp"] for r in pts], s=42, marker=marker,
                       color=colour, edgecolors="#1a1a1a", linewidths=0.6, zorder=3, label=specimen)
        big = [r for r in rows if r["bse_low_error_above_5pp"] and r[f"near_share_k{k}"] is not None]
        ax.scatter([r[f"near_share_k{k}"] for r in big], [r["rescue_pp"] for r in big], s=150, facecolors="none",
                   edgecolors="#1a1a1a", linewidths=1.0, zorder=2,
                   label=f"bse_low error > {TOLERANCE_PP:g} pp")
        r, n = rho(rows, k)
        ax.set_title(f"k = {k} px: Spearman rho {r:.2f} (n = {n} region-seeds)", fontsize=10)
        ax.axhline(0, color="#999999", lw=0.8, zorder=1)
        ax.set_xlim(-0.05, 1.03)
        ax.set_xlabel(f"near share of the bse_low error (within {k} px of a boundary)")
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("rescue: |bse_low error| - |bse_high error| (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.suptitle("E7 (H3): high-dwell rescue against the near-boundary share of the low-dwell error", fontsize=11)
    path = out / "figure_e7.png"
    fig.savefig(path, dpi=120)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", default="results/e6/region_summary.csv")
    ap.add_argument("--out", default="results/e7")
    a = ap.parse_args(argv)
    src, out = Path(a.input), Path(a.out)
    if not src.is_file():
        raise SystemExit(f"{src} not found (written by E6)")
    with src.open(encoding="utf-8", newline="") as fh:
        rows = rescue_rows(list(csv.DictReader(fh)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "e7_rescue.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows(rows)
    t = datetime.now(timezone.utc)
    stamp = f"{t.astimezone().isoformat(timespec='seconds')} ({t.isoformat(timespec='seconds')})"
    (out / "table_e7.md").write_text(table_md(rows, src, sha256(src), stamp), encoding="utf-8")
    fig = figure(rows, out)
    for k in KS:
        r, n = rho(rows, k)
        print(f"Spearman rho, near share k{k} vs rescue: {r:.3f} (n = {n})")
    above = [r for r in rows if r["bse_low_error_above_5pp"]]
    print(f"bse_low error above {TOLERANCE_PP:g} pp: {len(above)} region-seeds")
    for r in above:
        print(f"  seed {r['seed']} {r['roi']}: bse_low {r['signed_error_bse_low_pp']:+.2f} pp (near k2 "
              f"{r['signed_near_k2_bse_low_pp']:+.2f}, bulk k2 {r['signed_bulk_k2_bse_low_pp']:+.2f}), bse_high "
              f"{r['signed_error_bse_high_pp']:+.2f} pp")
    print(f"wrote {out / 'e7_rescue.csv'}, {out / 'table_e7.md'}, {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
