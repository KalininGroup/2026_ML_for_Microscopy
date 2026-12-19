"""Operator repeatability: five hand-drawn lines on TEM 17 and on TEM 38 (app CSV exports),
compared with the expert's line re-measured with the current core. TRAIN images only.

Usage: python operator_study_v1.py      (no random numbers, so no seed)
"""
import csv
import hashlib
import io
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import core                                                     # noqa: E402
import verify_core as vc                                        # noqa: E402
from profile_all import CASES, load                             # noqa: E402
from profile_check import OUT                                   # noqa: E402

RES = OUT / "operator_study"
REPORTED = {"17": 115.4, "38": 124.1}      # report_app_core.md
TOL = 0.5
NEAR_NM = 100.0                            # "on the same stretch" (added check, not a gate)


def read_export(path):
    text = path.read_text()
    head = "".join(x for x in text.splitlines(True) if x.startswith("#"))
    rows = list(csv.DictReader(io.StringIO("".join(
        x for x in text.splitlines(True) if not x.startswith("#")))))
    n = re.search(r"file: Os80_IIb_(\d+)", head).group(1)
    assert n == path.stem.split("_")[1], path.name
    used = np.array([r["used"] == "1" for r in rows])
    sep = np.array([float(r["sep_nm"]) for r, u in zip(rows, used) if u])
    q25, med, q75 = np.percentile(sep, [25, 50, 75])
    stated = float(re.search(r"median_nm: ([\d.]+)", head).group(1))
    assert abs(stated - med) < 0.02, (path.name, stated, med)
    return dict(median=med, iqr_low=q25, iqr_high=q75, rejection=1 - used.mean(),
                length_nm=len(rows) * 25.0,
                xy=np.array([[float(r["x_px"]), float(r["y_px"])] for r in rows]))


def expert(n):
    annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
    mask, img, _, px = load(annot, clean)
    return core.measure_lines(img, px, vc.skeleton_polylines(mask)), px


def main():
    start = datetime.now()
    sha = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()[:16]
    exp = {n: expert(n) for n in REPORTED}
    for n, (r, px) in exp.items():
        print(f"expert TEM {n}: {r['median_sep_nm']:.2f} nm (reported {REPORTED[n]}), "
              f"{px:.4f} nm/px")
    if any(abs(r["median_sep_nm"] - REPORTED[n]) > TOL for n, (r, _) in exp.items()):
        sys.exit("STOP: expert-line medians differ from report_app_core.md; check core.py")

    keys = ("median", "iqr_low", "iqr_high", "rejection", "length_nm")
    table, runs = [], {}
    for n, (r, px) in exp.items():
        reps = [read_export(RES / f"op_{n}_{k}.csv") for k in range(1, 6)]
        runs[n] = reps
        row = dict(image=f"TEM {n}", px_nm=round(px, 4), n_repeats=len(reps))
        for key in keys:
            v = np.array([x[key] for x in reps])
            row.update({f"{key}_r{i + 1}": v[i] for i in range(5)})
            row.update({f"{key}_mean": v.mean(), f"{key}_sd": v.std(ddof=1),
                        f"{key}_range": np.ptp(v)})
        em = r["median_sep_nm"]
        gap = row["median_mean"] - em
        # added check: do the own lines lie where the expert drew?
        tree = cKDTree(r["xy"])
        on = [float(np.mean(tree.query(x["xy"])[0] * px <= NEAR_NM)) for x in reps]
        own = cKDTree(np.vstack([x["xy"] for x in reps]))
        same = own.query(r["xy"])[0] * px <= NEAR_NM
        sep = r["sep_nm"][same & r["used"]]
        row.update(expert_median=em, expert_rejection=r["n_rejected"] / len(r["used"]),
                   expert_length_nm=len(r["used"]) * 25.0, gap_nm=gap,
                   gap_in_own_sd=abs(gap) / row["median_sd"],
                   own_positions_within_100nm_of_expert=float(np.mean(on)),
                   expert_median_on_own_stretches=float(np.median(sep)) if len(sep) else np.nan,
                   expert_used_on_own_stretches=len(sep))
        table.append(row)

    with open(RES / "operator_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        for row in table:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})
    figure(table, runs)
    for row in table:
        print({k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in row.items()
               if not re.search(r"_r\d$", k)})
    print(f"start {start:%H:%M:%S} end {datetime.now():%H:%M:%S} core.py sha256 {sha} "
          f"args {sys.argv[1:]}")


def figure(table, runs):
    blue, ink, muted = "#2a78d6", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), facecolor="#fcfcfb")
    panels = ((axes[0], "median", "expert_median", 1, "median SEPARATION (nm)", "{:.0f} nm",
               "Median"),
              (axes[1], "rejection", "expert_rejection", 100, "places not measured (%)",
               "{:.0f}%", "Rejection rate"))
    for ax, key, ekey, k, label, fmt, title in panels:
        for x, row in enumerate(table):
            v = np.array([r[key] for r in runs[row["image"].split()[1]]]) * k
            ax.plot(x + np.linspace(-0.16, 0.16, 5), v, "o", color=blue, ms=8,
                    label="five own lines (repeat 1 to 5)" if x == 0 else None)
            e = row[ekey] * k
            ax.hlines(e, x - 0.3, x + 0.3, color=ink, lw=2,
                      label="expert's line" if x == 0 else None)
            ax.text(x + 0.33, e, fmt.format(e), va="center", fontsize=9, color=ink)
        ax.set_xticks(range(len(table)),
                      [f"{r['image']}\n{r['px_nm']:.2f} nm/px" for r in table])
        ax.set_xlim(-0.5, len(table) - 0.4)
        ax.set_ylabel(label)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.15, 1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.text(0.02, 0.015,
             "One operator, n = 5 lines per image; images are never pooled. The operator saw the previous repeat's median before drawing the next,\n"
             "so the repeats are not blind and the spread is a LOWER BOUND on operator variation (probably still close: a hand-drawn line's median\n"
             "is hard to steer on purpose). The own lines lie on the expert's line but cover only about 4 µm of it (expert: 10.5 and 15.0 µm).", fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(RES / "figure18_operator.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
