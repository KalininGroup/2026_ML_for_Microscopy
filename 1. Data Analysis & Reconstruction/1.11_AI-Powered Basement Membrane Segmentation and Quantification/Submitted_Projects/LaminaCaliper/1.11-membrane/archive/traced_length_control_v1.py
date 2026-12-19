"""Control for the traced-length study: sub-stretches that never cross a join between the
expert's annotation pieces. TRAIN only; no random numbers.

Usage: python traced_length_control_v1.py
Criteria (written first): results/traced_length/criteria_control.json
"""
import csv
import json
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import traced_length_v1 as tl
from traced_length_v1 import CASES, LENGTHS, PCT, RES, SHIFT, STEP, core, load, vc


def write(name, rows):
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    assert json.loads((RES / "criteria_control.json").read_text())["written_before_running"]
    start = datetime.now()
    with open(RES / "length_curves.csv") as f:
        joined = {(r["image"], float(r["length_um"])): r for r in csv.DictReader(f)
                  if r["joining"] == "joined"}
    pieces, rows, width = [], [], {}
    for n in vc.TRAIN:
        annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
        mask, img, _, px = load(annot, clean)
        polys = vc.skeleton_polylines(mask)
        r = core.measure_lines(img, px, polys)
        name, full = f"TEM {n}", r["median_sep_nm"]
        pos = r["pos_um"] * 1000
        brk = np.r_[True, (np.diff(r["line"]) != 0) | (np.diff(pos) > 1.5 * STEP)]
        piece = np.cumsum(brk)
        for i, p in enumerate(polys):
            pieces.append(dict(image=name, piece=i + 1,
                               length_um=round(float(core.arc_length(p)[-1] * px / 1000), 3),
                               positions=int((r["line"] == i).sum())))
        for L in LENGTHS:
            k = int(round(L * 1000 / STEP))
            m = tl.windows(r["used"], r["sep_nm"], piece, k, True)
            row = dict(image=name, px_nm=round(px, 4), length_um=L, can_supply=bool(len(m)),
                       n_substretches=len(m))
            p = np.percentile(m, PCT) if len(m) else [np.nan] * 5
            row.update({f"p{q}": round(float(v), 2) for q, v in zip(PCT, p)},
                       full_median_nm=round(full, 2))
            rows.append(row)
            j = joined[(name, L)]
            width[(n, L)] = (float(j["p95"]) - float(j["p5"]),
                             float(p[-1] - p[0]) if len(m) else np.nan, len(m),
                             float(j["p5"]) - full, float(j["p95"]) - full,
                             float(p[0] - full), float(p[-1] - full))
    write("within_piece_curves.csv", rows)
    write("piece_lengths.csv", pieces)

    for L in LENGTHS:
        have = [n for n in vc.TRAIN if width[(n, L)][2]]
        print(f"L={L}: {len(have)}/5 images; " + "  ".join(
            f"{n}: {width[(n, L)][0]:.0f}->{width[(n, L)][1]:.0f} ({width[(n, L)][2]})"
            for n in have))
    narrower = {n: 1 - width[(n, 4.0)][1] / width[(n, 4.0)][0] for n in vc.TRAIN
                if width[(n, 4.0)][2]}
    fired = sum(v > 0.30 for v in narrower.values()) >= 3
    out = dict(G9_fires=bool(fired), narrower_at_4um={n: round(float(v), 3)
                                                     for n, v in narrower.items()})
    (RES / "results_control.json").write_text(json.dumps(out, indent=1))
    print(out)

    blue, orange, muted = "#2a78d6", "#eb6834", "#52514e"
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), facecolor="#fcfcfb", sharey=True, sharex=True)
    for ax, n in zip(axes.flat, ["17", "26", "11", "28", "38"]):
        for cols, colour, label in (((3, 4), blue, "pieces joined end to end"),
                                    ((5, 6), orange, "within one piece only")):
            x = [L for L in LENGTHS if width[(n, L)][2]]
            for c in cols:
                ax.plot(x, [width[(n, L)][c] for L in x], color=colour, marker="o", ms=4, lw=1.8,
                        label=label if c == cols[0] else None,
                        ls="-" if colour == blue else "--")
        few = [L for L in LENGTHS if 0 < width[(n, L)][2] < 10]
        for L in few:
            ax.text(L, width[(n, L)][6] + 4, f"n={width[(n, L)][2]}", color=orange, fontsize=8,
                    ha="center")
        ax.axhspan(-5, 5, color="#e4e3df")
        ax.set_title(f"TEM {n} ({'3.38' if n in ('17', '26') else '5.51'} nm/px)", loc="left",
                     fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_xlabel("traced length (µm, log scale)")
        ax.tick_params(labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    for ax in axes[:, 0]:
        ax.set_ylabel("5th and 95th percentile\nminus whole-line median (nm)")
    last = axes.flat[-1]
    last.set_axis_off()
    last.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper left", frameon=False)
    last.text(0, 0.65, "Each pair of curves is the 5th to 95th percentile\nof sub-stretch medians; "
              "grey: ±5 nm.\nn: windows available, shown when under 10.\nSub-stretches overlap "
              "and are not independent\nsamples; these are not confidence intervals.\nOne expert "
              "line per image: 5 membranes, not\n5 patients. Pixel-size groups are never pooled.",
              va="top", fontsize=9, color=muted, transform=last.transAxes)
    fig.tight_layout()
    fig.savefig(RES / "figure23b_within_piece.png", dpi=150)
    plt.close(fig)
    print(f"start {start:%H:%M:%S} end {datetime.now():%H:%M:%S}")


if __name__ == "__main__":
    main()
