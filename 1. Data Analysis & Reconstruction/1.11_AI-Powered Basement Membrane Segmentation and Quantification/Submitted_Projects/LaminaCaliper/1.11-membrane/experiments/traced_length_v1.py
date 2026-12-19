"""How the median SEPARATION depends on the traced length, along the expert lines (TRAIN only).

Usage: python traced_length_v1.py     (no random numbers, so no seed)
Criteria (written first): results/traced_length/criteria_length.json
"""
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import core                                                     # noqa: E402
import verify_core as vc                                        # noqa: E402
from profile_all import CASES, load                             # noqa: E402
from profile_check import OUT                                   # noqa: E402

RES = OUT / "traced_length"
LENGTHS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
STEP, SHIFT, BAR = 25.0, 10, 5.0
REFERENCE = {"11": 124.38, "17": 115.36, "26": 111.4, "28": 166.76, "38": 124.07}
PCT = [5, 25, 50, 75, 95]


def windows(used, sep, piece, n, within):
    out = []
    groups = [np.flatnonzero(piece == p) for p in np.unique(piece)] if within \
        else [np.arange(len(used))]
    for g in groups:
        for a in range(0, len(g) - n + 1, SHIFT):
            w = g[a:a + n]
            if used[w].any():
                out.append(np.median(sep[w][used[w]]))
    return np.array(out)


def main():
    crit = json.loads((RES / "criteria_length.json").read_text())
    assert crit["written_before_running"]
    start = datetime.now()
    rows, data = [], {}
    for n in vc.TRAIN:
        annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
        mask, img, _, px = load(annot, clean)
        r = core.measure_lines(img, px, vc.skeleton_polylines(mask))
        full = r["median_sep_nm"]
        assert abs(full - REFERENCE[n]) < 0.1, (n, full)
        total = len(r["used"])
        full_um = total * STEP / 1000
        data[n] = dict(px=px, full=full, full_um=full_um, curves={})
        for within in (False, True):
            curve = []
            for L in LENGTHS:
                k = int(round(L * 1000 / STEP))
                if k >= total:
                    continue
                m = windows(r["used"], r["sep_nm"], r["line"], k, within)
                if not len(m):
                    continue
                p = np.percentile(m, PCT)
                curve.append((L, len(m), p))
                rows.append(dict(image=f"TEM {n}", px_nm=round(px, 4),
                                 joining="within one piece" if within else "joined",
                                 length_um=L, n_substretches=len(m),
                                 **{f"p{q}": round(float(v), 2) for q, v in zip(PCT, p)},
                                 full_median_nm=round(full, 2)))
            ok = [L for L, _, p in curve if p[0] >= full - BAR and p[-1] <= full + BAR]
            answer = ok[0] if ok else None
            holds = bool(ok) and all(L in ok for L, _, _ in curve if L >= answer)
            data[n]["curves"][within] = dict(curve=curve, answer=answer, holds=holds,
                                             overlap=bool(ok) and answer > full_um / 2)
        rows.append(dict(image=f"TEM {n}", px_nm=round(px, 4), joining="joined",
                         length_um=round(full_um, 3), n_substretches=1,
                         **{f"p{q}": round(full, 2) for q in PCT}, full_median_nm=round(full, 2)))

    with open(RES / "length_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    figure(data)
    for n, d in data.items():
        for within, c in d["curves"].items():
            last = c["curve"][-1]
            print(f"TEM {n} {'within' if within else 'joined'}: full {d['full']:.1f} nm, "
                  f"{d['full_um']:.1f} um; answer {c['answer']} holds={c['holds']} "
                  f"overlap={c['overlap']}; "
                  + " ".join(f"{L}:{p[0] - d['full']:+.0f}/{p[-1] - d['full']:+.0f}({m})"
                             for L, m, p in c["curve"]))
    sha = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()[:16]
    print(f"start {start:%H:%M:%S} end {datetime.now():%H:%M:%S} core.py sha256 {sha}")


def figure(data):
    blue, ink, muted = "#2a78d6", "#0b0b0b", "#52514e"
    order = ["17", "26", "11", "28", "38"]
    lo = min(min(p[0] for _, _, p in d["curves"][False]["curve"]) for d in data.values())
    hi = max(max(p[-1] for _, _, p in d["curves"][False]["curve"]) for d in data.values())
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.4), facecolor="#fcfcfb", sharey=True)
    for ax, n in zip(axes.flat, order):
        d, c = data[n], data[n]["curves"][False]
        x = [L for L, _, _ in c["curve"]] + [d["full_um"]]
        p = np.array([p for _, _, p in c["curve"]] + [[d["full"]] * 5])
        ax.axhspan(d["full"] - BAR, d["full"] + BAR, color="#e4e3df")
        ax.fill_between(x, p[:, 0], p[:, 4], color=blue, alpha=0.18, lw=0,
                        label="5th to 95th percentile")
        ax.fill_between(x, p[:, 1], p[:, 3], color=blue, alpha=0.35, lw=0,
                        label="25th to 75th")
        ax.plot(x, p[:, 2], color=blue, lw=2, marker="o", ms=4, label="50th")
        ax.axhline(d["full"], color=ink, lw=1.2, label="whole expert line (grey: ±5 nm)")
        if c["answer"] is None:
            note = "±5 nm not reached below the whole line"
        else:
            ax.axvline(c["answer"], color=ink, lw=1, ls="--")
            note = f"±5 nm from {c['answer']:g} µm" + (" (overlap: not informative)"
                                                        if c["overlap"] else "")
        ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top", fontsize=9)
        ax.set_title(f"TEM {n} ({d['px']:.2f} nm/px): {d['full']:.0f} nm on "
                     f"{d['full_um']:.1f} µm", loc="left", fontsize=10)
        ax.set_xscale("log")
        ticks = [0.5, 1, 2, 4, 8, 16, 32]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(0.45, 36)
        ax.set_ylim(lo - 10, hi + 25)
        ax.set_xlabel("traced length (µm, log scale)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    for ax in axes[:, 0]:
        ax.set_ylabel("median SEPARATION (nm)")
    last = axes.flat[-1]
    last.set_axis_off()
    last.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper left", frameon=False)
    last.text(0, 0.45, "Sub-stretches of one line overlap and are not\nindependent samples: the "
              "bands show what tracing\na different part of this membrane might give;\nthey are "
              "not confidence intervals.\nOne expert line per image: n = 5 membranes, not\n"
              "5 patients. Pieces of a line are joined end to end.\nThe bands narrow near the "
              "whole length by\nconstruction. Pixel-size groups are never pooled.\nTop row "
              "17 and 26: 3.38 nm.", va="top", fontsize=9, color=muted, transform=last.transAxes)
    fig.tight_layout()
    fig.savefig(RES / "figure23_traced_length.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
