"""Does the expert's mask width go with real structure? (G10, criteria written first.)

Usage: python narrow_wide_v1.py      (seed 0 for the chance-level draws)
Part 1 regenerates profile_all.csv and narrow_vs_wide.png into results/figures_final/.
"""
import contextlib
import csv
import io
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import profile_all as pa
import separation as sep
from profile_check import OUT

SEED, N_NULL, BAR = 0, 2000, 20.0
TRAIN = ["11", "17", "26", "28", "38"]
GROUPS = {"3.38": ["17", "26", "44", "46"], "5.51": ["11", "28", "38", "39"]}
G = sep.GRID
RES = OUT / "figures_final"


def troughs(P):
    m = P.mean(0)
    iL = int(np.argmin(np.where((G >= -150) & (G <= -10), m, np.inf)))
    iR = int(np.argmin(np.where((G >= 10) & (G <= 150), m, np.inf)))
    top = m[iL:iR + 1].max()
    edge = G[iL] in (-150, -10) or G[iR] in (10, 150)
    return dict(left_nm=float(G[iL]), right_nm=float(G[iR]), separation_nm=float(G[iR] - G[iL]),
                depth_left=float(top - m[iL]), depth_right=float(top - m[iR]), on_border=bool(edge))


def thirds(width):
    order = np.argsort(width, kind="stable")
    n = len(width) // 3
    return order[:n], order[-n:]


def regenerate():
    """Run the unchanged profile_all with its outputs sent to a temporary folder."""
    tmp, real = Path(tempfile.mkdtemp()), pa.OUT
    pa.OUT = tmp
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pa.main()
    pa.OUT = real
    for f in ("narrow_vs_wide.png", "profile_all.csv"):
        shutil.copy(tmp / f, RES / f)
    print("\n".join(x for x in buf.getvalue().splitlines()
                    if x.startswith(("narrowest", "widest", "all", "=== pooled", "centre darker",
                                     "  of these"))))
    with open(real / "profile_all.csv") as a, open(RES / "profile_all.csv") as b:
        old = {r["image"]: r for r in csv.DictReader(a)}
        new = {r["image"]: r for r in csv.DictReader(b)}
    moved = {}
    for k in old:
        for col, v in old[k].items():
            if col != "image" and new[k][col] != v:
                moved.setdefault(col, []).append(abs(float(new[k][col]) - float(v)))
    for col, d in moved.items():
        print(f"profile_all.csv moved: {col}: {len(d)} of {len(old)} rows, max {max(d):.2f}")
    print("columns that did not move:", [c for c in next(iter(old.values()))
                                         if c != "image" and c not in moved])


def load_case(case):
    with contextlib.redirect_stdout(io.StringIO()):
        d = pa.analyse(*case)
    P = np.array([np.interp(G, d["t_nm"], p) for p in d["stack"]])
    # per-profile SEPARATION, rule (b), at the same positions (report only)
    sep.RULE = "b"
    rows = sep.analyse(*case)[0]
    mask, _, _, px = pa.load(*case[1:])
    from profile_check import trace_segments, pick_points, run_profiles
    seg, _ = trace_segments(skeletonize(mask))
    picks, _ = pick_points(seg, mask.shape)
    _, img, _, _ = pa.load(*case[1:])
    old_rows, _, _ = run_profiles(img, mask, px, seg, picks, ndi.distance_transform_edt(mask))
    used = np.array([r["reason"] == "" for r in old_rows])
    s = np.array([r["sep"] if r["readable"] else np.nan for r in rows])[used]
    assert len(s) == len(P)
    return dict(name=case[0].split()[1], px=d["px"], P=P, w=d["mw"], sep=s)


def main():
    crit = json.loads((RES / "criteria_narrow_wide.json").read_text())
    assert crit["written_before_running"]
    start = datetime.now()
    regenerate()
    data = {c["name"]: c for c in (load_case(x) for x in pa.CASES)}

    rows = []

    def add(label, px, P, w, s):
        for third, idx in zip(("narrow", "wide"), thirds(w)):
            t = troughs(P[idx])
            v = s[idx][np.isfinite(s[idx])]
            rows.append(dict(analysis="a pooled" if label.startswith("group") else "b per image",
                             image=label, px_nm=round(px, 2), third=third, n_positions=len(idx),
                             mask_width_median_nm=round(float(np.median(w[idx])), 1), **t,
                             per_profile_median_sep_nm=round(float(np.median(v)), 1),
                             per_profile_n=len(v)))

    for n in TRAIN:
        d = data[n]
        add(f"TEM {n}", d["px"], d["P"], d["w"], d["sep"])
    for g, names in GROUPS.items():
        add(f"group {g}", float(g), np.vstack([data[n]["P"] for n in names]),
            np.concatenate([data[n]["w"] for n in names]),
            np.concatenate([data[n]["sep"] for n in names]))

    with open(RES / "narrow_wide_by_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    by = {(r["image"], r["third"]): r for r in rows}
    diff = {n: by[(f"TEM {n}", "wide")]["separation_nm"] - by[(f"TEM {n}", "narrow")]["separation_nm"]
            for n in TRAIN}
    fired = sum(v > BAR for v in diff.values()) >= 3

    rng = np.random.default_rng(SEED)
    hits, per = 0, {n: 0 for n in TRAIN}
    for _ in range(N_NULL):
        over = 0
        for n in TRAIN:
            d = data[n]
            w = np.roll(d["w"], rng.integers(1, len(d["w"])))
            a, b = thirds(w)
            x = troughs(d["P"][b])["separation_nm"] - troughs(d["P"][a])["separation_nm"]
            over += x > BAR
            per[n] += x > BAR
        hits += over >= 3

    widths = {n: float(np.median(data[n]["w"])) for n in data}
    out = dict(G10_fires=bool(fired), difference_nm=diff,
               images_over_20nm=[n for n, v in diff.items() if v > BAR],
               chance_G10_fires=hits / N_NULL,
               chance_image_over_20nm={n: per[n] / N_NULL for n in TRAIN},
               median_width_used_profiles_nm=widths)
    (RES / "results_narrow_wide.json").write_text(json.dumps(out, indent=1))
    figure(data, by)
    for r in rows:
        print(f"{r['image']:10s} {r['third']:6s} n={r['n_positions']:3d} width {r['mask_width_median_nm']:5.0f} "
              f"| {r['left_nm']:+4.0f} {r['right_nm']:+4.0f} sep {r['separation_nm']:3.0f} depth "
              f"{r['depth_left']:.1f}/{r['depth_right']:.1f}{' BORDER' if r['on_border'] else ''} "
              f"| per-profile {r['per_profile_median_sep_nm']:.0f} (n={r['per_profile_n']})")
    print(json.dumps(out))
    print(f"start {start:%H:%M:%S} end {datetime.now():%H:%M:%S} seed {SEED}")


def figure(data, by):
    blue, orange, ink = "#2a78d6", "#eb6834", "#0b0b0b"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), facecolor="#fcfcfb")
    for ax, n in zip(axes.flat, ["17", "26", "11", "28", "38"]):
        d = data[n]
        for third, idx, colour, ls in (("narrow", thirds(d["w"])[0], blue, "-"),
                                       ("wide", thirds(d["w"])[1], orange, "--")):
            r = by[(f"TEM {n}", third)]
            m = d["P"][idx].mean(0)
            ax.plot(G, m, color=colour, ls=ls, lw=2,
                    label=f"{third} third ({r['mask_width_median_nm']:.0f} nm): "
                          f"troughs {r['separation_nm']:.0f} nm apart")
            for x in (r["left_nm"], r["right_nm"]):
                ax.plot(x, np.interp(x, G, m), "v", color=colour, ms=8)
        ax.set_title(f"TEM {n} ({d['px']:.2f} nm/px)", loc="left", fontsize=10)
        ax.set_xlim(-200, 200)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.45 * (hi - lo), hi)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax.set_xlabel("position across the membrane (nm)")
        ax.set_ylabel("mean grey level")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    last = axes.flat[-1]
    last.set_axis_off()
    last.text(0, 0.95, "Within one image: places where the doctor's\nmarking is narrowest (blue) "
              "and widest (orange).\nTriangles: deepest point on each side.\nOne image each; a "
              "third is about 45 to 60\nneighbouring places, not independent samples.\nTop: 17 and "
              "26 are 3.38 nm/px; 11 starts\nthe 5.51 nm/px images.", va="top", fontsize=9.5,
              color=ink, transform=last.transAxes)
    fig.tight_layout()
    fig.savefig(RES / "narrow_wide_by_image.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
