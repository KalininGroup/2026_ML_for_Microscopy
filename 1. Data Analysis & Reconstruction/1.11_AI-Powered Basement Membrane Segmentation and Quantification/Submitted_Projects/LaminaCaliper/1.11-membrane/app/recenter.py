"""Experiment: move the drawn line halfway between the two found dark lines and
measure again with the same rule. Does the median stop depending on the drawing?

Usage: python recenter.py [--smoke]
Criteria: results/app_core/recenter_criteria.json (written before the first run).
The measurement rule is untouched; only the line handed to core.py changes.
"""
import csv
import json
import sys
import time
from datetime import date

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core
import synth_image as si
import verify_core as vc
from profile_all import CASES, load
from profile_check import OUT

WINDOW_NM, PASSES = 300, 2
RES = OUT / "app_core"
FIG = OUT / "figures_final" / "16_app_recenter.png"
INPUTS = ["skeleton"] + vc.VARIANTS
GATED = ["shift+25", "shift-25", "shift+50", "shift-50", "thin200_jitter25"]


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(RES / "recenter.log", "a") as f:
        f.write(line + "\n")


def normals(path):
    """Unit normals with a consistent sign along a densely sampled (x, y) line."""
    return vc.shift(path, 1.0) - path


def recentred(polys, r, px):
    out = []
    half = WINDOW_NM / 2 / px                                   # half window, pixels
    for li, poly in enumerate(polys):
        dense = vc.resample(poly, 1.0)
        s, n = core.arc_length(dense), normals(dense)
        sel = np.flatnonzero((r["line"] == li) & r["used"])
        if len(sel) == 0:
            out.append(dense)                                   # nothing to go by
            continue
        j = np.array([np.argmin(np.hypot(*(dense - xy).T)) for xy in r["xy"][sel]])
        d = np.einsum("ij,ij->i", r["mid_xy"][sel] - r["xy"][sel], n[j])   # pixels
        order = np.argsort(s[j])
        sj, d = s[j][order], d[order]
        smooth = np.array([np.median(d[np.abs(sj - v) <= half]) for v in sj])
        out.append(dense + np.interp(s, sj, smooth)[:, None] * n)
    return out


def passes(img, px, polys):
    """[drawn line, after 1 pass, after 2 passes] -> measure_lines results."""
    res = [core.measure_lines(img, px, polys)]
    for _ in range(PASSES):
        polys = recentred(polys, res[-1], px)
        res.append(core.measure_lines(img, px, polys))
    return res


def row(dataset, image, px, variant, k, r, truth=None):
    out = dict(dataset=dataset, image=image, px_nm_native=round(float(px), 4), input=variant,
               passes=k, median_sep_nm=r["median_sep_nm"], iqr_nm=r["iqr_nm"],
               n_used=r["n_used"], n_rejected=r["n_rejected"],
               rejected_pct=100 * r["n_rejected"] / len(r["used"]),
               median_abs_error_nm=np.nan)
    if truth is not None:
        _, s = si.signed(truth, (r["xy"] + 0.5) * px)
        gap = np.array([any(a - 20 <= v <= b + 20 for a, b in truth["gaps"]) for v in s])
        ok = r["used"] & ~gap
        out["median_abs_error_nm"] = float(np.median(np.abs(
            r["sep_nm"][ok] - si.S_of(s[ok], truth["L"]))))
    return out


def run_image(dataset, image, img, px, polys, truth=None):
    rng = np.random.default_rng(vc.SEED)
    rows = []
    for v in INPUTS:
        start = polys if v == "skeleton" else vc.perturb(polys, v, px, rng)
        res = passes(img, px, start)
        rows += [row(dataset, image, px, v, k, r, truth) for k, r in enumerate(res)]
        log(f"{image} {px:.2f} {v}: median " + " -> ".join(f"{r['median_sep_nm']:.1f}" for r in res)
            + (" | err " + " -> ".join(f"{x['median_abs_error_nm']:.2f}" for x in rows[-3:])
               if truth is not None else ""))
    return rows


def case(n):
    annot, clean = [(a, c) for nm, a, c in CASES if nm == f"TEM {n}"][0]
    mask, img, _, px = load(annot, clean)
    return img, float(px), vc.skeleton_polylines(mask)


def smoke():
    img, px, polys = case("17")
    short = [vc.resample(polys[0], 1.0)[:int(125 / px) + 2]]
    t = time.time()
    for d in (0, 25):
        start = [vc.shift(short[0], d / px)]
        res = passes(img, px, start)
        off = [np.nanmedian(np.hypot(*(r["mid_xy"] - r["xy"]).T)) * px for r in res]
        log(f"smoke shift {d}: median |line-to-midpoint| nm = {np.round(off, 1)}; "
            f"used = {[r['n_used'] for r in res]}")
    log(f"smoke done in {time.time() - t:.1f}s")


def figure(rows):
    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    get = {(x["dataset"], x["image"], x["px_nm_native"], x["input"], x["passes"]): x for x in rows}
    labels = ["shift\n+25", "shift\n-25", "shift\n+50", "shift\n-50", "1 vertex\nper 2 µm",
              "every\n200 nm", "200 nm\n+jitter"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, facecolor="#fcfcfb")
    x = np.arange(len(vc.VARIANTS))
    for ax, px, title in ((axes[0], 3.377, "A. TEM 17, 26 (3.38 nm/px)"),
                          (axes[1], 5.5103, "B. TEM 11, 28, 38 (5.51 nm/px)")):
        images = sorted({r["image"] for r in rows
                         if r["dataset"] == "real" and abs(r["px_nm_native"] - px) < 0.01})
        for k, colour, marker, dx, lab in ((0, orange, "x", -0.15, "line as drawn"),
                                           (1, blue, "o", 0.15, "moved to midpoint (1 pass)")):
            for i, v in enumerate(vc.VARIANTS):
                vals = []
                for im in images:
                    p = next(r for r in rows if r["image"] == im and r["dataset"] == "real"
                             and r["input"] == v and r["passes"] == k)
                    base = next(r for r in rows if r["image"] == im and r["dataset"] == "real"
                                and r["input"] == "skeleton" and r["passes"] == k)
                    vals.append(p["median_sep_nm"] - base["median_sep_nm"])
                ax.plot(np.full(len(vals), i + dx), vals, marker, color=colour, ms=6,
                        label=lab if i == 0 else None)
        ax.axhspan(-5, 5, color=muted, alpha=0.12, lw=0, label="±5 nm")
        ax.axhline(0, color=muted, lw=0.8)
        ax.set_ylabel("change of median\nSEPARATION (nm)")
        ax.set_title(title, loc="left")
    ax = axes[2]
    for px, ls in ((3.38, "-"), (5.51, "--")):
        for k, colour, marker in ((0, orange, "x"), (1, blue, "o")):
            vals = [next(r for r in rows if r["dataset"] == "synthetic" and r["input"] == v
                         and r["passes"] == k and abs(r["px_nm_native"] - px) < 0.01)
                    ["median_abs_error_nm"] for v in vc.VARIANTS]
            ax.plot(x, vals, marker, ls=ls, color=colour, lw=1.5,
                    label=f"{'as drawn' if k == 0 else 'moved'}, {px} nm/px")
    ax.set_yscale("log")
    ax.set_ylabel("median |error| (nm, log)")
    ax.set_title("C. Synthetic image with known answer: error of single positions", loc="left")
    ax.set_xticks(x, labels)
    ax.set_xlabel("how the drawn line was disturbed")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#fcfcfb")
        ax.legend(frameon=False, fontsize=8, ncol=4 if ax is not axes[2] else 2, loc="upper right")
    fig.suptitle("Does moving the line between the two dark lines make SEPARATION robust?",
                 color=ink)
    fig.tight_layout()
    fig.savefig(FIG, dpi=170)
    plt.close(fig)


def main():
    log(f"start args={sys.argv[1:]} seed={vc.SEED} version={core.VERSION} window={WINDOW_NM}")
    if "--smoke" in sys.argv:
        return smoke()
    rows = []
    for n in vc.TRAIN:
        img, px, polys = case(n)
        rows += run_image("real", f"TEM {n}", img, px, polys)
    truth = si.build_truth()
    for px in (3.38, 5.51):
        img, mask = si.render(truth, px)
        rows += run_image("synthetic", "synthetic", img, px, vc.skeleton_polylines(mask), truth)

    # the unchanged measurement must reproduce the earlier verification exactly
    with open(RES / "verify_core.csv") as f:
        old = list(csv.DictReader(line for line in f if not line.startswith("#")))
    real = {(r["image"], r["input"]): r for r in rows if r["dataset"] == "real" and r["passes"] == 0}
    for o in old:
        base = real[o["image"], "skeleton"]["median_sep_nm"]
        assert abs(base - float(o["median_sep_nm"])) < 0.006, o["image"]
        for v in vc.VARIANTS:
            d = real[o["image"], v]["median_sep_nm"] - base
            assert abs(d - float(o[f"g6_{v}_delta_nm"])) < 0.006, (o["image"], v)

    ref = {f"TEM {n}": float(np.median([float(x["sep"]) for x in v if x["readable"] == "True"]))
           for n, v in vc.reference().items()}
    one = {(r["dataset"], r["image"], r["px_nm_native"], r["input"]): r
           for r in rows if r["passes"] == 1}
    r1 = all(r["median_abs_error_nm"] <= r["px_nm_native"] for r in one.values()
             if r["dataset"] == "synthetic" and r["input"] in ["skeleton"] + GATED)
    base = {k[1]: r for k, r in one.items() if k[0] == "real" and k[3] == "skeleton"}
    r2_counts = {v: sum(abs(r["median_sep_nm"] - base[k[1]]["median_sep_nm"]) <= 5
                        for k, r in one.items() if k[0] == "real" and k[3] == v) for v in GATED}
    r3_diff = {im: r["median_sep_nm"] - ref[im] for im, r in base.items()}
    gates = dict(R1=bool(r1), R2=all(c >= 4 for c in r2_counts.values()),
                 R3=sum(abs(d) <= 5 for d in r3_diff.values()) >= 4)

    head = [
        "LaminaCaliper recentring experiment; TRAIN images and synthetic image",
        f"date: {date.today().isoformat()}; core version: {core.VERSION}; seed: {vc.SEED}",
        "files: data/NOMAD/TEM_nxs_files (clean image, expert mask); synthetic: synth_image.py",
        "pixel size: column px_nm_native, nm; source: axis_i of the NeXus image dataset "
        "(synthetic: set when rendered)",
        f"parameters: rule=separation.py (b); step_nm=25; window_nm={WINDOW_NM}; passes 0 = line "
        "as drawn, 1 = primary, 2 = reported only",
        "profiles 25 nm apart are NOT independent samples; median and IQR only",
        core.CONVENTION,
        "median_abs_error_nm: synthetic only, against the true distance, gaps excluded",
        "grouped by dataset and pixel size; never pooled",
    ]
    rows.sort(key=lambda r: (r["dataset"], r["px_nm_native"], r["image"]))
    with open(RES / "recenter.csv", "w", newline="") as f:
        f.write("".join(f"# {h}\n" for h in head))
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.2f}" if isinstance(v, float) and k != "px_nm_native" else v
                        for k, v in r.items()})
    with open(RES / "recenter_results.json", "w") as f:
        json.dump(dict(gates=gates, r2_images_within_5nm=r2_counts,
                       r3_difference_from_existing_nm=r3_diff,
                       baseline_reproduces_verify_core=True), f, indent=1)
    figure(rows)
    log(f"gates {gates} r2={r2_counts} r3={ {k: round(v, 1) for k, v in r3_diff.items()} }")
    log(f"end; outputs: {RES}/recenter.csv, recenter_results.json, {FIG}")


if __name__ == "__main__":
    main()
