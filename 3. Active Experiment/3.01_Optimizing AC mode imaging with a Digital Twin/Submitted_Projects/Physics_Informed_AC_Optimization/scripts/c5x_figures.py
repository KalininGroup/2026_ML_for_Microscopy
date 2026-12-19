"""Challenge 5 figures from saved data and the offline / blind results.

  py -3.14 scripts/c5x_figures.py   -> results/c5x/figures/*.png

Measured values: markers; calibration curves (fits): lines; intervals: bars/bands;
extrapolation is never drawn.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from afmac.c5x import calib, data, geometry, models  # noqa: E402

C5 = ROOT / "results" / "c5x"
OFF = C5 / "offline"
FIG = C5 / "figures"
FAM_COL = {"flat": "#1b9e77", "lamellar": "#d95f02", "sinusoidal": "#7570b3", "stiffsoft": "#e7298a",
           "blazed": "#66a61e", "TipCheck": "#e6ab02", "unknown": "k"}
ALG_COL = {"A": "#e41a1c", "B": "#377eb8", "C": "#4daf4a", "D": "#984ea3", "D_rf": "#a65628", "D_gbr": "#f781bf",
           "E": "#ff7f00"}


def rcsv(name):
    p = OFF / f"{name}.csv"
    if not p.exists():
        return []
    rows = list(csv.DictReader(open(p, encoding="utf8")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)


def fig_force_vs_radius(recs):
    op = [r for r in recs if (r["probe"], r["A0_nm"], r["r"]) == ("AC240", 4.0, 0.5)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for s in sorted({r["sample"] for r in op}):
        rr = sorted([r for r in op if r["sample"] == s], key=lambda r: r["label"]["R_nm"])
        fam = rr[0]["family"]
        R = [r["label"]["R_nm"] for r in rr]
        F = [np.median(r["agg"]["line_meds"]) for r in rr]
        ls = ":" if rr[0]["source"] == "table" else "-"
        ax[0].plot(R, F, ls, marker="o", ms=3, color=FAM_COL.get(fam, "k"), lw=0.8,
                   label=f"{s} ({rr[0]['rough_set_nm']:.1f} nm rms)")
        lo = [R_ for R_, r in zip(R, rr) if R_ <= 12]
        ax[1].plot(lo, [f for R_, f in zip(R, F) if R_ <= 12], ls, marker="o", ms=3, color=FAM_COL.get(fam, "k"), lw=0.8)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("tip radius R (nm, calibration label)")
        a.set_ylabel("median MinForce of settled lines (nN)")
    ax[0].set_title("AC240, A0 4 nm, r 0.5: all calibration samples (dotted: deployed-table samples)", fontsize=8)
    ax[1].set_title("small tips: sample dependence (colour = family)", fontsize=8)
    ax[0].legend(fontsize=5, ncol=2)
    save(fig, "force_vs_radius.png")


def fig_probes_and_ops(recs):
    by = {}
    for r in recs:
        by.setdefault((r["probe"], r["A0_nm"], r["r"]), []).append(r)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (probe, A0, rr_), rr in sorted(by.items()):
        ok = [r for r in rr if r["family"] == "flat"] or rr
        Rs = sorted({r["label"]["R_nm"] for r in ok})
        if len(Rs) < 4:
            continue
        F = [np.median([np.median(r["agg"]["line_meds"]) for r in ok if r["label"]["R_nm"] == R]) for R in Rs]
        a = ax[0] if probe == "AC240" else ax[1]
        a.plot(Rs, F, "o-", ms=3, label=f"A0 {A0:g} nm, r {rr_:g} ({len({r['sample'] for r in ok})} flat samples)")
    for a, t in zip(ax, ("AC240", "AC160")):
        a.set_xscale("log")
        a.set_title(t, fontsize=9)
        a.set_xlabel("tip radius (nm)")
        a.set_ylabel("MinForce (nN), flat samples")
        a.legend(fontsize=6)
    save(fig, "operating_points.png")


def fig_sensitivity():
    rows = rcsv("sensitivity")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = sorted({(r["probe"], r["A0"], r["r"]) for r in rows})
    for k in keys:
        rr = [r for r in rows if (r["probe"], r["A0"], r["r"]) == k]
        ax.loglog([r["R"] for r in rr], [max(r["slope"], 1e-3) for r in rr], "o-", ms=3,
                  label=f"{k[0]} A0 {k[1]:g} r {k[2]:g} (n={int(rr[0]['n_samples'])})")
    ax.set_xlabel("tip radius (nm)")
    ax.set_ylabel("sensitivity d|F|/d ln R (nN per e-fold)")
    ax.legend(fontsize=6)
    ax.set_title("Calibration sensitivity; sigma_lnR = sigma_F / sensitivity", fontsize=8)
    save(fig, "sensitivity.png")


def fig_states(recs):
    big = [r for r in recs if r["probe"] == "AC240" and r["A0_nm"] == 4.0 and r["label"]["R_nm"] >= 50]
    if not big:
        return
    fig, ax = plt.subplots(figsize=(7, 3.5))
    Rs = sorted({r["label"]["R_nm"] for r in big})
    for i, R in enumerate(Rs):
        v = np.concatenate([r["agg"]["line_meds"] for r in big if r["label"]["R_nm"] == R])
        ax.scatter(np.full(v.size, i) + np.random.default_rng(i).uniform(-0.25, 0.25, v.size), v, s=6)
    ax.set_xticks(range(len(Rs)))
    ax.set_xticklabels([f"{R:g}" for R in Rs])
    ax.set_xlabel("tip radius (nm)")
    ax.set_ylabel("per-line median MinForce (nN)")
    ax.set_title("Large tips: two adhesion states (meniscus vs none), every line of every sample", fontsize=8)
    save(fig, "adhesion_states.png")


def fig_cv():
    rows = rcsv("cv_predictions")
    if not rows:
        return
    algos = [a for a in ("A", "B", "C", "D", "E") if any(r["algo"] == a for r in rows)]
    fig, axs = plt.subplots(2, len(algos), figsize=(3.2 * len(algos), 6.4), squeeze=False)
    for j, a in enumerate(algos):
        rr = [r for r in rows if r["algo"] == a and r["scheme"] == "sample"]
        R = np.array([r["R"] for r in rr])
        E = np.array([r["est"] for r in rr])
        lo = np.array([r["lo"] for r in rr])
        hi = np.array([r["hi"] for r in rr])
        c = [FAM_COL.get(r["family"], "k") for r in rr]
        axs[0][j].errorbar(R, E, yerr=[np.clip(E - lo, 0, None), np.clip(hi - E, 0, None)], fmt="none", ecolor="0.7", lw=0.6)
        axs[0][j].scatter(R, E, c=c, s=8)
        axs[0][j].plot([1, 200], [1, 200], "k-", lw=0.6)
        axs[0][j].set_xscale("log")
        axs[0][j].set_yscale("log")
        axs[0][j].set_title(f"{a}: leave-one-sample-out", fontsize=9)
        axs[0][j].set_xlabel("true radius (nm)")
        axs[1][j].scatter(R, 100 * (E / R - 1), c=c, s=8)
        axs[1][j].axhline(0, color="k", lw=0.6)
        axs[1][j].set_xscale("log")
        axs[1][j].set_ylim(-100, 150)
        axs[1][j].set_xlabel("true radius (nm)")
    axs[0][0].set_ylabel("estimated radius (nm)")
    axs[1][0].set_ylabel("relative error (%)")
    save(fig, "cv_est_vs_true.png")
    # error vs measured roughness (raw conditions)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a in algos:
        rr = [r for r in rows if r["algo"] == a and r["scheme"] == "sample" and isinstance(r["rough_meas"], float)
              and r["R"] < 10]
        if rr:
            ax[0].scatter([r["rough_meas"] for r in rr], [100 * (r["est"] / r["R"] - 1) for r in rr], s=10,
                          color=ALG_COL[a], label=a)
            ax[1].scatter([r["rough_set"] for r in rr], [100 * (r["est"] / r["R"] - 1) for r in rr], s=10, color=ALG_COL[a])
    ax[0].set_xlabel("measured local roughness (nm, Height pixel differences)")
    ax[1].set_xlabel("set roughness rms (nm; label, for diagnosis only)")
    for x in ax:
        x.axhline(0, color="k", lw=0.6)
        x.set_ylabel("relative error (%), tips < 10 nm")
    ax[0].legend(fontsize=7)
    save(fig, "error_vs_roughness.png")
    # model comparison
    S = json.loads((OFF / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 3.6))
    schemes = ("sample", "family", "radius", "sample+radius")
    names = [k for k in S["cv"]]
    al = sorted({k.split("/")[0] for k in names}, key=lambda x: "A B C D D_rf D_gbr E".split().index(x))
    w = 0.8 / len(al)
    for i, a in enumerate(al):
        v = [S["cv"].get(f"{a}/{s}", {}).get("all", {}).get("MdAPE", np.nan) for s in schemes]
        wv = [S["cv"].get(f"{a}/{s}", {}).get("all", {}).get("worst", np.nan) for s in schemes]
        ax.bar(np.arange(4) + i * w, v, w, color=ALG_COL.get(a, "k"), label=a)
        ax.scatter(np.arange(4) + i * w, wv, marker="_", color=ALG_COL.get(a, "k"), s=60)
    ax.set_xticks(np.arange(4) + 0.4 - w / 2)
    ax.set_xticklabels(["leave sample out", "leave family out", "leave radius out", "sample + radius out"])
    ax.set_yscale("log")
    ax.set_ylabel("median |error| % (bar); worst (tick)")
    ax.legend(fontsize=7, ncol=7)
    save(fig, "model_comparison.png")
    # coverage
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, a in enumerate(al):
        cov = [S["cv"].get(f"{a}/{s}", {}).get("all", {}).get("coverage") for s in schemes]
        ax.bar(np.arange(4) + i * w, [c if c is not None else np.nan for c in cov], w, color=ALG_COL.get(a, "k"), label=a)
    ax.axhline(0.95, ls="--", color="k", lw=0.8)
    ax.set_xticks(np.arange(4) + 0.4 - w / 2)
    ax.set_xticklabels(["sample", "family", "radius", "both"], fontsize=8)
    ax.set_ylabel("fraction of intervals containing the true radius")
    ax.legend(fontsize=6, ncol=4)
    save(fig, "interval_coverage.png")


def fig_independence():
    rows = rcsv("cv_predictions")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, a in zip(axs, ("A", "B")):
        rr = [r for r in rows if r["algo"] == a and r["scheme"] == "sample"]
        Rs = sorted({r["R"] for r in rr})
        for i, R in enumerate(Rs):
            e = [r for r in rr if r["R"] == R]
            ax.scatter(np.full(len(e), i) + np.linspace(-0.25, 0.25, len(e)), [x["est"] / R for x in e], s=9,
                       c=[FAM_COL.get(x["family"], "k") for x in e])
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xticks(range(len(Rs)))
        ax.set_xticklabels([f"{R:g}" for R in Rs], fontsize=7)
        ax.set_xlabel("true radius (nm)")
        ax.set_title(f"{a}: estimate / true across held-out samples (colour = family)", fontsize=8)
        ax.set_yscale("log")
    axs[0].set_ylabel("estimate / true radius")
    save(fig, "sample_independence_cv.png")


def fig_prefix():
    for name in ("prefixes", "prefixes_long"):
        rows = rcsv(name)
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        ns = sorted({r["n_lines"] for r in rows})
        for lab, a, b in (("R < 10 nm", 0, 10), ("10-50 nm", 10, 50.01), ("> 50 nm", 50.01, 1e9)):
            v = [np.median([r["ape"] for r in rows if r["n_lines"] == n and a <= r["R"] < b] or [np.nan]) for n in ns]
            ax.plot(ns, v, "o-", label=lab)
        ax.set_xlabel("settled lines used")
        ax.set_ylabel("median |error| (%), estimator B (in-sample curve)")
        ax.set_xscale("log")
        ax.legend(fontsize=7)
        save(fig, f"{name}.png")


def fig_geometry():
    rows = rcsv("synthetic_geometry")
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    kinds = sorted({r["surface"] for r in rows})
    for i, k in enumerate(kinds):
        for nz, mk in ((0.0, "o"), (0.1, "x")):
            rr = [r for r in rows if r["surface"] == k and r["noise"] == nz]
            ax[0].scatter([r["R"] * (1 + 0.04 * i) for r in rr], [r["R_fit"] if np.isfinite(r["R_fit"]) else np.nan for r in rr],
                          marker=mk, label=f"{k}, noise {nz:g} nm", s=18)
    ax[0].plot([2, 60], [2, 60], "k-", lw=0.6)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("true tip radius (synthetic)")
    ax[0].set_ylabel("blind reconstruction, fitted R (nm)")
    ax[0].legend(fontsize=5, ncol=2)
    pix, m = 1.5625, 12
    for R, c in ((8, "C0"), (20, "C1")):
        P = geometry.tip_profile(R, 20, pix, m)
        lines = [geometry.dilate1(np.roll(geometry.synthetic("particles"), 3 * i), P) for i in range(8)]
        g = geometry.bound_from_image(np.array(lines), pix, noise=0.0, m=m)
        u = np.arange(-m, m + 1) * pix
        ax[1].plot(u, P, "-", color=c, label=f"true tip R {R} nm")
        ax[1].plot(u, g["P"], "--", color=c, label=f"reconstructed (fit {g['R']:.1f} nm)")
    ax[1].set_xlabel("lateral offset (nm)")
    ax[1].set_ylabel("tip height P (nm)")
    ax[1].legend(fontsize=7)
    ax[1].set_title("noise-free synthetic particles: reconstruction = outer bound", fontsize=8)
    save(fig, "geometry_synthetic.png")


def fig_blind():
    d = C5 / "blind"
    rows = []
    for setn in ("blind", "same"):
        for p in sorted((d / setn).glob("*.json")):
            r = json.loads(p.read_text())
            rows.append(dict(set=setn, name=p.stem, est=r["radius_nm"], lo=r["interval_nm"][0], hi=r["interval_nm"][1],
                             R=r["labels"]["tip_radius_nm"], conf=r["conf"], geo=(r.get("geometry") or {}).get("R")))
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for setn, mk in (("blind", "o"), ("same", "s")):
        rr = [r for r in rows if r["set"] == setn]
        if not rr:
            continue
        R = np.array([r["R"] for r in rr])
        E = np.array([r["est"] for r in rr])
        ax[0].errorbar(R, E, yerr=[np.clip(E - np.array([r["lo"] for r in rr]), 0, None),
                                   np.clip(np.array([r["hi"] for r in rr]) - E, 0, None)], fmt=mk, ms=4, label=setn, lw=0.7)
    ax[0].plot([2, 150], [2, 150], "k-", lw=0.6)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("true radius (nm)")
    ax[0].set_ylabel("estimate (nm), live, frozen model")
    ax[0].legend(fontsize=7)
    same = [r for r in rows if r["set"] == "same"]
    for i, R in enumerate(sorted({r["R"] for r in same})):
        rr = [r for r in same if r["R"] == R]
        ax[1].errorbar(np.arange(len(rr)) + 0.1 * i, [r["est"] for r in rr],
                       yerr=[[r["est"] - r["lo"] for r in rr], [r["hi"] - r["est"] for r in rr]], fmt="o", label=f"true {R:g} nm")
        ax[1].axhline(R, ls=":", color=f"C{i}")
        ax[1].set_xticks(range(len(rr)))
        ax[1].set_xticklabels([r["name"].split("_", 2)[-1] for r in rr], rotation=20, fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("estimate (nm)")
    ax[1].set_title("the same tip on different surfaces (live)", fontsize=8)
    ax[1].legend(fontsize=7)
    save(fig, "blind_results.png")


def fig_selection(recs):
    p = OFF / "selection_predictions.csv"
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    if p.exists():
        rows = [r for r in rcsv("selection_predictions") if r["scheme"] == "LOSO" and r["R"] < 12]
        for algo, mk, off in (("B_A4", "o", -0.12), ("B_two_stage", "s", 0.12)):
            rr = [r for r in rows if r["algo"] == algo]
            Rs = sorted({r["R"] for r in rr})
            for i, R in enumerate(Rs):
                e = [100 * (r["est"] / R - 1) for r in rr if r["R"] == R]
                ax[0].scatter(np.full(len(e), i + off), e, marker=mk, s=12, color="C0" if algo == "B_A4" else "C3",
                              label=(("A0 4 nm only" if algo == "B_A4" else "two-stage (A0 2 nm rescan)") if i == 0 else None))
            ax[0].set_xticks(range(len(Rs)))
            ax[0].set_xticklabels([f"{R:g}" for R in Rs])
        ax[0].axhline(0, color="k", lw=0.6)
        ax[0].set_xlabel("true radius (nm)")
        ax[0].set_ylabel("error (%), leave-one-sample-out")
        ax[0].set_title("small tips: main condition vs small-tip rescan", fontsize=8)
        ax[0].legend(fontsize=7)
    by = {}
    for r in recs:
        if r["probe"] == "AC240" and r["r"] == 0.5 and r["A0_nm"] in (2.0, 4.0) and r["source"] in ("cal1", "op", "cal2"):
            by.setdefault((r["A0_nm"], r["sample"]), []).append(r)
    for (A0, s), rr in sorted(by.items()):
        rr = sorted(rr, key=lambda r: r["label"]["R_nm"])
        rr = [r for r in rr if r["label"]["R_nm"] <= 30]
        ax[1].plot([r["label"]["R_nm"] for r in rr], [r["agg"]["mf_med"] for r in rr], "-" if A0 == 4 else "--",
                   color="C0" if A0 == 4 else "C3", lw=0.7, marker="o", ms=2)
    ax[1].set_xscale("log")
    ax[1].set_xticks([2, 3, 5, 8, 12, 20, 30], minor=False)
    ax[1].set_xticklabels(["2", "3", "5", "8", "12", "20", "30"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("tip radius (nm)")
    ax[1].set_ylabel("MinForce (nN)")
    ax[1].set_title("solid: A0 4 nm (10 samples), dashed: A0 2 nm; the spread between samples is the error", fontsize=7)
    ident = [r for r in recs if r["source"] == "ident"]
    ref = [r for r in recs if r["sample"] == "S02_flat_r05"]
    for rr, lab, st in ((ref, "reference (Hamaker 2e-19 J, half-angle 20 deg)", "k-"),) + tuple(
            ([r for r in ident if r["sample"] == s], s, "o:") for s in sorted({r["sample"] for r in ident})):
        rr = sorted(rr, key=lambda r: r["label"]["R_nm"])
        ax[2].plot([r["label"]["R_nm"] for r in rr], [r["agg"]["mf_med"] for r in rr], st, ms=3, lw=0.8, label=lab)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("tip radius (nm)")
    ax[2].set_ylabel("MinForce (nN)")
    ax[2].set_title("identifiability set: Hamaker halved, half-angle 10/35 deg (flat, 0.5 nm rms)", fontsize=7)
    ax[2].legend(fontsize=6)
    save(fig, "selection_small_tips_ident.png")


def main():
    recs = data.legacy_tables() + data.legacy_sweeps() + data.calib_files()
    fig_force_vs_radius(recs)
    fig_probes_and_ops(recs)
    fig_sensitivity()
    fig_states(recs)
    fig_cv()
    fig_independence()
    fig_prefix()
    fig_geometry()
    fig_blind()
    fig_selection(recs)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
