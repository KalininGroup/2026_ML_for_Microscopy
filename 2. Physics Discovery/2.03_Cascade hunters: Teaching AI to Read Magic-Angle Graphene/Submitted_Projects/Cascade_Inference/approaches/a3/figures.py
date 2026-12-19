"""Regenerate the A3 curated figures (version 1) from curated aggregates only (plus one theory render for fig 4).

Usage: .venv/bin/python approaches/a3/figures.py            (writes figures/curated/a3/*.pdf and *.png)

Inputs: results/curated/a3/audit_diag.json, diag_eval.json, tune/*.json (runner records), public IPT theory.
No per-case data. Colours: validated default categorical slots 1-2 (blue #257de0, orange #f47230), single-hue blue
sequential ramp, neutral grey for the comparator reference.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
CUR = ROOT / "results" / "curated" / "a3"
OUT = ROOT / "figures" / "curated" / "a3"
VERSION = "figures.py v1"
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac",
                                                     "#0e3d7e"])
AXES = ("theta", "eps", "w0w1")
AXLAB = {"theta": "θ (per 0.02°)", "eps": "ε (per 1)", "w0w1": "w₀/w₁ (per 0.1)"}
LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")
FEATURE_ROWS = [  # (feature, family label, units)
    ("P1", "geometry · relative", "–"), ("b0", "geometry · relative", "–"), ("w0", "geometry · relative", "–"),
    ("rr", "geometry · relative", "–"),
    ("R1", "geometry · absolute", "V"), ("R2", "geometry · absolute", "V"), ("D1", "geometry · absolute", "V"),
    ("W1", "geometry · absolute", "V"), ("B0", "geometry · absolute", "V"), ("W0", "geometry · absolute", "V"),
    ("J1", "energy · relative", "meV"), ("J2", "energy · relative", "meV"), ("de55", "energy · relative", "meV"),
    ("de70", "energy · relative", "meV"), ("de85", "energy · relative", "meV"),
    ("dep1", "energy · absolute", "meV"), ("dep2", "energy · absolute", "meV"), ("epin", "energy · absolute", "meV"),
    ("e55", "energy · absolute", "meV"), ("e70", "energy · absolute", "meV"), ("e85", "energy · absolute", "meV"),
    ("S1", "energy · diagnostic", "meV"), ("S2", "energy · diagnostic", "meV"),
    ("La", "weight", "–"), ("Lb", "weight", "–"), ("Aa", "asymmetry", "–"), ("Ab", "asymmetry", "–"),
    ("pinfrac", "fallback", "–"), ("medabsE", "fallback", "meV"), ("Lall", "fallback", "–"), ("Aall", "fallback", "–"),
]
METHODS = ["baseline/official", "a3/core", "a3/alternative", "a3/absolute", "a3/energy", "a3/geometry", "a3/no_pin",
           "a3/asym"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fig_sensitivity(audit):
    """Heatmap: single-feature truth-vs-neighbour discrimination per axis, with availability and B ratio."""
    disc, ret = audit["feature_discrimination"], audit["retained_signal"]
    rows = [r for r in FEATURE_ROWS if r[0] in ret]
    n = len(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 0.24 * n + 1.6), gridspec_kw={"width_ratios": [3, 3.4]},
                                 sharey=True)
    D = np.full((n, 3), np.nan)
    B = np.full((n, 3), np.nan)
    for i, (k, _, _) in enumerate(rows):
        for j, ax in enumerate(AXES):
            if k in disc and disc[k][ax] is not None:
                D[i, j] = disc[k][ax]
            b = ret[k]["all"].get(f"B_{ax}")
            B[i, j] = b if b is not None else np.nan
    im1 = a1.imshow(D, cmap=SEQ, vmin=0.5, vmax=1.0, aspect="auto")
    im2 = a2.imshow(np.log10(np.clip(B, 1e-2, None)), cmap=SEQ, vmin=-1, vmax=1.5, aspect="auto")
    for i in range(n):
        for j in range(3):
            for a, M, fmt in ((a1, D, "{:.2f}"), (a2, B, "{:.2g}")):
                v = M[i, j]
                txt = "n/a" if not np.isfinite(v) else fmt.format(v)
                dark = np.isfinite(v) and ((M is D and v > 0.8) or (M is B and np.log10(max(v, 1e-2)) > 0.6))
                a.text(j, i, txt, ha="center", va="center", fontsize=6.5, color="white" if dark else INK)
    labels = [f"{k} [{u}] · {fam}" for k, fam, u in rows]
    a1.set_yticks(range(n), labels, fontsize=6.8)
    for a, t in ((a1, "Truth-vs-neighbour discrimination\n(0.5 = no information)"),
                 (a2, "Retained signal B = matched step / median distortion\n(log colour; value printed)")):
        a.set_xticks(range(3), [AXLAB[x] for x in AXES])
        a.set_title(t, fontsize=8, color=INK)
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
    avail = [ret[k]["all"]["availability"] for k, _, _ in rows]
    for i, v in enumerate(avail):
        a2.text(3.0, i, f"{v:.2f}", ha="left", va="center", fontsize=6.5, color=INK2)
    a2.text(3.0, -1.0, "avail.", ha="left", va="center", fontsize=6.5, color=INK2)
    a2.set_xlim(-0.5, 3.6)
    fig.colorbar(im1, ax=a1, fraction=0.04, pad=0.02).ax.tick_params(labelsize=6)
    cb = fig.colorbar(im2, ax=a2, fraction=0.04, pad=0.08)
    cb.set_ticks([-1, 0, 1], labels=["0.1", "1", "10"])
    cb.ax.tick_params(labelsize=6)
    fig.text(0.01, 0.005, f"Training diagnostic draws [1032, 1548), n = {audit['n']} (172 per level); references: 86 "
             "IPT templates. Discrimination: share of draws whose true template is closer (Huber on fitted scale) "
             "than its same-slice neighbours; ties/unavailable = 0.5. n/a: undefined (S1/S2 lack some templates). B = 0: the "
             "median matched template change is exactly zero (quantized landmark). Units in brackets. "
             f"{VERSION}.", fontsize=5.8, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "fig1_sensitivity_heatmap")


def fig_raw_vs_robust(audit):
    """Paired discrimination of relative (robust) and absolute (raw) feature sets across distortion profiles."""
    disc = audit["discrimination"]
    pairs = [("geometry_relative", "geometry_absolute", "Gate geometry"),
             ("energy_relative", "energy_absolute", "Branch energies"),
             ("core", "absolute", "All families (core vs absolute)")]
    fig, axs = plt.subplots(3, 3, figsize=(8.2, 6.2), sharex=True, sharey=True)
    for r, (rel, ab, title) in enumerate(pairs):
        for c, ax in enumerate(AXES):
            a = axs[r, c]
            for k, prof in enumerate(PROFILES):
                for name, color, dy, lab in ((ab, ORANGE, 0.14, "absolute (raw V, signed meV)"),
                                             (rel, BLUE, -0.14, "relative (ratios, gaps, local reference)")):
                    e = disc[name][ax][prof]
                    a.errorbar(e["estimate"], k + dy, xerr=[[e["estimate"] - e["lo"]], [e["hi"] - e["estimate"]]],
                               fmt="o", ms=4, color=color, ecolor=color, elinewidth=1.2, capsize=0,
                               label=lab if (r == 0 and c == 0 and k == 0) else None,
                               markeredgecolor="white", markeredgewidth=0.6)
            a.axvline(0.5, color=GREY, lw=0.8, ls=":")
            a.set_yticks(range(4), PROFILES)
            a.set_ylim(3.6, -0.6)
            a.grid(axis="x", color="#e6e6e6", lw=0.6)
            if r == 0:
                a.set_title(AXLAB[ax], fontsize=8)
            if c == 0:
                a.set_ylabel(title, fontsize=8)
    axs[0, 0].set_xlim(0.45, 1.02)
    fig.supxlabel("discrimination: share of draws with the true template closer than its same-slice neighbour",
                  fontsize=8, y=0.045)
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "Training diagnostic draws [1032, 1548), 129 per profile (43 per level). Points: mean credit; "
             "bars: 95% percentile interval, 10,000 whole-draw resamples within levels, seed 3103. Dotted line: "
             f"0.5 = no information. {VERSION}.", fontsize=5.8, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    save(fig, "fig2_raw_vs_robust_by_profile")


def fig_scores(diag, tune):
    """By-level near-hit rates and weighted S: tuning runner (top) and training diagnostic (bottom)."""
    fig, axs = plt.subplots(2, 4, figsize=(9.6, 5.4), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1.9]})
    names = {"baseline/official": "baseline/official", **{m: m for m in METHODS}}
    for r, (src, label) in enumerate(((tune, "Tuning runner (n = 20 per level)"),
                                      (diag, "Training diagnostic (n = 172 per level)"))):
        for c, col in enumerate(LEVELS + ("S",)):
            a = axs[r, c]
            for i, m in enumerate(METHODS):
                if m not in src:
                    a.text(0.02, i, "not run", va="center", fontsize=6, color=INK2)
                    continue
                s = src[m]
                color = GREY if m.startswith("baseline") else (BLUE if m in ("a3/core", "a3/alternative") else
                                                               "#84b9f3")
                if col == "S":
                    v = s["S"]
                    a.barh(i, v, height=0.6, color=color)
                    a.text(0.02, i, f"{v:.3f}", va="center", fontsize=6, color="white")
                    if s.get("delta") is not None:
                        d = s["delta"]
                        a.text(1.03, i, f"ΔS {d['estimate']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", va="center",
                               ha="left", fontsize=5.8, color=INK)
                else:
                    k, n = s["levels"][col]
                    lo, hi = wilson(k, n)
                    a.barh(i, k / n, height=0.6, color=color)
                    a.plot([lo, hi], [i, i], color=INK, lw=0.8)
                    a.text(0.02, i, f"{k}/{n}", va="center", fontsize=6, color="white" if k / n > 0.2 else INK)
            if "baseline/official" in src:
                ref = src["baseline/official"]["S"] if col == "S" else \
                    src["baseline/official"]["levels"][col][0] / src["baseline/official"]["levels"][col][1]
                a.axvline(ref, color=INK2, lw=0.8, ls="--")
            a.set_xlim(0, 1.9 if col == "S" else 1.0)
            a.set_xticks([0, 0.5, 1.0])
            a.set_yticks(range(len(METHODS)), METHODS)
            a.set_ylim(len(METHODS) - 0.5, -0.5)
            a.set_title("weighted S" if col == "S" else f"{col} near-hit", fontsize=7.5)
            if c == 0:
                a.annotate(label, xy=(0, 1.13), xycoords="axes fraction", fontsize=8.5, fontweight="bold",
                           color=INK, ha="right")
            a.grid(axis="x", color="#e6e6e6", lw=0.6)
    fig.text(0.01, 0.005, "Top: tune split (20 per level), one run each at revision 607b47c, identical inputs_sha256 "
             "(run IDs in figures/curated/a3/README.md). Bottom: training diagnostic [1032, 1548), 172 per level; ΔS = paired percentile "
             "95% interval versus baseline (10,000 within-level resamples, seed 3103). Bars on levels: Wilson 95% "
             "interval of a single proportion (not paired). Dashed: baseline. Dark blue: eligible candidates; light "
             f"blue: controls. {VERSION}.", fontsize=5.6, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97), h_pad=2.5)
    save(fig, "fig3_scores_by_level")


def fig_trajectory():
    """Dominant-ridge trajectory of clean references (theta 1.04, r 0.8) with reset and plateau markers."""
    from extract import REF_CFG, extract
    from refs import render
    fig, a = plt.subplots(figsize=(6.4, 3.2))
    shades = {4: "#84b9f3", 6: "#2370cd", 10: "#0e3d7e"}
    for k, (eps, color) in enumerate(shades.items()):
        f, info = extract(*render(f"th1.04_xi10_eps{eps}", 0.0), cfg=REF_CFG, details=True)
        G, es = info["G"], info["estar"]
        m = (G > 0) & (G <= 28)
        a.plot(G[m], es[m], "-o", ms=2.5, lw=1.4, color=color, label=f"ε = {eps}")
        sd = info["sides"][1]
        for key, mk in (("R1", "|"), ("R2", "|")):
            if np.isfinite(sd[key]):
                a.axvline(sd[key], color=color, lw=0.7, ls="--")
        if np.isfinite(sd["W1"]):
            a.axvspan(sd["R1"], sd["R1"] + sd["W1"], ymin=0.92 - 0.05 * k, ymax=0.95 - 0.05 * k, color=color, lw=0)
    a.axhline(0, color=GREY, lw=0.6)
    a.set_xlabel("gate (V), g > 0 side, nominal calibration")
    a.set_ylabel("dominant ridge energy E* (meV)")
    a.legend(frameon=False, fontsize=7, loc="lower left")
    a.set_xlim(0, 31)
    fig.text(0.01, 0.01, "Clean IPT references θ = 1.04°, w₀/w₁ = 0.8, gate phase 0. Dashed: detected resets R1, R2 "
             "(ε = 6 and 10 coincide at 12.5 V);\nbars at top: cycle-1 pinned plateau [R1, Q1] per ε. Theory only; "
             f"no measurement distortions. {VERSION}.", fontsize=5.8, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig4_branch_trajectory")


def load():
    audit = json.loads((CUR / "audit_diag.json").read_text())
    de = json.loads((CUR / "diag_eval.json").read_text())

    def lv(s):
        return {l: (s["levels"][l]["near"], s["levels"][l]["n"]) for l in LEVELS}
    diag = {"baseline/official": {"S": de["baseline"]["S"], "levels": lv(de["baseline"])}}
    for v, s in de["variants"].items():
        diag[f"a3/{v}"] = {"S": s["S"], "levels": lv(s), "delta": s.get("delta_vs_baseline")}
    tune = {}
    for p in sorted((CUR / "tune").glob("*.json")):
        r = json.loads(p.read_text())
        (spec, out), = r["outputs"].items()
        m = out["metrics"]
        tune[spec] = {"S": m["overall"], "id": r["id"],
                      "levels": {l: (int(round(m[l]["near"] * m[l]["n"])), m[l]["n"]) for l in LEVELS}}
    return audit, diag, tune


if __name__ == "__main__":
    audit, diag, tune = load()
    fig_sensitivity(audit)
    fig_raw_vs_robust(audit)
    fig_scores(diag, tune)
    fig_trajectory()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
