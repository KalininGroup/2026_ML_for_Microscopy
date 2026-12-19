"""Challenge 2, offline analysis of SAVED runs only (no twin):

1. coverage of algorithm A's 8 final images recomputed from raw phase, every pixel counted,
   with each violation assigned a class (afmac.c2x.features.classify_pixels);
2. phase vs force: does phase < 90 mean net repulsion?  Checked per pixel against NormMean
   (the twin's mean tip-sample force, model-only: used here for ANALYSIS, never for control)
   and against the allowed MaxForce/MinForce channels;
3. settling: force and phase on the first line after a setting change vs the next line;
4. gain and line-start transients in the final images;
5. A0-r phase diagrams from A's tuning lines and from results/map_AC240.json;
6. shape of margin and force against r at fixed A0 (monotonic or not).

Outputs: results/c2x/offline/*.json|csv and figures/c2x/*.png.

  py -3.14 scripts/c2x_offline.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from afmac import core  # noqa: E402
from afmac.c2x import features as F  # noqa: E402

OUT, FIG = ROOT / "results" / "c2x" / "offline", ROOT / "figures" / "c2x"
NM, NN = 1e-9, 1e-9


class _Inst:
    def __init__(self, d):
        i = d.get("instrument") or {}
        self.m_per_drive_volt = i.get("m_per_drive_volt", 5.177e-7)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def runs_A():
    return [(p.stem[:-3], load(p)) for p in sorted((ROOT / "results" / "bench").glob("c0*_c2.json"))]


def coverage_A(rows):
    out = []
    for cond, d in rows:
        cv = F.coverage(d["lines"], _Inst(d))
        ch = d["choice"]
        gains = sorted({round(ln["applied"]["gain"], 2) for ln in d["lines"]})
        out.append(dict(cond=cond, A0_nm=ch["A0"] / NM, r=ch["r"], gain_final=gains,
                        tuning_lines=len(d["tuning_lines"]), tuning_fmax_nN=ch.get("fmax_tuning", 0) / NN,
                        **{k: v for k, v in cv.items() if k != "classes"}, **{f"cls_{k}": v for k, v in cv["classes"].items()}))
    return out


def phase_vs_force(rows):
    """Per pixel: phase<90 against NormMean>0 (analysis only) and MaxForce > F_TOUCH."""
    tot = dict(n=0, agree_norm=0, rep_and_normpos=0, rep=0, normpos=0, rep_touch=0, att_touch=0, att=0)
    per = []
    for cond, d in rows:
        ph = np.concatenate([np.asarray(ln["data"]["Phase"][k], float) for ln in d["lines"] for k in core.DIRS])
        nm = np.concatenate([np.asarray(ln["data"]["NormMean"][k], float) for ln in d["lines"] for k in core.DIRS])
        mf = np.concatenate([np.asarray(ln["data"]["MaxForce"][k], float) for ln in d["lines"] for k in core.DIRS])
        rep, pos = ph < 90, nm > 0
        per.append(dict(cond=cond, pixels=int(ph.size), rep=int(rep.sum()), normmean_pos=int(pos.sum()),
                        agree=float(np.mean(rep == pos)), normmean_at_nonrep_nN=[round(float(v) / NN, 3) for v in nm[~rep][:10]],
                        maxforce_at_nonrep_nN=[round(float(v) / NN, 2) for v in mf[~rep][:10]]))
        tot["n"] += ph.size
        tot["agree_norm"] += int(np.sum(rep == pos))
        tot["rep"] += int(rep.sum())
        tot["normpos"] += int(pos.sum())
        tot["rep_touch"] += int(np.sum(rep & (mf > F.F_TOUCH)))
        tot["att"] += int((~rep).sum())
        tot["att_touch"] += int(np.sum(~rep & (mf > F.F_TOUCH)))
    # the attractive side: defaults images are mostly attractive; check them too
    for p in sorted((ROOT / "results" / "bench").glob("c0*_default.json")):
        d = load(p)
        ph = np.concatenate([np.asarray(ln["data"]["Phase"][k], float) for ln in d["lines"] for k in core.DIRS])
        nm = np.concatenate([np.asarray(ln["data"]["NormMean"][k], float) for ln in d["lines"] for k in core.DIRS])
        per.append(dict(cond=p.stem, pixels=int(ph.size), rep=int((ph < 90).sum()), normmean_pos=int((nm > 0).sum()),
                        agree=float(np.mean((ph < 90) == (nm > 0)))))
    return dict(total=tot, per_image=per)


def settling(rows):
    """Pairs of consecutive tuning lines at identical settings where the first followed a change."""
    pairs = []
    for cond, d in rows:
        T = d["tuning_lines"]
        for i in range(1, len(T) - 1):
            a, b, prev = T[i], T[i + 1], T[i - 1]
            same = lambda x, y: all(abs(x[k] - y[k]) <= 1e-12 + 1e-6 * abs(y[k]) for k in ("A0", "r", "gain"))  # noqa: E731
            if same(a, b) and not same(prev, a) and a["rep_frac"] >= 0.99 and b["rep_frac"] >= 0.99:
                pairs.append(dict(cond=cond, A0_nm=a["A0"] / NM, r=a["r"], gain=a["gain"],
                                  f_first_nN=a["fmax"] / NN, f_second_nN=b["fmax"] / NN,
                                  ph_first=a["phase_max"], ph_second=b["phase_max"],
                                  fmed_first_nN=a["fmed"] / NN, fmed_second_nN=b["fmed"] / NN))
    rat = np.array([p["f_first_nN"] / p["f_second_nN"] for p in pairs])
    return dict(pairs=pairs, n=len(pairs), median_ratio_first_over_second=float(np.median(rat)) if rat.size else None,
                frac_first_higher=float(np.mean(rat > 1.1)) if rat.size else None)


def transients_vs_gain(cov):
    return [dict(cond=c["cond"], gain=c["gain_final"], start_or_turn=c["cls_engagement"] + c["cls_turnaround"] + c["cls_change_transient"],
                 other=c["nonrep"] - c["cls_engagement"] - c["cls_turnaround"] - c["cls_change_transient"], fmax_nN=c["fmax_nN"])
            for c in cov]


def r_shape(rows):
    """At each A0 that A walked, margin and force against r on repulsive lines."""
    out = []
    for cond, d in rows:
        by = {}
        for s in d["tuning_lines"]:
            if s["rep_frac"] >= 0.99:
                by.setdefault(round(s["A0"] / NM, 1), []).append((s["r"], 90 - s["phase_max"], s["fmax"] / NN, s["fmed"] / NN, s["gain"]))
        for A0, v in by.items():
            v = [x for x in v if abs(x[4] - 15.0) < 1e-6]
            if len({x[0] for x in v}) >= 3:
                v.sort()
                rs = [x[0] for x in v]
                out.append(dict(cond=cond, A0_nm=A0, r=rs, margin=[round(x[1], 1) for x in v],
                                fmax_nN=[round(x[2], 1) for x in v], fmed_nN=[round(x[3], 1) for x in v],
                                best_margin_r=rs[int(np.argmax([x[1] for x in v]))],
                                lowest_fmed_r=rs[int(np.argmin([x[3] for x in v]))]))
    return out


def critical_amplitude(rows):
    """Smallest A0 where A saw a fully repulsive line, and the largest A0 with none (any r)."""
    out = []
    for cond, d in rows:
        rep = [s["A0"] for s in d["tuning_lines"] if s["rep_frac"] >= 0.99]
        none = [s["A0"] for s in d["tuning_lines"] if s["rep_frac"] < 0.5 and s["r"] <= 0.4]
        lo = max([a for a in none if a < min(rep)], default=None) if rep else None
        out.append(dict(cond=cond, first_repulsive_A0_nm=min(rep) / NM if rep else None,
                        last_nonrep_A0_below_nm=lo / NM if lo else None,
                        params={k: d["params"].get(k) for k in ("profile", "E_sample", "E_high", "E_low", "tip_radius", "roughness_rms", "depth")}))
    return out


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True)
    for ax, (cond, d) in zip(axs.ravel(), rows):
        T = d["tuning_lines"]
        A = np.array([s["A0"] / NM for s in T])
        r = np.array([s["r"] for s in T])
        m = np.array([90 - s["phase_max"] for s in T])
        rf = np.array([s["rep_frac"] for s in T])
        f = np.array([s["fmax"] / NN for s in T])
        sc = ax.scatter(A, r, c=np.clip(m, -30, 30), cmap="coolwarm_r", vmin=-30, vmax=30, s=18 + 60 * rf,
                        edgecolor="k", lw=0.3)
        for a, rr, ff, q in zip(A, r, f, rf):
            if q >= 0.99:
                ax.annotate(f"{ff:.0f}", (a, rr), fontsize=5, xytext=(2, 2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_title(cond, fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("free amplitude A0 (nm)")
    for ax in axs[:, 0]:
        ax.set_ylabel("setpoint ratio r")
    fig.colorbar(sc, ax=axs, label="phase margin 90 - max phase (deg); blue = repulsive")
    fig.suptitle("Saved tuning lines of algorithm A (AC240). Big dots: >= 99 % repulsive, label = peak force (nN)",
                 fontsize=9)
    fig.savefig(FIG / "phase_diagram_saved.png", dpi=150)
    plt.close(fig)

    d = load(ROOT / "results" / "map_AC240.json")
    per, L = d["per"], d["lines"]
    A, R, P, Fm = [], [], [], []
    for i, (a, rr) in enumerate(d["combos"]):
        sub = L[i * per + 1:(i + 1) * per]
        ph = np.concatenate([np.asarray(ln["data"]["Phase"][k], float) for ln in sub for k in core.DIRS])
        mf = np.concatenate([np.asarray(ln["data"]["MaxForce"][k], float) for ln in sub for k in core.DIRS])
        A.append(a / NM); R.append(rr); P.append(np.mean(ph < 90)); Fm.append(mf.max() / NN)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, z, lab, cm in ((axs[0], P, "repulsive fraction", "Blues"), (axs[1], Fm, "peak force (nN)", "magma")):
        s = ax.scatter(A, R, c=z, cmap=cm, s=160, marker="s", norm=None if cm == "Blues" else matplotlib.colors.LogNorm())
        fig.colorbar(s, ax=ax, label=lab)
        ax.set_xlabel("A0 (nm)")
        ax.set_ylabel("r")
    fig.suptitle("results/map_AC240.json: stiff/soft 70 GPa, tip 25 nm (one line per point)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "map_AC240_saved.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = runs_A()
    cov = coverage_A(rows)
    with open(OUT / "coverage_A.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(cov[0].keys()))
        w.writeheader()
        w.writerows(cov)
    res = dict(phase_vs_force=phase_vs_force(rows), settling=settling(rows),
               transients_vs_gain=transients_vs_gain(cov), r_shape=r_shape(rows),
               critical_amplitude=critical_amplitude(rows))
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    figures(rows)
    print("coverage of A's final images (every pixel):")
    for c in cov:
        print(f"  {c['cond']:15s} A0 {c['A0_nm']:5.1f} r {c['r']:.2f} gain {c['gain_final']}  rep {100*c['rep_frac']:.3f} %  "
              f"nonrep {c['nonrep']:3d} lines {c['lines_affected']:2d}  min margin {c['min_margin']:6.1f}  "
              f"fmax {c['fmax_nN']:6.1f} f99 {c['f99_nN']:5.1f} fmed {c['fmed_nN']:5.1f}  "
              f"classes {[(k[4:], c[k]) for k in c if k.startswith('cls_') and c[k]]}  repeat-cols {c['columns_repeat']}")
    t = res["phase_vs_force"]["total"]
    print(f"phase<90 vs NormMean>0 agree on {t['agree_norm']}/{t['n']} pixels of A's final images; "
          f"contact (MaxForce>{F.F_TOUCH/NN:g} nN) on {t['rep_touch']}/{t['rep']} repulsive and {t['att_touch']}/{t['att']} non-repulsive pixels")
    for p in res["phase_vs_force"]["per_image"]:
        print("  ", p["cond"], "agree %.4f" % p["agree"], "rep", p["rep"], "normmean>0", p["normmean_pos"])
    s = res["settling"]
    print(f"settling: {s['n']} repulsive pairs (first line after a change, then a repeat): first/second peak force "
          f"median {s['median_ratio_first_over_second']:.2f}, first >1.1x second in {100*s['frac_first_higher']:.0f} %")
    for x in res["transients_vs_gain"]:
        print("   transients vs gain:", x)
    for x in res["r_shape"]:
        print("   r-shape:", x["cond"], x["A0_nm"], "r", x["r"], "margin", x["margin"], "fmed", x["fmed_nN"])
    for x in res["critical_amplitude"]:
        print("   critical A0:", x["cond"], x["last_nonrep_A0_below_nm"], "->", x["first_repulsive_A0_nm"])


if __name__ == "__main__":
    main()
