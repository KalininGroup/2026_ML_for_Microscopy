"""Evaluate the Challenge-2 comparison from saved runs (offline; reads Truth/NormMean for
SCORING only).

Inputs: results/bench/<cond>_c2.json (algorithm A on the dev set, saved before this work)
and results/c2x/<set>/*.json (new live runs).  A run that raised (<stem>.error.txt and no
JSON) is listed as failed.  Outputs:
  results/c2x/summary.csv / summary.md   one row per run; ranking and paired ratios
  figures/c2x/pareto.png                 peak force vs repulsive coverage and vs fidelity
  figures/c2x/hysteresis_maps.png        physics maps: phase margin on the way down and up in r
  figures/c2x/probability_maps.png       GP P(stable) and GP peak force from B's tuning lines
  figures/c2x/matched.png                matched experiments: critical amplitude and force
  figures/c2x/c_model.png                C's predicted vs measured margin and force
  figures/c2x/images_<set>.png           height, phase, MaxForce and trace-retrace per run

Every pixel is counted; the unit of comparison is the run (one condition).

  py -3.14 scripts/c2x_analyze.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from afmac import core  # noqa: E402
from afmac.c2x import features as F, gp  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures" / "c2x"
NM, NN = 1e-9, 1e-9
COL = {"A": "#4c72b0", "B": "#dd8452", "C": "#55a868", "B2": "#c44e52"}
SETS = ("physics", "dev", "val", "blind", "repeat", "followup", "blind2")


class _Inst:
    def __init__(self, d):
        self.m_per_drive_volt = (d.get("instrument") or {}).get("m_per_drive_volt", 5.177e-7)


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def runs():
    for p in sorted((RES / "bench").glob("c0*_c2.json")):
        yield "dev", p.stem[:-3], "A", 0, p
    for st in SETS:
        d = RES / "c2x" / st
        found = list(d.glob("*.json")) + [e for e in d.glob("*.error.txt")
                                         if not (d / (e.name[:-len(".error.txt")] + ".json")).exists()]
        for p in sorted(found):
            parts = p.name.split(".")[0].split("_")
            rep = 0
            if parts[-1].startswith("r") and parts[-1][1:].isdigit():
                rep, parts = int(parts[-1][1:]), parts[:-1]
            yield st, "_".join(parts[:-1]), parts[-1], rep, p


def net_repulsive_by_mean_force(d):
    if "NormMean" not in d["lines"][0]["data"]:
        return None
    nm = np.concatenate([np.asarray(ln["data"]["NormMean"][k], float) for ln in d["lines"] for k in core.DIRS])
    return float(np.mean(nm > 0))


def row(st, cond, algo, rep, p):
    base = dict(set=st, cond=cond, algo=algo, rep=rep, path=str(p.relative_to(ROOT)))
    if p.name.endswith(".error.txt"):
        last = [ln for ln in p.read_text(encoding="utf8").splitlines() if ln.strip()][-1]
        return dict(base, failed=True, error=last[:160])
    if algo == "map":
        return None
    d = _load(p)
    cv = d.get("coverage") or F.coverage(d["lines"], _Inst(d))
    sc = d.get("score") or core.image_score(d)
    ch = d.get("choice", {})
    tl = d.get("tuning_lines", [])
    probe = (d.get("instrument") or {}).get("probe") or (d.get("condition") or {}).get("probe", "AC240")
    return dict(base, failed=False, probe=probe, achieved=d.get("achieved", True),
                rep_frac=cv["rep_frac"], nonrep=cv["nonrep"], lines_affected=cv["lines_affected"],
                pass_100=cv["pass_100"], pass_999=cv["pass_999"], pass_99=cv["pass_99"],
                min_margin=cv["min_margin"], median_line_margin=cv["median_line_margin"], max_consec=cv["max_consec"],
                combined_frac=cv["combined_frac"], contact_frac=cv["contact_frac"],
                net_rep_meanforce=net_repulsive_by_mean_force(d),
                **{f"cls_{k}": v for k, v in cv["classes"].items()}, columns_repeat=cv["columns_repeat"],
                fmax_nN=cv["fmax_nN"], f99_nN=cv["f99_nN"], f95_nN=cv["f95_nN"], fmed_nN=cv["fmed_nN"],
                fmin_nN=cv["fmin_nN"], feedback_nm=sc["feedback_err_nm"], topo_nm=sc["topo_err_nm"],
                trace_retrace_nm=sc["trace_retrace_nm"],
                A0_nm=(ch.get("A0") or np.nan) / NM, r=ch.get("r", np.nan), gain=ch.get("gain", np.nan),
                rate=(d.get("scan") or {}).get("scan_rate", np.nan),
                tuning_lines=len(tl), verify_lines=d.get("verify_lines", 0),
                tuning_fmax_nN=max((s["fmax"] for s in tl), default=np.nan) / NN,
                seconds=d.get("total_seconds", np.nan), error="")


def table():
    return [r for r in (row(*x) for x in runs()) if r is not None]


def _ok(r, level="pass_999"):
    return not r["failed"] and r[level]


def ranking(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["set"], r["algo"])].append(r)
    out = []
    for (st, al), rs in sorted(g.items()):
        done = [r for r in rs if not r["failed"]]
        f = lambda k, fn=np.median: float(fn([r[k] for r in done])) if done else np.nan  # noqa: E731
        out.append(dict(set=st, algo=al, runs=len(rs), failed=len(rs) - len(done),
                        achieved=sum(bool(r["achieved"]) for r in done),
                        pass_100=sum(r["pass_100"] for r in done), pass_999=sum(r["pass_999"] for r in done),
                        pass_99=sum(r["pass_99"] for r in done), nonrep_total=sum(r["nonrep"] for r in done),
                        median_fmax=f("fmax_nN"), worst_fmax=f("fmax_nN", np.max), median_f99=f("f99_nN"),
                        median_fmed=f("fmed_nN"), median_feedback=f("feedback_nm"),
                        median_tuning_lines=f("tuning_lines"), median_seconds=f("seconds")))
    return out


def paired(rows, a, b, key="fmax_nN", gate=None):
    idx = {(r["set"], r["cond"], r["algo"]): r for r in rows if r["rep"] in (0, 1) and not r["failed"]}
    out = []
    for (st, cond, al), r in idx.items():
        if al == b and (st, cond, a) in idx:
            ra = idx[(st, cond, a)]
            if gate and not (r[gate] and ra[gate]):
                continue
            out.append(dict(set=st, cond=cond, ratio=r[key] / ra[key], a=ra[key], b=r[key]))
    return out


def write(rows):
    (RES / "c2x").mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0].keys()).index(k) if k in rows[0] else 999)
    with open(RES / "c2x" / "summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["# Challenge 2: A vs B vs C (generated by scripts/c2x_analyze.py)\n",
          "Every final-image pixel counted (32 lines x 128 points x 2 directions = 8192 readings). "
          "Forces are MaxForce of the final image.\n",
          "| set | algorithm | runs | failed | stable point found | 100 % repulsive | >= 99.9 % | >= 99 % | non-repulsive readings | "
          "median peak force (nN) | worst peak (nN) | median f99 (nN) | median force (nN) | median feedback error (nm) | "
          "median tuning lines | median time (s) |",
          "|" + "---|" * 16]
    for k in ranking(rows):
        n = k["runs"] - k["failed"]
        md.append(f"| {k['set']} | {k['algo']} | {k['runs']} | {k['failed']} | {k['achieved']}/{n} | {k['pass_100']}/{n} | "
                  f"{k['pass_999']}/{n} | {k['pass_99']}/{n} | {k['nonrep_total']} | {k['median_fmax']:.1f} | "
                  f"{k['worst_fmax']:.1f} | {k['median_f99']:.1f} | {k['median_fmed']:.1f} | {k['median_feedback']:.2f} | "
                  f"{k['median_tuning_lines']:.0f} | {k['median_seconds']:.0f} |")
    for a, b in (("A", "B"), ("A", "C"), ("B", "C"), ("A", "B2")):
        for key, gate, lab in (("fmax_nN", None, "peak force, all"), ("fmax_nN", "pass_999", "peak force, both >= 99.9 %"),
                               ("fmed_nN", None, "median force"), ("feedback_nm", None, "feedback error")):
            pr = paired(rows, a, b, key, gate)
            if pr:
                rat = np.array([p["ratio"] for p in pr])
                md.append(f"- {b}/{a} {lab} (n = {len(pr)}): median {np.median(rat):.3f}, range {rat.min():.3f}-{rat.max():.3f}; "
                          f"{b} lower on {int((rat < 0.97).sum())}, within 3 % on {int((abs(rat - 1) <= 0.03).sum())}, "
                          f"higher on {int((rat > 1.03).sum())}")
    fu = [r for r in rows if r["set"] == "followup" and not r["failed"]]
    if fu:
        md.append("\nB2 vs B, A and C on the conditions where the oscillation rule changed B's decisions (not blind for B2):\n")
        md.append("| condition | algo | stable point found | repulsive % | non-rep | peak (nN) | f99 (nN) | median (nN) | feedback (nm) | A0 (nm) | r | gain |")
        md.append("|" + "---|" * 12)
        for r in fu:
            same = [x for x in rows if x["cond"] == r["cond"] and x["set"] in ("dev", "val", "blind") and x["rep"] == 0]
            for x in sorted(same, key=lambda x: x["algo"]) + [r]:
                if x["failed"]:
                    md.append(f"| {x['cond']} | {x['algo']} | failed | | | | | | | | | |")
                    continue
                md.append(f"| {x['cond']} | {x['algo']} | {'yes' if x['achieved'] else 'no'} | {100*x['rep_frac']:.3f} | {x['nonrep']} | "
                          f"{x['fmax_nN']:.1f} | {x['f99_nN']:.1f} | {x['fmed_nN']:.1f} | {x['feedback_nm']:.2f} | {x['A0_nm']:.1f} | "
                          f"{x['r']:.3f} | {x['gain']:.1f} |")
    sup = [e for st in SETS for e in sorted((RES / "c2x" / st).glob("*.error.txt"))
           if (e.parent / (e.name[:-len(".error.txt")] + ".json")).exists()]
    if sup:
        md.append("\nCrashed on first launch and rerun after the 5 V setpoint-ceiling fix in afmac/c2x/drive.py "
                  "(the fix cannot change a run whose setpoint stayed below 4.9 V; the highest in any run before it was 2.31 V):")
        md += [f"- {e.parent.name} {e.name[:-len('.error.txt')]}: "
               f"{[ln for ln in e.read_text(encoding='utf8').splitlines() if ln.strip()][-1][:120]}" for e in sup]
    md.append("\nNot achieved (no stable repulsive candidate) or failed:")
    md += [f"- {r['set']} {r['cond']} {r['algo']}: {'failed: ' + r['error'] if r['failed'] else 'no stable repulsive point; imaged at the most repulsive measured setting'}"
           for r in rows if r["failed"] or not r.get("achieved", True)] or ["- none"]
    md.append("\nPer run (final image):\n")
    md.append("| set | condition | algo | probe | repulsive % | non-rep | lines | classes | min margin | peak | f99 | median | "
              "feedback (nm) | A0 (nm) | r | gain | tuning lines | mean-force net repulsive % |")
    md.append("|" + "---|" * 18)
    for r in rows:
        if r["failed"]:
            md.append(f"| {r['set']} | {r['cond']} | {r['algo']} | | failed | | | | | | | | | | | | | |")
            continue
        cls = ", ".join(f"{k[4:]} {r[k]}" for k in r if k.startswith("cls_") and r[k])
        nr = "" if r["net_rep_meanforce"] is None else f"{100*r['net_rep_meanforce']:.1f}"
        md.append(f"| {r['set']} | {r['cond']}{'' if not r['rep'] else ' r' + str(r['rep'])} | {r['algo']} | {r['probe']} | "
                  f"{100*r['rep_frac']:.3f} | {r['nonrep']} | {r['lines_affected']} | {cls} | {r['min_margin']:.1f} | "
                  f"{r['fmax_nN']:.1f} | {r['f99_nN']:.1f} | {r['fmed_nN']:.1f} | {r['feedback_nm']:.2f} | {r['A0_nm']:.1f} | "
                  f"{r['r']:.3f} | {r['gain']:.1f} | {r['tuning_lines']} | {nr} |")
    (RES / "c2x" / "summary.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print("\n".join(md[:40]))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    return plt


def fig_pareto(rows):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for al in ("A", "B", "C", "B2"):
        rs = [r for r in rows if r["algo"] == al and not r["failed"] and r["set"] != "physics"]
        if not rs:
            continue
        x = [max(r["nonrep"], 0) + 1 for r in rs]
        axs[0].scatter(x, [r["fmax_nN"] for r in rs], c=COL[al], label=al, s=26, alpha=0.85, edgecolor="none")
        axs[1].scatter([r["feedback_nm"] for r in rs], [r["fmax_nN"] for r in rs], c=COL[al], label=al, s=26, alpha=0.85,
                       edgecolor="none")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("non-repulsive readings in the final image + 1 (of 8192)")
    axs[1].set_xlabel("feedback error (nm)")
    for ax in axs:
        ax.set_yscale("log")
        ax.set_ylabel("peak force MaxForce (nN)")
        ax.legend(frameon=False)
    axs[0].axvline(1.5, color="k", lw=0.6, ls=":")
    axs[0].text(1.05, axs[0].get_ylim()[1], "100 %", va="top", fontsize=7)
    axs[0].axvline(9.2, color="k", lw=0.6, ls=":")
    axs[0].text(9.4, axs[0].get_ylim()[1], "99.9 %", va="top", fontsize=7)
    fig.suptitle("Force vs repulsive coverage and vs fidelity (one point per run; lower left is better)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "pareto.png", dpi=150)
    plt.close(fig)


def fig_maps():
    maps = sorted((RES / "c2x" / "physics").glob("*_map.json"))
    if not maps:
        return
    plt = _plt()
    fig, axs = plt.subplots(len(maps), 3, figsize=(12, 3.4 * len(maps)), squeeze=False)
    for i, p in enumerate(maps):
        d = _load(p)
        T = d["tuning_lines"][1:]
        for j, A in enumerate(d["amplitudes"]):
            ax = axs[i, j]
            seg = [s for s in T if abs(s["A0"] - A) < 1e-12]
            half = len(seg) // 2 + 1
            down, up = seg[:half], seg[half - 1:]
            for part, lab, mk in ((down, "r decreasing", "o-"), (up, "r increasing", "s--")):
                ax.plot([s["r"] for s in part], [90 - s["phase_max"] for s in part], mk, ms=3.5, label=lab)
            ax2 = ax.twinx()
            ax2.plot([s["r"] for s in seg], [s["fmax"] / NN for s in seg], ".", color="0.5", ms=3)
            ax2.set_yscale("log")
            ax2.set_ylabel("line peak force (nN)", fontsize=7, color="0.4")
            ax.axhline(0, color="k", lw=0.7)
            ax.set_title(f"{p.stem[:-4]}: A0 {A/NM:.0f} nm", fontsize=8)
            ax.set_xlabel("setpoint ratio r")
            ax.set_ylabel("phase margin 90 - max phase (deg)")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Hysteresis maps: above 0 = every reading repulsive", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "hysteresis_maps.png", dpi=140)
    plt.close(fig)


def fig_probability(rows):
    picks = [r for r in rows if r["algo"] == "B" and not r["failed"] and r["set"] in ("physics", "dev")][:4]
    if not picks:
        return
    plt = _plt()
    fig, axs = plt.subplots(2, len(picks), figsize=(3.6 * len(picks), 6.4), squeeze=False)
    for j, r in enumerate(picks):
        d = _load(ROOT / r["path"])
        T = [s for s in d["tuning_lines"] if not s["changed"]]
        A = np.array([s["A0"] for s in T]); R = np.array([s["r"] for s in T]); M = np.array([s["margin"] for s in T])
        rep = np.array([s["nonrep"] == 0 for s in T])
        box = gp.Box(A.min() * 0.85, A.max() * 1.2)
        ga, gr = np.meshgrid(np.exp(np.linspace(np.log(A.min() * 0.85), np.log(A.max() * 1.2), 60)), np.linspace(0.05, 0.9, 60))
        try:
            mg = gp.MarginGP(box).fit(A, R, M)
            P = mg.p_stable(ga.ravel(), gr.ravel(), 3.0).reshape(ga.shape)
            c0 = axs[0, j].pcolormesh(ga / NM, gr, P, cmap="Blues", vmin=0, vmax=1, shading="auto")
            fig.colorbar(c0, ax=axs[0, j], label="GP P(margin >= 3 deg)")
        except Exception:  # noqa: BLE001
            pass
        if rep.sum() >= 3:
            fg = gp.ForceGP(box).fit(A[rep], R[rep], [s["fmax"] for s, q in zip(T, rep) if q])
            mu, _ = fg.predict(ga.ravel(), gr.ravel())
            c1 = axs[1, j].pcolormesh(ga / NM, gr, np.exp(mu).reshape(ga.shape) / NN, cmap="magma", shading="auto")
            fig.colorbar(c1, ax=axs[1, j], label="GP peak force (nN)")
        for ax in axs[:, j]:
            ax.scatter(A / NM, R, c=np.where(rep & (M >= 3), "lime", "red"), s=12, edgecolor="k", lw=0.3)
            ax.plot(r["A0_nm"], r["r"], "*", color="yellow", ms=13, mec="k")
            ax.set_xscale("log")
            ax.set_xlabel("A0 (nm)")
            ax.set_ylabel("r")
        axs[0, j].set_title(f"{r['set']} {r['cond']}", fontsize=8)
    fig.suptitle("From B's settled tuning lines (green: stable, red: not; star: chosen). Model maps, not measurements.",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "probability_maps.png", dpi=140)
    plt.close(fig)


def fig_matched(rows):
    rs = [r for r in rows if r["set"] == "physics" and r["algo"] == "B" and not r["failed"]]
    if not rs:
        return
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    names = [r["cond"] for r in rs]
    acs = []
    for r in rs:
        ch = _load(ROOT / r["path"]).get("choice", {})
        acs.append(((ch.get("A_c_miss") or 0) / NM, (ch.get("A_c_hit") or np.nan) / NM))
    x = np.arange(len(rs))
    axs[0].bar(x, [a[1] for a in acs], color="#dd8452", label="lowest stable amplitude found")
    axs[0].bar(x, [a[0] for a in acs], color="#9a9a9a", label="highest amplitude without")
    axs[0].set_ylabel("free amplitude (nm)")
    axs[0].legend(fontsize=7, frameon=False)
    axs[1].bar(x, [r["fmax_nN"] for r in rs], color="#dd8452", label="peak")
    axs[1].bar(x, [r["fmed_nN"] for r in rs], color="#8c3b0c", label="median")
    axs[1].set_ylabel("final-image force (nN)")
    axs[1].legend(fontsize=7, frameon=False)
    axs[2].bar(x, [100 * r["rep_frac"] for r in rs], color="#4c72b0")
    axs[2].set_ylim(min(99.0, min(100 * r["rep_frac"] for r in rs) - 0.1), 100.02)
    axs[2].set_ylabel("repulsive readings (%)")
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    fig.suptitle("Matched experiments (B): each variant changes one property of the anchor", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "matched.png", dpi=140)
    plt.close(fig)


def fig_c_model(rows):
    pts = []
    for r in rows:
        if r["algo"] == "C" and not r["failed"]:
            for c in _load(ROOT / r["path"]).get("choice", {}).get("bo", []):
                pts.append((c["pred_margin"], c["pred_margin_sd"], c["measured_margin"], c["pred_lnf"], c["pred_lnf_sd"],
                            np.log(c["fmax"]), c["p_stable"], c["nonrep"] == 0 and c["measured_margin"] >= 3))
    if not pts:
        return None
    P = np.array(pts, float)
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    axs[0].errorbar(P[:, 0], P[:, 2], xerr=2 * P[:, 1], fmt="o", ms=4, alpha=0.7, color=COL["C"])
    lim = [min(P[:, 0].min(), P[:, 2].min()) - 2, max(P[:, 0].max(), P[:, 2].max()) + 2]
    axs[0].plot(lim, lim, "k--", lw=0.7)
    axs[0].set_xlabel("GP predicted margin (deg, +-2 sd)")
    axs[0].set_ylabel("measured margin (deg)")
    axs[1].errorbar(np.exp(P[:, 3]) / NN, np.exp(P[:, 5]) / NN, fmt="o", ms=4, alpha=0.7, color=COL["C"])
    lim = [np.exp(min(P[:, 3].min(), P[:, 5].min())) / NN * 0.8, np.exp(max(P[:, 3].max(), P[:, 5].max())) / NN * 1.2]
    axs[1].plot(lim, lim, "k--", lw=0.7)
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("GP predicted peak force (nN)")
    axs[1].set_ylabel("measured (nN)")
    within = np.mean(np.abs(P[:, 2] - P[:, 0]) <= 2 * P[:, 1])
    fig.suptitle(f"C's proposals: {len(P)} points, margin within 2 sd for {100*within:.0f} %, "
                 f"predicted P(stable) mean {P[:, 6].mean():.2f} vs observed {P[:, 7].mean():.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "c_model.png", dpi=140)
    plt.close(fig)
    return dict(n=len(P), margin_within_2sd=float(within), mean_p_stable=float(P[:, 6].mean()),
                observed_stable=float(P[:, 7].mean()),
                median_abs_lnf_error=float(np.median(np.abs(P[:, 5] - P[:, 3]))))


def fig_images(rows):
    plt = _plt()
    for st in ("dev", "val", "blind", "blind2"):
        conds = sorted({r["cond"] for r in rows if r["set"] == st})
        have = {(r["cond"], r["algo"]): r for r in rows if r["set"] == st and r["rep"] in (0, 1)}
        algos = [a for a in ("A", "B", "C", "B2") if any((c, a) in have for c in conds)]
        if not conds or len(algos) < 2:
            continue
        cols = [(a, ch) for a in algos for ch in ("Height", "Phase", "MaxForce", "tr-rt")]
        fig, axs = plt.subplots(len(conds), len(cols), figsize=(1.45 * len(cols), 1.25 * len(conds) + 0.6), squeeze=False)
        for i, c in enumerate(conds):
            for j, (a, chn) in enumerate(cols):
                ax = axs[i, j]
                ax.set_xticks([])
                ax.set_yticks([])
                r = have.get((c, a))
                if r is None or r["failed"]:
                    ax.text(0.5, 0.5, "failed" if r else "", ha="center", va="center", fontsize=6, transform=ax.transAxes)
                    continue
                d = _load(ROOT / r["path"])
                if chn == "tr-rt":
                    tr = np.array([ln["data"]["Height"]["Trace"] for ln in d["lines"]], float)
                    rt = np.array([ln["data"]["Height"]["Retrace"] for ln in d["lines"]], float)
                    img = (tr - np.nanmedian(tr, 1, keepdims=True)) - (rt - np.nanmedian(rt, 1, keepdims=True))
                    ax.imshow(img / NM, cmap="RdBu", vmin=-2, vmax=2, aspect="auto")
                elif chn == "Phase":
                    img = np.array([ln["data"]["Phase"]["Trace"] for ln in d["lines"]], float)
                    ax.imshow(img, cmap="coolwarm", vmin=60, vmax=120, aspect="auto")
                    ys, xs = np.where(img >= 90)
                    ax.plot(xs, ys, "kx", ms=2)
                elif chn == "MaxForce":
                    img = np.array([ln["data"]["MaxForce"]["Trace"] for ln in d["lines"]], float) / NN
                    ax.imshow(img, cmap="magma", vmin=0, vmax=np.nanpercentile(img, 99.5), aspect="auto")
                else:
                    img = np.array([ln["data"]["Height"]["Trace"] for ln in d["lines"]], float)
                    img = img - np.nanmedian(img, axis=1, keepdims=True)
                    lo, hi = np.nanpercentile(img, [1, 99])
                    ax.imshow(img, cmap="afmhot", vmin=lo, vmax=hi, aspect="auto")
                if i == 0:
                    ax.set_title(f"{a} {chn}", fontsize=6)
                if chn == "Height":
                    ax.set_xlabel(f"{100*r['rep_frac']:.2f}%  {r['fmax_nN']:.0f} nN", fontsize=5, labelpad=1)
                if j == 0:
                    ax.set_ylabel(c, fontsize=5)
        fig.suptitle(f"{st}: trace images. Phase: blue repulsive, red attractive, x = reading >= 90 deg; "
                     "MaxForce scaled to its 99.5th percentile; tr-rt: trace minus retrace height (+-2 nm)", fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / f"images_{st}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    rows = table()
    write(rows)
    fig_pareto(rows)
    fig_maps()
    fig_probability(rows)
    fig_matched(rows)
    cm = fig_c_model(rows)
    if cm:
        (RES / "c2x" / "c_model_accuracy.json").write_text(json.dumps(cm, indent=1), encoding="utf8")
        print("C model:", cm)
    fig_images(rows)
