"""Analysis of the Challenge-3 benchmark (offline; Truth is used here for SCORING only).

Unit of comparison: one condition (sample x probe).  Pixels are never treated as replicates.

Acceptance criteria, FROZEN on 2026-12-16 ~22:45 EST before any val/blind result existed:
  coverage   >= 99.9 % of all readings attractive (phase > 90 deg; exactly 90 counts as not)
             (100 % and 99 % are reported as well)
  force      f99 <= 2 nN and peak <= 6 nN (A's engineering thresholds, not organizer rules)
  fidelity   (offline, against Truth and the twin-default image at 1 Hz of the same sample)
             topo error <= max(1.25 x default, default + 0.5 nm)  and
             relief retention (median line p1-p99 height range / default's) >= 0.85
A run "qualifies" when all three hold.
Algorithm versions: B1/C1/D1 = the first dev pass (dev files without a suffix); B/C/D = v2,
frozen 2026-12-16 ~23:20 EST after the dev set and before val/blind (dev files *_v2.json).  Ranking (provisional): qualified runs, then median
effective rate (lines / frame instrument time), then median total instrument time
(tuning + frame), then median wall time.

  py -3.14 scripts/c3x_analyze.py
writes results/c3x/summary.csv, summary.md and figures in results/c3x/figures/.
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from afmac.c3x import features as F  # noqa: E402

NM, NN = 1e-9, 1e-9
OUT = ROOT / "results" / "c3x"
FIG = OUT / "figures"
SETS = ("dev", "val", "blind", "repeat", "fix", "blind3")
ALGOS = ("default", "A", "B1", "C1", "D1", "B", "C", "D", "B3")
COLORS = dict(default="#888888", A="#d95f02", B="#1b9e77", C="#7570b3", D="#e7298a", B1="#a6dba0", C1="#c2a5cf",
              D1="#f1b6da", B3="#386cb0")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def runs():
    """(set, cond, algo, path) for every saved run; dev A/default come from results/bench."""
    out = []
    for s in SETS:
        d = OUT / s
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json")):
            stem = p.stem
            if stem.endswith("_r2"):
                stem = stem[:-3]
            v2 = stem.endswith("_v2")
            if v2:
                stem = stem[:-3]
            cond, algo = stem.rsplit("_", 1)
            if s == "dev" and algo in ("B", "C", "D") and not v2:
                algo += "1"                       # first dev pass, before the v2 rules
            out.append((s, cond, algo, p))
        if s == "dev":
            for p in sorted((ROOT / "results" / "bench").glob("c0*_c3.json")):
                out.append((s, p.stem[:-3], "A", p))
            for p in sorted((ROOT / "results" / "bench").glob("c0*_default.json")):
                out.append((s, p.stem[:-8], "default", p))
    return out


def relief(lines):
    H = np.array([np.asarray(d["data"]["Height"]["Trace"], float) for d in lines])
    H = H - np.median(H, axis=1, keepdims=True)
    lo, hi = np.percentile(H, [1, 99], axis=1)
    return float(np.median(hi - lo))


def row(s, cond, algo, p):
    d = load(p)
    lines = d["lines"]
    ch = d.get("choice") or {}
    A0 = ch.get("A0")
    A_sp = A0 * ch["r"] if A0 else None
    im = d.get("image") or F.image_features(lines, A0, A_sp)
    sc = d["score"]
    T = d.get("tuning_lines") or []
    rate_of = [((x.get("applied") or {}).get("scan_rate") or d["scan"]["scan_rate"]) for x in lines]
    frame = sum(1 / r for r in rate_of)
    tune = sum(1 / t["rate"] for t in T)
    cond_d = d.get("condition") or {}
    r = dict(set=s, cond=cond, algo=algo, probe=cond_d.get("probe", "AC240"),
             profile=(cond_d.get("params") or {}).get("profile", cond.split("_", 1)[1]),
             final_rate=d.get("final_rate", d["scan"]["scan_rate"]), effective_rate=len(lines) / frame,
             frame_sim_s=frame, tuning_lines=len(T), tuning_sim_s=tune, total_sim_s=tune + frame,
             wall_s=d.get("total_seconds"), A0_nm=A0 / NM if A0 else None, r=ch.get("r"), gain=ch.get("gain"),
             att_frac=im["att_frac"], nonatt=im["nonatt"], lines_affected=im["lines_affected"],
             pass_100=im["pass_100"], pass_999=im["pass_999"], pass_99=im["pass_99"],
             fmax_nN=im["fmax_nN"], f99_nN=im["f99_nN"], fmed_nN=im["fmed_nN"], n_spike6=im["n_spike6"],
             touch_frac=im["touch_frac"], force_only_frac=im.get("force_only_frac"),
             att_low_force_frac=im.get("att_low_force_frac"), tune_fmax_nN=max((t["fmax"] for t in T), default=0) / NN,
             topo_nm=sc["topo_err_nm"], feedback_nm=sc["feedback_err_nm"], tr_rt_nm=sc["trace_retrace_nm"],
             relief_nm=relief(lines), truth_rms_nm=sc["truth_rms_nm"],
             guard_changes=sum(1 for g in d.get("guard", []) if g.get("action") not in ("hold", None)),
             feasible=ch.get("feasible", True), force_limits=ch.get("force_limits"))
    for k, v in im.get("classes", {}).items():
        r[f"cls_{k}"] = v
    return r, d


def corr_with(d, ref):
    """Median per-line correlation of the trace heights with the reference image (same sampling)."""
    cs = []
    for a, b in zip(d["lines"], ref["lines"]):
        x = np.asarray(a["data"]["Height"]["Trace"], float)
        y = np.asarray(b["data"]["Height"]["Trace"], float)
        if x.std() > 0 and y.std() > 0:
            cs.append(np.corrcoef(x, y)[0, 1])
    return float(np.median(cs)) if cs else None


def judge(rows, docs=None):
    by = {(r["set"], r["cond"]): r for r in rows if r["algo"] == "default"}
    for r in rows:                      # fix/repeat runs use the default image of the condition's own set
        if r["algo"] == "default":
            by.setdefault(("any", r["cond"]), r)
    for r in rows:
        if (r["set"], r["cond"]) not in by and ("any", r["cond"]) in by:
            by[(r["set"], r["cond"])] = by[("any", r["cond"])]
    if docs:
        for r in rows:
            ref = docs.get((r["set"], r["cond"], "default")) or next(
                (d for k, d in docs.items() if k[1] == r["cond"] and k[2] == "default"), None)
            me = docs.get((r["set"], r["cond"], r["algo"]))
            r["corr_default"] = corr_with(me, ref) if ref and me else None
    for r in rows:
        dft = by.get((r["set"], r["cond"]))
        r["force_ok"] = r["f99_nN"] <= 2 and r["fmax_nN"] <= 6
        if dft is None:
            r["fid_ok"] = None
        else:
            lim = max(1.25 * dft["topo_nm"], dft["topo_nm"] + 0.5)
            r["relief_ret"] = r["relief_nm"] / dft["relief_nm"] if dft["relief_nm"] > 0 else None
            r["topo_vs_default"] = r["topo_nm"] / dft["topo_nm"]
            r["fid_ok"] = r["topo_nm"] <= lim and (r["relief_ret"] or 0) >= 0.85
        r["qualifies"] = bool(r["pass_999"] and r["force_ok"] and r["fid_ok"])
        r["speedup_frame"] = r["effective_rate"] / 1.0
        r["speedup_total"] = 32.0 / r["total_sim_s"]


def sign_p(wins, n):
    """Two-sided exact sign test."""
    if n == 0:
        return None
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(rows, a, b, key, lower_better=False, sets=None):
    ka = {(r["set"], r["cond"]): r for r in rows if r["algo"] == a and (sets is None or r["set"] in sets)}
    kb = {(r["set"], r["cond"]): r for r in rows if r["algo"] == b and (sets is None or r["set"] in sets)}
    common = sorted(set(ka) & set(kb))
    rat = [kb[c][key] / ka[c][key] for c in common if ka[c][key]]
    wins = sum(1 for c in common if (kb[c][key] < ka[c][key]) == lower_better and kb[c][key] != ka[c][key])
    return dict(n=len(common), median_ratio=float(np.median(rat)) if rat else None,
                min=float(min(rat)) if rat else None, max=float(max(rat)) if rat else None,
                wins=wins, p=sign_p(wins, len(common)))


def crashes():
    """(set, cond, algo, first error line) for every run that ended in an error file (none dropped)."""
    out = []
    for s in SETS:
        for p in sorted((OUT / s).glob("*.error.txt")) if (OUT / s).exists() else []:
            stem = p.name[:-len(".error.txt")]
            stem = stem[:-3] if stem.endswith("_r2") else stem
            v2 = stem.endswith("_v2")
            stem = stem[:-3] if v2 else stem
            cond, algo = stem.rsplit("_", 1)
            txt = p.read_text(encoding="utf8").strip().splitlines()
            out.append((s, cond, algo, txt[-1] if txt else ""))
    return out


def summarize(rows):
    lines = ["# Challenge 3 benchmark summary", "",
             "Generated by scripts/c3x_analyze.py. Unit = condition. Criteria frozen before val/blind (see script header).", ""]
    for s in SETS + ("all-but-repeat",):
        sub = [r for r in rows if (r["set"] == s if s != "all-but-repeat" else r["set"] in ("dev", "val", "blind"))]
        if not sub:
            continue
        lines += [f"## {s}", "", "| algo | n | crashed | qualifies | 100 % | >=99.9 % | median eff. rate (Hz) | median frame s | "
                  "median tuning sim-s | median total sim-s | median wall s | median peak nN | median f99 nN | "
                  "max tuning peak nN | median topo nm |", "|" + "---|" * 15]
        for a in ALGOS:
            x = [r for r in sub if r["algo"] == a]
            if not x:
                continue
            med = lambda k: float(np.median([r[k] for r in x if r[k] is not None]))  # noqa: E731
            q = sum(1 for r in x if r["qualifies"])
            nq = sum(1 for r in x if r["fid_ok"] is not None)
            nc = sum(1 for c in CRASHES if c[2] == a and (c[0] == s if s != "all-but-repeat" else c[0] in ("dev", "val", "blind")))
            lines.append(f"| {a} | {len(x)} | {nc} | {q}/{nq + nc} | {sum(r['pass_100'] for r in x)} | {sum(r['pass_999'] for r in x)} | "
                         f"{med('effective_rate'):.2f} | {med('frame_sim_s'):.1f} | {med('tuning_sim_s'):.1f} | "
                         f"{med('total_sim_s'):.1f} | {med('wall_s'):.0f} | {med('fmax_nN'):.2f} | {med('f99_nN'):.2f} | "
                         f"{max(r['tune_fmax_nN'] for r in x):.0f} | {med('topo_nm'):.2f} |")
        lines.append("")
    lines += ["## Coverage by definition (median over runs; dev+val+blind)", "",
              "phase-only = phase > 90; force-only = MaxForce <= 0.5 nN; combined = both on the same reading.", "",
              "| algo | phase-only | force-only | combined | runs 100 % | >= 99.9 % | >= 99 % | median corr. with default image |",
              "|---|---|---|---|---|---|---|---|"]
    for a in ALGOS:
        x = [r for r in rows if r["algo"] == a and r["set"] != "repeat"]
        if not x:
            continue
        m = lambda k: float(np.median([r[k] for r in x if r.get(k) is not None])) if any(r.get(k) is not None for r in x) else float("nan")  # noqa: E731
        lines.append(f"| {a} | {100*m('att_frac'):.3f} % | {100*m('force_only_frac'):.2f} % | {100*m('att_low_force_frac'):.2f} % | "
                     f"{sum(r['pass_100'] for r in x)}/{len(x)} | {sum(r['pass_999'] for r in x)}/{len(x)} | "
                     f"{sum(r['pass_99'] for r in x)}/{len(x)} | {m('corr_default'):.3f} |")
    lines += ["", "## Paired comparisons (ratio = second / first; per condition, sign test)", "",
              "| pair | metric | sets | n | median ratio | range | second better on | p |", "|---|---|---|---|---|---|---|---|"]
    metrics = [("effective_rate", False), ("total_sim_s", True), ("wall_s", True), ("fmax_nN", True), ("f99_nN", True),
               ("topo_nm", True), ("tune_fmax_nN", True)]
    for a, b in (("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("B1", "B"), ("A", "B1"), ("A", "B3"), ("B", "B3")):
        for sets, lab in ((("dev", "val", "blind"), "dev+val+blind"), (("blind",), "blind"), (("blind3",), "blind3")):
            for k, low in metrics:
                c = paired(rows, a, b, k, low, sets)
                if c["n"]:
                    lines.append(f"| {a}->{b} | {k} | {lab} | {c['n']} | {c['median_ratio']:.2f} | {c['min']:.2f}-{c['max']:.2f} | "
                                 f"{c['wins']}/{c['n']} | {c['p']:.3f} |")
    lines += ["", "## Repeatability (dev run vs its repeat, same condition and version)", "",
              "| cond | algo | eff. rate dev / repeat | non-attr. dev / repeat | peak nN dev / repeat | total sim-s dev / repeat |",
              "|---|---|---|---|---|---|"]
    dev = {(r["cond"], r["algo"]): r for r in rows if r["set"] == "dev"}
    for r in sorted((r for r in rows if r["set"] == "repeat"), key=lambda r: (r["cond"], r["algo"])):
        d = dev.get((r["cond"], r["algo"]))
        if d:
            lines.append(f"| {r['cond']} | {r['algo']} | {d['effective_rate']:.2f} / {r['effective_rate']:.2f} | "
                         f"{d['nonatt']} / {r['nonatt']} | {d['fmax_nN']:.1f} / {r['fmax_nN']:.1f} | "
                         f"{d['total_sim_s']:.1f} / {r['total_sim_s']:.1f} |")
    lines += ["", "## B3 follow-up: B (as benchmarked) vs B3 on the same condition", "",
              "| cond | B set | eff. rate B / B3 | att % B / B3 | peak nN B / B3 | f99 nN B / B3 | total sim-s B / B3 | "
              "qualifies B / B3 | B3 force limits |", "|---|---|---|---|---|---|---|---|---|"]
    bb = {(r["cond"]): r for r in rows if r["algo"] == "B" and r["set"] in ("dev", "val", "blind")}
    for r in sorted((r for r in rows if r["algo"] == "B3" and r["set"] == "fix"), key=lambda r: r["cond"]):
        b = bb.get(r["cond"])
        if b:
            lines.append(f"| {r['cond']} | {b['set']} | {b['effective_rate']:.2f} / {r['effective_rate']:.2f} | "
                         f"{100*b['att_frac']:.3f} / {100*r['att_frac']:.3f} | {b['fmax_nN']:.1f} / {r['fmax_nN']:.1f} | "
                         f"{b['f99_nN']:.2f} / {r['f99_nN']:.2f} | {b['total_sim_s']:.1f} / {r['total_sim_s']:.1f} | "
                         f"{'yes' if b['qualifies'] else 'no'} / {'yes' if r['qualifies'] else 'no'} | {r.get('force_limits')} |")
    lines += ["", "## Crashed runs (counted as not qualifying; kept as *.error.txt)", ""]
    lines += [f"* {s} {c} {a}: {e}" for s, c, a, e in CRASHES] or ["* none"]
    lines += ["", "## Per run", "", "| set | cond | algo | rate | eff | tune sim-s | total sim-s | wall | att % | miss | classes | "
              "peak | f99 | tune peak | topo | relief ret | qual |", "|" + "---|" * 17]
    for r in sorted(rows, key=lambda r: (SETS.index(r["set"]), r["cond"], ALGOS.index(r["algo"]) if r["algo"] in ALGOS else 9)):
        cls = ",".join(f"{k[4:]}:{v}" for k, v in r.items() if k.startswith("cls_") and v)
        lines.append(f"| {r['set']} | {r['cond']} | {r['algo']} | {r['final_rate']:.2f} | {r['effective_rate']:.2f} | "
                     f"{r['tuning_sim_s']:.1f} | {r['total_sim_s']:.1f} | {r['wall_s'] or 0:.0f} | {100*r['att_frac']:.3f} | "
                     f"{r['nonatt']} | {cls} | {r['fmax_nN']:.1f} | {r['f99_nN']:.2f} | {r['tune_fmax_nN']:.0f} | "
                     f"{r['topo_nm']:.2f} | {r.get('relief_ret') or float('nan'):.2f} | {'yes' if r['qualifies'] else 'no'} |")
    return "\n".join(lines) + "\n"


def figures(rows, docs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        sub = [r for r in rows if r["set"] == s]
        if not sub:
            continue
        conds = sorted({r["cond"] for r in sub})
        fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        al = [a for a in ALGOS if any(r["algo"] == a for r in sub)]
        w = 0.8 / len(al)
        for j, a in enumerate(al):
            xs = [i + (j - (len(al) - 1) / 2) * w for i, c in enumerate(conds)]
            rr = [next((r for r in sub if r["cond"] == c and r["algo"] == a), None) for c in conds]
            ax[0].bar(xs, [r["effective_rate"] if r else 0 for r in rr], w, color=COLORS[a], label=a)
            ax[1].bar(xs, [r["tuning_sim_s"] if r else 0 for r in rr], w, color=COLORS[a], alpha=0.5)
            ax[1].bar(xs, [r["frame_sim_s"] if r else 0 for r in rr], w, bottom=[r["tuning_sim_s"] if r else 0 for r in rr],
                      color=COLORS[a])
            for x, r in zip(xs, rr):
                if r and not r["qualifies"] and r["fid_ok"] is not None:
                    ax[0].text(x, r["effective_rate"], "x", ha="center", va="bottom", fontsize=8)
        ax[0].set_ylabel("effective line rate (Hz)")
        ax[0].legend(ncol=5, fontsize=8)
        ax[0].set_title(f"{s}: effective rate (x = does not qualify)")
        ax[1].set_ylabel("instrument time (s)\npale = tuning, solid = frame")
        ax[1].axhline(32, color="k", lw=0.6, ls=":")
        ax[1].set_xticks(range(len(conds)), conds, rotation=30, ha="right", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"rate_time_{s}.png", dpi=120)
        plt.close(fig)
    # Pareto: effective rate vs topography error
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a in ALGOS:
        x = [r for r in rows if r["algo"] == a and r.get("topo_vs_default")]
        ax[0].scatter([r["effective_rate"] for r in x], [r["topo_vs_default"] for r in x], c=COLORS[a], label=a, s=22)
        ax[1].scatter([r["effective_rate"] for r in x], [max(r["fmax_nN"], 0.05) for r in x], c=COLORS[a], label=a, s=22)
    ax[0].set_xlabel("effective rate (Hz)")
    ax[0].set_ylabel("topography error / default's")
    ax[0].axhline(1.25, color="k", ls=":", lw=0.6)
    ax[1].set_xlabel("effective rate (Hz)")
    ax[1].set_ylabel("peak force in final image (nN)")
    ax[1].set_yscale("log")
    ax[1].axhline(6, color="k", ls=":", lw=0.6)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "pareto.png", dpi=120)
    plt.close(fig)
    # Tuning traces: peak force and rate per tuning line, A vs B (dev)
    dev = [(k, d) for k, d in docs.items() if k[0] == "dev" and k[2] in ("A", "B")]
    if dev:
        conds = sorted({k[1] for k, _ in dev})
        fig, ax = plt.subplots(2, len(conds), figsize=(2.6 * len(conds), 5), squeeze=False)
        for i, c in enumerate(conds):
            for a in ("A", "B"):
                d = docs.get(("dev", c, a))
                if not d:
                    continue
                T = d["tuning_lines"]
                ax[0, i].semilogy([max(t["fmax"] / NN, 0.05) for t in T], color=COLORS[a], label=a, lw=1)
                ax[1, i].plot([t["rate"] for t in T], color=COLORS[a], lw=1)
            ax[0, i].axhline(6, color="k", ls=":", lw=0.6)
            ax[0, i].set_title(c, fontsize=8)
            ax[1, i].set_xlabel("tuning line", fontsize=8)
        ax[0, 0].set_ylabel("line peak force (nN)")
        ax[1, 0].set_ylabel("rate (Hz)")
        ax[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "tuning_traces_dev.png", dpi=120)
        plt.close(fig)
    # Physics: trace-retrace growth with tau/dwell, from the rate-search lines of every B/C/D run
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (s_, c, a), d in docs.items():
        if a not in ("B", "C", "D") or not (d.get("choice") or {}).get("speed_steps"):
            continue
        inst, ch = d["instrument"], d["choice"]
        tau = inst["q"] / (math.pi * inst["f0"])
        pts = d["scan"]["points"]
        ref = [t for t in d["tuning_lines"] if abs(t["rate"] - 1.0) < 1e-9 and abs(t["A0"] - ch["A0"]) < 1e-15]
        if not ref:
            continue
        tr0 = ref[-1]["tr_rt"]
        st = [x for x in ch["speed_steps"] if not set(x["why"]) - {"fidelity"}]
        x = [tau * 2 * pts * x_["rate"] for x_ in st]
        col = "#1b9e77" if inst["k"] < 10 else "#d95f02"
        ax[0].scatter(x, [x_["tr_rt"] / tr0 for x_ in st], s=8, alpha=0.6, c=col)
        ax[1].scatter([x_["rate"] for x_ in st], [x_["tr_rt"] / NM for x_ in st], s=8, alpha=0.6, c=col)
    ax[0].set_xlabel("amplitude response time / pixel dwell   tau x 2 x points x rate")
    ax[0].set_ylabel("trace-retrace RMS / its 1 Hz value")
    ax[0].axhline(3, color="k", ls=":", lw=0.6)
    ax[0].set_yscale("log")
    ax[1].set_xlabel("line rate (Hz)")
    ax[1].set_ylabel("trace-retrace RMS (nm)")
    ax[1].set_yscale("log")
    ax[0].set_title("rate-search lines of B/C/D (green AC240)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "physics_tr_vs_tau_dwell.png", dpi=120)
    plt.close(fig)
    # D: rate per line in the final frame
    D = [(k, d) for k, d in docs.items() if k[2] == "D"]
    if D:
        fig, ax = plt.subplots(figsize=(8, 4))
        for (s, c, a), d in D:
            rr = [((x.get("applied") or {}).get("scan_rate") or d["scan"]["scan_rate"]) for x in d["lines"]]
            ax.plot(rr, lw=1, label=f"{s}/{c}")
        ax.set_xlabel("final-frame line")
        ax.set_ylabel("line rate (Hz)")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(FIG / "d_line_rates.png", dpi=120)
        plt.close(fig)
    # Images and non-attractive maps per set
    for s in SETS:
        conds = sorted({k[1] for k in docs if k[0] == s})
        if not conds:
            continue
        al = [a for a in ALGOS if any(k[0] == s and k[2] == a for k in docs)]
        fig, ax = plt.subplots(len(conds), 2 * len(al), figsize=(2.0 * 2 * len(al), 2.0 * len(conds)), squeeze=False)
        for i, c in enumerate(conds):
            for j, a in enumerate(al):
                d = docs.get((s, c, a))
                for q in (0, 1):
                    ax[i, 2 * j + q].set_xticks([])
                    ax[i, 2 * j + q].set_yticks([])
                if not d:
                    continue
                H = np.array([np.asarray(x["data"]["Height"]["Trace"], float) for x in d["lines"]])
                H = H - np.median(H, axis=1, keepdims=True)
                P = np.array([np.asarray(x["data"]["Phase"]["Trace"], float) for x in d["lines"]])
                Pr = np.array([np.asarray(x["data"]["Phase"]["Retrace"], float)[::-1] for x in d["lines"]])
                ax[i, 2 * j].imshow(H, cmap="afmhot", aspect="auto")
                ax[i, 2 * j + 1].imshow((P <= 90) | (Pr <= 90), cmap="Reds", vmin=0, vmax=1, aspect="auto")
                if i == 0:
                    ax[i, 2 * j].set_title(f"{a} height", fontsize=8)
                    ax[i, 2 * j + 1].set_title(f"{a} phase<=90", fontsize=8)
            ax[i, 0].set_ylabel(c, fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / f"images_{s}.png", dpi=100)
        plt.close(fig)


CRASHES = []


def main():
    CRASHES.extend(crashes())
    rows, docs = [], {}
    for s, cond, algo, p in runs():
        try:
            r, d = row(s, cond, algo, p)
        except Exception as e:  # noqa: BLE001
            print(f"cannot score {p.name}: {e}")
            continue
        rows.append(r)
        docs[(s, cond, algo)] = d
    judge(rows, docs)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows)
    (OUT / "summary.md").write_text(md, encoding="utf8")
    figures(rows, docs)
    print(md[:6000])


if __name__ == "__main__":
    main()
