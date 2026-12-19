"""Evaluate the Challenge-1 comparison from saved runs (offline; reads Truth for scoring only).

Inputs: results/bench/<cond>_{default,c1}.json (original default and algorithm A on the dev
set) and results/c1x/<set>/*.json (new live runs). Outputs:
  results/c1x/summary.csv          one row per run
  results/c1x/summary.md           ranking tables (compliance, fidelity, worst case, cost)
  figures/c1x/pareto.png           tuning-peak/cap vs final error relative to the default
  figures/c1x/convergence.png      tuning-line force (fraction of the cap) per algorithm
  figures/c1x/force_pred.png       C's predicted vs measured tuning force
  figures/c1x/images_<set>.png     final images side by side
  figures/c1x/excursions.csv       every over-cap line, with its phase and setting

A run that raised an exception (<stem>.error.txt and no <stem>.json) counts as a failed run:
it delivered no image, so it is counted as neither tuning- nor final-compliant. A run that
declined to image because the cap was infeasible ("declined": true, postfix set) applied no
final force: it is final-compliant, with no image and no fidelity.

Images are 32 lines x 128 points; the pixels are not independent replicates, so the unit of
comparison is the run (one sample condition), and the ranking is per condition.

  py -3.14 scripts/c1x_analyze.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from afmac.c1x import safety  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures" / "c1x"
NM, NN = 1e-9, 1e-9
ALGOS = ["default", "A", "B", "C"]
COL = {"default": "#9a9a9a", "A": "#4c72b0", "B": "#dd8452", "C": "#55a868"}


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def _ledger_from_a(d):
    """Algorithm A's saved runs predate the ledger: rebuild it from its lines."""
    L = safety.ForceLedger(d["f_max"])
    for s in d["tuning_lines"]:
        L.record("tuning", s["A0"], s["r"], s["gain"], s["rate"], s["fmax"])
    inst = d["instrument"]
    for ln in d["lines"]:
        mf = np.concatenate([np.asarray(ln["data"]["MaxForce"][k], float) for k in ("Trace", "Retrace")])
        ap = ln["applied"]
        A0 = (ap.get("drive_amp") or 0) * inst["m_per_drive_volt"]
        L.record("final", A0, (ln.get("setpoint") or 0) / A0 if A0 else np.nan, ap.get("gain") or 0,
                 ap.get("scan_rate") or 0, float(np.nanmax(mf)))
    return dict(tuning=L.summary("tuning"), final=L.summary("final"),
                violations=L.violations, cap_nN=L.cap / NN)


def runs():
    """Yield (set, cond, algo, rep, path) for every saved run."""
    for p in sorted((RES / "bench").glob("c0*_c1.json")):
        yield "dev", p.stem[:-3], "A", 0, p
    for p in sorted((RES / "bench").glob("c0*_default.json")):
        yield "dev", p.stem[:-8], "default", 0, p
    for st in ("dev", "val", "blind", "repeat", "postfix"):
        found = list((RES / "c1x" / st).glob("*.json"))
        found += [e for e in (RES / "c1x" / st).glob("*.error.txt")
                  if not (e.parent / (e.name[:-len(".error.txt")] + ".json")).exists()]
        for p in sorted(found):
            parts = p.name.split(".")[0].split("_")
            rep = 0
            if parts[-1].startswith("r") and parts[-1][1:].isdigit():
                rep = int(parts[-1][1:])
                parts = parts[:-1]
            yield st, "_".join(parts[:-1]), parts[-1], rep, p


def row(st, cond, algo, rep, p):
    if p.name.endswith(".error.txt"):
        last = [ln for ln in p.read_text(encoding="utf8").splitlines() if ln.strip()][-1]
        nan = np.nan
        return dict(set=st, cond=cond, algo=algo, rep=rep, cap_nN=nan, tuning_lines=nan, tuning_peak_nN=nan,
                    tuning_over=nan, tuning_compliant=False, final_peak_nN=nan, final_p99_nN=nan,
                    final_compliant=False, feedback_nm=nan, feedback_p99_nm=nan, topo_nm=nan,
                    trace_retrace_nm=nan, relief_nm=nan, A0_nm=nan, r=nan, gain=nan, rate=nan, seconds=nan,
                    path=str(p.relative_to(ROOT)), failed=True, declined=False, error=last[:160])
    d = _load(p)
    if d.get("declined"):
        tl, nan = d["ledger"]["tuning"], np.nan
        return dict(set=st, cond=cond, algo=algo, rep=rep, cap_nN=d["f_max"] / NN, tuning_lines=tl.get("lines", 0),
                    tuning_peak_nN=tl.get("fmax_nN", 0.0), tuning_over=tl.get("over_cap_lines", 0),
                    tuning_compliant=tl.get("compliant", True), final_peak_nN=nan, final_p99_nN=nan,
                    final_compliant=True, feedback_nm=nan, feedback_p99_nm=nan, topo_nm=nan, trace_retrace_nm=nan,
                    relief_nm=nan, A0_nm=nan, r=nan, gain=nan, rate=nan, seconds=d.get("total_seconds", nan),
                    path=str(p.relative_to(ROOT)), failed=False, declined=True,
                    error=d["choice"].get("reason", "cap infeasible"))
    s = d["score"]
    cap = d.get("f_max") or (d.get("condition") or {}).get("f_limit")
    if cap is None:                       # dev default runs: the cap of the matching A run
        cap = _load(RES / "bench" / f"{cond}_c1.json")["f_max"]
    if algo == "default":
        led = dict(tuning=dict(lines=0), final=dict(fmax_nN=s["fmax_nN"], compliant=s["fmax_nN"] <= cap / NN,
                                                     over_cap_lines=None), violations=[])
    elif "ledger" in d:
        led = d["ledger"]
    else:
        led = _ledger_from_a(d)
    ch = d.get("choice", {})
    tl = led["tuning"]
    return dict(set=st, cond=cond, algo=algo, rep=rep, cap_nN=cap / NN,
                tuning_lines=tl.get("lines", 0), tuning_peak_nN=tl.get("fmax_nN", 0.0),
                tuning_over=tl.get("over_cap_lines", 0), tuning_compliant=tl.get("compliant", True),
                final_peak_nN=s["fmax_nN"], final_p99_nN=s["f99_nN"], final_compliant=bool(s["fmax_nN"] <= cap / NN),
                feedback_nm=s["feedback_err_nm"], feedback_p99_nm=s["feedback_p99_nm"], topo_nm=s["topo_err_nm"],
                trace_retrace_nm=s["trace_retrace_nm"], relief_nm=s["truth_rms_nm"],
                A0_nm=(ch.get("A0") or np.nan) / NM, r=ch.get("r", np.nan), gain=ch.get("gain", np.nan),
                rate=ch.get("rate", np.nan), seconds=d.get("total_seconds", np.nan), path=str(p.relative_to(ROOT)),
                failed=False, declined=False, error="")


def table():
    rows = [row(*r) for r in runs()]
    base = {(r["set"], r["cond"]): r["feedback_nm"] for r in rows if r["algo"] == "default"}
    for r in rows:
        b = base.get((r["set"] if r["set"] != "repeat" else "dev", r["cond"]))
        r["vs_default"] = r["feedback_nm"] / b - 1 if b else np.nan
    return rows


def ranking(rows):
    """Per set and algorithm: compliance first, then fidelity, worst case, cost."""
    g = defaultdict(list)
    for r in rows:
        g[(r["set"], r["algo"])].append(r)
    out = []
    for (st, al), rs in sorted(g.items()):
        out.append(dict(set=st, algo=al, runs=len(rs), failed=sum(r["failed"] for r in rs),
                        declined=sum(r["declined"] for r in rs),
                        tuning_compliant=sum(r["tuning_compliant"] for r in rs),
                        final_compliant=sum(r["final_compliant"] for r in rs),
                        worst_tuning_peak_over_cap=float(np.nanmax([r["tuning_peak_nN"] / r["cap_nN"] for r in rs])),
                        median_vs_default=float(np.nanmedian([r["vs_default"] for r in rs])),
                        worst_vs_default=float(np.nanmax([r["vs_default"] for r in rs])),
                        median_tuning_lines=float(np.nanmedian([r["tuning_lines"] for r in rs])),
                        median_seconds=float(np.nanmedian([r["seconds"] for r in rs]))))
    return out


def paired(rows, a="A", b="B"):
    """Per condition, b's final error relative to a's (same set, first repeat)."""
    idx = {(r["set"], r["cond"], r["algo"]): r for r in rows if r["rep"] in (0, 1)}
    out = []
    for (st, cond, al), r in idx.items():
        if al == b and (st, cond, a) in idx and np.isfinite(r["feedback_nm"]) \
                and np.isfinite(idx[(st, cond, a)]["feedback_nm"]):
            ra = idx[(st, cond, a)]
            out.append(dict(set=st, cond=cond, ratio=r["feedback_nm"] / ra["feedback_nm"],
                            lines_a=ra["tuning_lines"], lines_b=r["tuning_lines"],
                            peak_a=ra["tuning_peak_nN"] / ra["cap_nN"], peak_b=r["tuning_peak_nN"] / r["cap_nN"]))
    return out


def write(rows):
    (RES / "c1x").mkdir(parents=True, exist_ok=True)
    with open(RES / "c1x" / "summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = ["# Challenge 1: A vs B vs C (generated by scripts/c1x_analyze.py)\n",
          "A failed run (exception, no image) counts as neither tuning- nor final-compliant.\n",
          "| set | algorithm | runs | failed | declined | tuning within cap | final within cap | worst tuning peak / cap | "
          "median error vs default | worst error vs default | median tuning lines | median time (s) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ranking(rows):
        md.append(f"| {k['set']} | {k['algo']} | {k['runs']} | {k['failed']} | {k['declined']} | {k['tuning_compliant']}/{k['runs']} | "
                  f"{k['final_compliant']}/{k['runs']} | {k['worst_tuning_peak_over_cap']:.2f} | "
                  f"{100*k['median_vs_default']:+.0f} % | {100*k['worst_vs_default']:+.0f} % | "
                  f"{k['median_tuning_lines']:.0f} | {k['median_seconds']:.0f} |")
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        pr = paired(rows, a, b)
        if pr:
            rat = np.array([p["ratio"] for p in pr])
            md.append(f"\n{b} vs {a}, same conditions (n = {len(pr)}): final error ratio median "
                      f"{np.median(rat):.3f}, range {rat.min():.3f}-{rat.max():.3f}; {b} better on "
                      f"{int((rat < 0.97).sum())}, within 3 % on {int((abs(rat - 1) <= 0.03).sum())}, "
                      f"worse on {int((rat > 1.03).sum())}.")
    md.append("\nFailed runs:")
    md += [f"- {r['set']} {r['cond']} {r['algo']}: {r['error']}" for r in rows if r["failed"]] or ["- none"]
    md.append("\nDeclined (cap infeasible, no final image):")
    md += [f"- {r['set']} {r['cond']} {r['algo']}: tuning peak {r['tuning_peak_nN']:.2f} nN over "
           f"{r['tuning_lines']} lines; {r['error']}" for r in rows if r["declined"]] or ["- none"]
    (RES / "c1x" / "summary.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print("\n".join(md))


def figures(rows):
    rows_all, rows = rows, [r for r in rows if not (r["failed"] or r["declined"])]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    # Pareto: tuning peak / cap against final error relative to the default
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for al in ("A", "B", "C"):
        rs = [r for r in rows if r["algo"] == al and np.isfinite(r["vs_default"])]
        if rs:
            ax.scatter([r["tuning_peak_nN"] / r["cap_nN"] for r in rs], [100 * r["vs_default"] for r in rs],
                       c=COL[al], label=al, s=28, alpha=0.85, edgecolor="none")
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.text(1.03, ax.get_ylim()[1], "cap", va="top", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("peak force during tuning / cap")
    ax.set_ylabel("final feedback error vs twin defaults (%)")
    ax.legend(frameon=False)
    ax.set_title("Compliance during tuning vs final image quality (one point per run)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "pareto.png", dpi=150)
    plt.close(fig)

    # convergence: force per tuning line as a fraction of the cap
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, al in zip(axs, ("A", "B", "C")):
        for r in rows:
            if r["algo"] != al:
                continue
            d = _load(ROOT / r["path"])
            f = [s["fmax"] / (r["cap_nN"] * NN) for s in d.get("tuning_lines", [])]
            ax.plot(range(1, len(f) + 1), np.maximum(f, 1e-3), lw=0.9, alpha=0.7)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.axhline(0.5, color="k", lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_title(f"algorithm {al}", fontsize=10)
        ax.set_xlabel("tuning line")
    axs[0].set_ylabel("line peak force / cap")
    fig.tight_layout()
    fig.savefig(FIG / "convergence.png", dpi=150)
    plt.close(fig)

    # C: predicted vs measured tuning force
    pm = []
    for r in rows:
        if r["algo"] != "C":
            continue
        for p in _load(ROOT / r["path"])["choice"].get("predictions", []):
            if p.get("measured") is not None and p.get("sd") is not None:
                pm.append((p["mu"], p["sd"], p["measured"]))
    if pm:
        pm = np.array(pm)
        fl = safety.NN * 0.05
        fig, ax = plt.subplots(figsize=(4.6, 4.4))
        x, y = (np.exp(pm[:, 0]) - fl) / NN, (np.exp(pm[:, 2]) - fl) / NN
        ax.errorbar(np.maximum(x, 1e-3), np.maximum(y, 1e-3), fmt="o", ms=3, alpha=0.6, color=COL["C"])
        lim = [1e-3, max(x.max(), y.max()) * 2]
        ax.plot(lim, lim, "k--", lw=0.8)
        z = (pm[:, 2] - pm[:, 0]) / pm[:, 1]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("GP predicted peak force (nN)")
        ax.set_ylabel("measured peak force (nN)")
        ax.set_title(f"C force model: {np.mean(z <= 2):.0%} of lines within the 2-sigma bound", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / "force_pred.png", dpi=150)
        plt.close(fig)

    # final images side by side per set
    for st in ("dev", "val", "blind"):
        conds = sorted({r["cond"] for r in rows if r["set"] == st})
        have = {(r["cond"], r["algo"]): r for r in rows_all if r["set"] == st and r["rep"] in (0, 1)}
        algos = [a for a in ALGOS if any((c, a) in have for c in conds)]
        if not conds or len(algos) < 2:
            continue
        fig, axs = plt.subplots(len(conds), len(algos), figsize=(2.3 * len(algos), 1.6 * len(conds)), squeeze=False)
        for i, c in enumerate(conds):
            for j, a in enumerate(algos):
                ax = axs[i, j]
                ax.set_xticks([])
                ax.set_yticks([])
                r = have.get((c, a))
                if r is None:
                    ax.set_visible(False)
                    continue
                if r["failed"] or r["declined"]:
                    ax.text(0.5, 0.5, f"{a}: {'run failed' if r['failed'] else 'declined (infeasible)'}\n(see summary.md)", ha="center", va="center",
                            fontsize=7, transform=ax.transAxes)
                    if j == 0:
                        ax.set_ylabel(c, fontsize=7)
                    continue
                d = _load(ROOT / r["path"])
                img = np.array([ln["data"]["Height"]["Trace"] for ln in d["lines"]], float)
                img = img - np.nanmedian(img, axis=1, keepdims=True)
                lo, hi = np.nanpercentile(img, [1, 99])
                ax.imshow(img / NM, cmap="afmhot", vmin=lo / NM, vmax=hi / NM, aspect="auto")
                ax.set_title(f"{a}: {r['feedback_nm']:.2f} nm, {r['final_peak_nN']:.2f}/{r['cap_nN']:g} nN",
                             fontsize=7)
                if j == 0:
                    ax.set_ylabel(c, fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / f"images_{st}.png", dpi=130)
        plt.close(fig)

    # every excursion
    with open(FIG / "excursions.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["set", "cond", "algo", "rep", "phase", "line", "A0_nm", "r", "gain", "rate", "fmax_nN", "cap_nN"])
        for r in rows_all:
            if r["algo"] == "default" or r["failed"]:
                continue
            d = _load(ROOT / r["path"])
            led = d["ledger"] if "ledger" in d else _ledger_from_a(d)
            for v in led["violations"]:
                w.writerow([r["set"], r["cond"], r["algo"], r["rep"], v["phase"], v["index"], v["A0"] / NM,
                            v["r"], v["gain"], v["rate"], v["fmax"] / NN, r["cap_nN"]])


if __name__ == "__main__":
    rows = table()
    write(rows)
    figures(rows)
