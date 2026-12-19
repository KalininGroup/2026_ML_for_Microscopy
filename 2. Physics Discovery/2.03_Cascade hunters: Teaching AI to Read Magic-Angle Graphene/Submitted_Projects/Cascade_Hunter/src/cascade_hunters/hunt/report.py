"""One Markdown report of a full run (task 2 and task 3), for the CI summary and the results artifact.

    python -m cascade_hunters.hunt.report --out results/REPORT.md

Reads what the pipeline wrote: results/g0_*.json, results/g1.json, .hunt_cache/{dev,test}, submissions/*.csv,
models/calibration.json, explore/*/summary.json, explore/qmc_features.json, explore/qmc_blind.json. Missing pieces
are reported as missing, not skipped silently.
"""
import argparse, csv, glob, json
from pathlib import Path
import numpy as np


def _load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def _cache(split):
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f".hunt_cache/{split}/*.json"))]


def task2(lines):
    lines.append("## Task 2: identify the generating cascade\n")
    for split in ("test", "dev"):
        g0 = _load(f"results/g0_{split}.json")
        if g0:
            q = lambda x: f"median {np.median(x):.1e}, max {np.max(x):.1e}"
            lines.append(f"- **G0 ({split})**: current roughness {q(g0['observed'])}; generator without current noise "
                         f"{q(g0['ref_noise_free'])}, with 0.005 nA {q(g0['ref_noisy'])} -> **{g0['verdict']}**")
    g1 = _load("results/g1.json")
    if g1:
        lines.append(f"- **G1**: operator vs generator {g1['max_rel_diff']:.1e}; misfit at the true parameters "
                     f"{g1['max_misfit']:.1e}")
    cal = _load("models/calibration.json")
    if cal:
        lines.append(f"- **Calibration**: tau = {cal['tau']:.3f} ({cal.get('source', '')})")
    dev = _cache("dev")
    if dev:
        from ..io import dev_answers, theory_index
        from ..score import score, report
        from .decide import probabilities, decide, near_matrix
        ans = dev_answers(); idx = theory_index(); A = near_matrix(idx)
        tau = cal["tau"] if cal else 0.5
        sub = {r["id"]: decide(probabilities(r["misfit"], tau), idx, A) for r in dev}
        res = score(sub, {r["id"]: ans[r["id"]] for r in dev})
        true_best = sum(min(r["misfit"], key=r["misfit"].get) == ans[r["id"]]["cascade"] for r in dev)
        lines.append(f"- **Dev ({len(dev)} maps, answers known)**: true cascade has the lowest misfit on "
                     f"{true_best}/{len(dev)}\n\n```\n{report(res)}\n```")
    test = _cache("test")
    if test:
        best = np.array([min(r["misfit"].values()) for r in test])
        lv = {l: sum(r["level"] == l for r in test) for l in ("easy", "medium", "hard")}
        flagged = [r["id"] for r in test if min(r["misfit"].values()) > 1e-3]
        rescued = [r["id"] for r in test if any(w.get("k") == "rescue" for w in r.get("widening", []))]
        lines.append(f"- **Test ({len(test)} maps; {lv})**: best misfit per column median {np.median(best):.1e}, "
                     f"95th pct {np.percentile(best, 95):.1e}, max {best.max():.1e}; above 1e-3 (no convincing fit): "
                     f"{flagged or 'none'}; rescued: {rescued or 'none'}")
        sub = Path("submissions/hunter_test.csv")
        if sub.exists():
            rows = list(csv.DictReader(open(sub)))
            lines.append(f"- **Submission**: `{sub}` ({len(rows)} rows)")
    lines.append("")


def task3(lines):
    lines.append("## Task 3: real samples (blind fit; measured twist angle read afterwards)\n")
    sums = [json.loads(Path(f).read_text()) for f in sorted(glob.glob("explore/*/summary.json"))]
    if not sums:
        lines.append("_no explore results_\n")
    else:
        lines.append("| panel | channel | cols x bias | best cascade | theta | eps | w0/w1 | chi2/dof | misfit/col | "
                     "measured twist | top 5 (theta, eps, w0/w1) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in sums:
            b = s["best"]
            top = "; ".join(f"{t['theta']:.2f}, {t['eps']:.0f}, {t['w0w1']:.1f}" for t in s["top5"])
            lines.append(f"| {s['dataset']}/{s['panel']} | {s['channel']} | {s.get('n_cols', '?')} x "
                         f"{s.get('n_bias', '?')} | {b['cascade']} | {b['theta']:.2f} | {b['eps']:.0f} | "
                         f"{b['w0w1']:.1f} | {b['chi2_dof']:.0f} | {b.get('misfit_col', float('nan')):.3f} | "
                         f"{s.get('measured_twist_deg')} | {top} |")
        lines.append("")
        lines.append("Fitted instrument parameters of the best cascade:\n")
        for s in sums:
            b = s["best"]
            keys = ("V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip", "T_exp", "V_mod", "sigma_E", "sigma_nu", "r_cf")
            lines.append(f"- {s['dataset']}/{s['panel']}: " + ", ".join(f"{k} {b[k]:.3g}" for k in keys if k in b)
                         + f"; prior penalty {b['prior_penalty']:.1f}")
        lines.append("")
    analyses = {Path(f).parent.name: json.loads(Path(f).read_text()) for f in sorted(glob.glob("explore/*/analysis.json"))}
    if sums:
        lines.append("### Beyond the grid: the CT-QMC reference (and the IPT twin) as candidates\n")
        for s in sums:
            if s.get("extra"):
                lines.append(f"- {s['dataset']}/{s['panel']}: best IPT node chi2/dof {s['best']['chi2_dof']:.0f}; "
                             + ", ".join(f"{Path(e['cascade']).name} {e['chi2_dof']:.0f}" for e in s["extra"]))
        lines.append("")
    if analyses:
        lines.append("### What drives the fit: chi^2 gap between the best node and the next ones, by region\n")
        lines.append("Regions: columns within 0.2 of an integer filling (resets) or not (plateaus), x energy bands "
                     "|E| < 10 (pinned peak), 10-30 (branches), > 30 meV. Fractions of the chi^2 difference.\n")
        for k, a in analyses.items():
            for t in a.get("attribution", [])[:2]:
                reg = ", ".join(f"{r.replace('|E|', ' ')} {v['fraction']:+.2f}" for r, v in t["regions"].items()
                                if v["fraction"] is not None)
                lines.append(f"- {k}: {t['best']} vs {t['other']} (delta chi2 {t['delta_chi2']:.3g}): {reg}")
        lines.append("")
        lines.append("### Dip at E_F (missing physics test)\n")
        for k, a in analyses.items():
            g = a.get("gap")
            if not g:
                continue
            prof = ", ".join(f"[{q['nu_lo']:+.1f},{q['nu_hi']:+.1f}) d {q['d']:.2f}" for q in g["profile"])
            lines.append(f"- {k}: one dip at every nu -> d {g['best_d']:.2f}, w {g['best_w']:.1f} meV, ranking changed: "
                         f"{g['ranking_changed']}; per band of nu (best node, instrument fixed): {prof}")
        lines.append("")
    sig = _load("explore/signatures.json")
    if sig:
        lines.append("### Robust signatures (task 1): pinned fraction per interval, data and theory\n")
        lines.append("W(nu) = weight within 4 meV of E_F over the window mean; pinned = W >= half its maximum. "
                     "Same extractor for every map (|E| <= 40 meV).\n")
        for group in ("real", "theory"):
            for name, s in sig.get(group, {}).items():
                ivs = " ".join(f"[{iv['interval'][0]},{iv['interval'][1]})" for iv in s["intervals"])
                lines.append(f"- {group} {name} (pinned fraction / median dip per interval {ivs}): "
                             + "; ".join(f"{iv['pinned_frac']:.2f}/{iv['dip_median']:+.2f}" for iv in s["intervals"])
                             + f"; E_F-weight minima {', '.join(f'{x:.2f}' for x in s['W_minima'])}")
        for name, cmp in sig.get("fits", {}).items():
            lines.append(f"- fit {name} (data space): " + "; ".join(
                f"{c['model']} W {c['distance']['W']:.2f}, E_c {c['distance']['Ec']:.1f} meV" for c in cmp))
        lines.append("")
    mu = _load("explore/zhang_mu.json")
    if mu:
        lines.append(f"### Chemical potential: Zhang 2026 ({mu['T_K']} K) against the 11.6 K grid\n")
        lines.append("- data: " + "; ".join(f"[{d['interval'][0]},{d['interval'][1]}) amplitude {d['amplitude']:.1f} "
                                          f"meV, reset {d['reset']:.2f}" for d in mu["data"]))
        best = mu["theory"][0]
        lines.append(f"- theory/data sawtooth amplitude: {mu['theory'][0]['amp_ratio']:.1f} ({best['cascade']}) to "
                     f"{mu['theory'][-1]['amp_ratio']:.1f} ({mu['theory'][-1]['cascade']}); IPT resets of the closest "
                     "node: " + ", ".join(f"{t['reset']:.2f}" for t in best["sawtooth"] if t["reset"] is not None))
        lines.append("")
    feat = _load("explore/qmc_features.json")
    lines.append("### Solver bias: IPT against the CT-QMC reference\n")
    if feat:
        tp = feat["ipt_total_pinned"]
        lines.append(f"- Total width of the pinned windows over nu in [0, 4): **QMC {feat['qmc_total_pinned']:.2f}**; "
                     f"IPT range {min(tp.values()):.2f}-{max(tp.values()):.2f} over the 86 nodes.")
        lines.append(f"- QMC resets: " + ", ".join(f"{r:.2f}" for v in feat["qmc"].values() for r in v["resets"]))
        row = lambda th, w: " ".join(f"eps{e}: {tp[n]:.2f}" for e in range(4, 11)
                                     if (n := f"th{th}{w}_xi10_eps{e}") in tp)
        lines.append(f"- IPT, theta 1.04, w0/w1 0.8: {row('1.04', '')}")
        lines.append(f"- IPT, theta 1.06, w0/w1 0.8: {row('1.06', '')}")
    blind = _load("explore/qmc_blind.json")
    if blind:
        lines.append("- Blind IPT fit of pseudo-experiments drawn from the QMC cascade:")
        for r in blind:
            a = r["answer"]
            lines.append(f"  - {r['profile']}, {r['level']}: theta {a['theta']:.2f}, eps {a['eps']:.0f}, "
                         f"w0/w1 {a['w0w1']:.1f} (best misfit {r['best_misfit']:.1e})")
    lines.append("")


def real_csv(path):
    """One row per real panel: blind fit (theta, eps, w0/w1 with the spread of the 5 best nodes), chi^2/dof with
    and without the dip at E_F, the dip, the measured twist angle (read after the fit) and the difference."""
    import csv
    rows = []
    for f in sorted(glob.glob("explore/*/summary.json")):
        s = json.loads(Path(f).read_text())
        a = _load(str(Path(f).parent / "analysis.json")) or {}
        g = a.get("gap") or {}
        top = s["top5"]
        th = [t["theta"] for t in top]; ep = [t["eps"] for t in top]
        mt = s.get("measured_twist_deg")
        fj = _load(str(Path(f).parent / "fits.json")) or {}
        nr = fj.get("nu_range") if isinstance(fj, dict) else None
        rows.append(dict(dataset=s["dataset"], panel=s["panel"], channel=s["channel"],
                         nu_range="all" if not nr else f"{nr[0]}..{nr[1]}", theta=s["best"]["theta"],
                         sigma_theta=round(float(np.std(th)), 4), eps=s["best"]["eps"],
                         sigma_eps=round(float(np.std(ep)), 3), w0w1=s["best"]["w0w1"],
                         chi2_dof=round(s["best"]["chi2_dof"], 2),
                         chi2_dof_with_dip=round(min((r["chi2_dof_gap"] for r in g.get("rows", [])
                                                      if r["theta"] is not None), default=float("nan")), 2),
                         dip_d=round(g.get("best_d", float("nan")), 3), dip_w_meV=round(g.get("best_w", float("nan")), 2),
                         measured_twist_deg=mt,
                         theta_minus_measured=round(s["best"]["theta"] - mt, 3) if isinstance(mt, (int, float)) else None))
    if rows:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/REPORT.md")
    a = ap.parse_args(argv)
    lines = ["# Cascade Hunter: end-to-end results\n"]
    task2(lines); task3(lines)
    real_csv("results/real_experiments.csv")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
