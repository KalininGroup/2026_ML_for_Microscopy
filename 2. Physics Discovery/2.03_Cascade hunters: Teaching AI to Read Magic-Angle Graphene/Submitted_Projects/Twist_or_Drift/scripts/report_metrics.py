"""Evaluation path: every number of the write-up, from stored fits / CSVs, into results/metrics.json.

    python scripts/report_metrics.py --out results/metrics.json
Paired bootstrap: resample samples within level (10 000 draws, seed 0); each simulated sample is one nuisance draw
on a library cascade, not an independent device.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy.special import logsumexp
from cascade_hunters.score import score, WEIGHTS
from chid.posterior import library, near_matrix, decide, sigmas, KAPPA
from evaluate import load_truth, predict_all

W = Path("work/fits")


def read_csv(p):
    with open(p) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def hits(pred, truth):
    out = {}
    for pid, a in truth.items():
        s = pred[pid]
        out[pid] = (a["level"], int(abs(float(s["theta"]) - float(a["theta"])) <= 0.021 and abs(float(s["eps"]) - float(a["eps"])) <= 1.0001
                                    and abs(float(s["w0w1"]) - float(a["w0w1"])) < 1e-6))
    return out


def weighted(h):
    lv = {}
    for l, v in h.values():
        lv.setdefault(l, []).append(v)
    return sum(WEIGHTS[l] * np.mean(v) for l, v in lv.items()) / sum(WEIGHTS[l] for l in lv)


def paired_boot(ha, hb, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    ids = sorted(ha)
    lv = {}
    for i in ids:
        lv.setdefault(ha[i][0], []).append(i)
    diffs = []
    for _ in range(n):
        num = den = 0.0
        for l, group in lv.items():
            g = rng.choice(len(group), len(group))
            a = np.mean([ha[group[k]][1] for k in g]); b = np.mean([hb[group[k]][1] for k in g])
            num += WEIGHTS[l] * (a - b); den += WEIGHTS[l]
        diffs.append(num / den)
    d = weighted(ha) - weighted(hb)
    return dict(diff=d, ci95=[float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))])


def loco(fits, truth):
    names, P = library(); cands, near, exact = near_matrix(P); pos = {n: i for i, n in enumerate(names)}
    pr, pn = {}, []
    for pid, f in fits.items():
        M = np.array([[f["chi2"][n][p] for p in f["chi2"][n]] for n in names])
        keep = np.ones(len(names), bool); keep[pos[truth[pid]["cascade"]]] = False
        cmin = M[keep].min(); tau = KAPPA * cmin / f["npix"]
        lp = logsumexp(-(M - cmin) / (2 * tau), axis=1); lp[~keep] = -np.inf; lp -= logsumexp(lp[keep])
        pred, pnear, p = decide(lp, P, cands, near, exact)
        st, se, sw = sigmas(pred, p, P)
        pr[pid] = dict(theta=pred[0], eps=pred[1], w0w1=pred[2], theta_sigma=st, eps_sigma=se)
        pn.append(pnear)
    r = score(pr, truth); r["mean_predicted_p_near"] = float(np.mean(pn))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/metrics.json")
    a = ap.parse_args()
    M = dict(note="near = weighted near-hit rate (official scorer); see PREREGISTRATION.md for splits")
    sets = {"dev": ("final_dev.json", "dev", "../../results/baseline_dev.csv"),
            "sim-tune": ("v1_tune.json", "work/sims/tune/truth.csv", "baseline_tune.csv"),
            "sim-hold": ("v1_hold.json", "work/sims/hold/truth.csv", "baseline_hold.csv")}
    for st in ("scale1.5", "random-families", "wide-jitter"):
        sets[f"stress-{st}"] = (f"v1_stress_{st}.json", f"work/sims/stress_{st}/truth.csv", f"baseline_stress_{st}.csv")
    for key, (fj, tr, bl) in sets.items():
        truth = load_truth(tr); fits = json.load(open(W / fj))
        pr, _ = predict_all(fits)
        prc = {k: {c: v[c] for c in ("theta", "eps", "w0w1", "theta_sigma", "eps_sigma")} for k, v in pr.items()}
        base = read_csv(W / bl)
        hp, hb = hits(prc, truth), hits(base, truth)
        M[key] = dict(n=len(truth), physics=score(prc, truth), baseline=score(base, truth),
                      paired_diff_physics_minus_baseline=paired_boot(hp, hb),
                      mean_fit_seconds=float(np.mean([f["seconds"] for f in fits.values()])))
        if key in ("sim-tune", "sim-hold"):
            M[key]["loco_physics"] = loco(fits, truth)
    LD = Path("work/learned_n100")
    if LD.exists():
        M["learned_n100"] = json.loads((LD / "learned_metrics.json").read_text())
        for key, (fj, tr, bl) in sets.items():
            f = LD / f"learned_{key}.csv"
            if f.exists():
                truth = load_truth(tr)
                pr, _ = predict_all(json.load(open(W / fj)))
                M[key]["learned_n100"] = score(read_csv(f), truth)
                M[key]["paired_diff_physics_minus_learned"] = paired_boot(hits(pr, truth), hits(read_csv(f), truth))
                print(f"{key:24s} learned(8600 sims) {M[key]['learned_n100']['overall']:.3f}  physics-minus-learned "
                      f"{M[key]['paired_diff_physics_minus_learned']['diff']:+.3f} CI95 {np.round(M[key]['paired_diff_physics_minus_learned']['ci95'], 3)}")
    truth = load_truth("work/sims/hold/truth.csv")
    full = hits({k: v for k, v in predict_all(json.load(open(W / "v1_hold.json")))[0].items()}, truth)
    M["ablations_sim-hold"] = {}
    for ab in ("no-gate", "no-shift", "no-background", "prior-hard"):
        pr, _ = predict_all(json.load(open(W / f"abl_{ab}_hold.json")))
        M["ablations_sim-hold"][ab] = dict(score=score(pr, truth), paired_diff_full_minus_ablation=paired_boot(full, hits(pr, truth)))
    Path(a.out).write_text(json.dumps(M, indent=1, default=float))
    for key in sets:
        m = M[key]
        print(f"{key:24s} n={m['n']:3d} physics {m['physics']['overall']:.3f}  baseline {m['baseline']['overall']:.3f}  "
              f"diff {m['paired_diff_physics_minus_baseline']['diff']:+.3f} CI95 {np.round(m['paired_diff_physics_minus_baseline']['ci95'], 3)}")
    for k in ("sim-tune", "sim-hold"):
        print(f"LOCO {k}: near {M[k]['loco_physics']['overall']:.3f}, predicted p_near {M[k]['loco_physics']['mean_predicted_p_near']:.3f}, cover2s "
              + " ".join(f"{l} {M[k]['loco_physics'][l]['coverage_2sigma']:.2f}" for l in ("easy", "medium", "hard")))
    for ab, v in M["ablations_sim-hold"].items():
        print(f"ablation {ab:14s} near {v['score']['overall']:.3f}  full-minus-ablation {v['paired_diff_full_minus_ablation']['diff']:+.3f} CI95 {np.round(v['paired_diff_full_minus_ablation']['ci95'], 3)}")


if __name__ == "__main__":
    main()
