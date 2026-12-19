# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""Reproduce task 3.19 policy evaluation, tables, and checks from stored model predictions.

    uv run reproduce.py          # verifies PLAN.sha1, replays 124 unused BSE pairs + 12 known pairs (~1 s)
    uv run reproduce.py --plot   # also saves result319full.png

The full 4.3 GB HCCI SEM dataset (Zenodo 21931379, CC BY 4.0) is NOT downloaded or stored here;
neural-network inference was run once on Kaggle GPUs (full_test/test/run.py) and its per-image
predictions live in full_test/results/per_image.json and full_test/results/summary.json."""
import argparse, collections, hashlib, json, os, sys
import csv
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit

HERE = Path(__file__).resolve().parent
FULL = HERE / "full_test"
SPEC = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]


def verify_freeze():
    sha_path = FULL / "PLAN_sha1.txt" if (FULL / "PLAN_sha1.txt").exists() else FULL / "PLAN.sha1"
    lines = [ln.strip() for ln in sha_path.read_text().splitlines() if ln.strip()][:5]
    for ln in lines:
        h_exp, rel = ln.split()
        h_got = hashlib.sha1((FULL / rel).read_bytes()).hexdigest()
        assert h_got == h_exp, f"Frozen SHA-1 mismatch for {rel}: {h_got} != {h_exp}"
    return len(lines)


def build_units(rows, det, new=True):
    g = collections.defaultdict(dict)
    for r in rows:
        if r["det"] == det:
            g[(r["roi"], r["sem"], r["kv"])][r["dwell_cat"]] = r
    return [(k, v) for k, v in sorted(g.items()) if len(v) == 2 and (bool(v["low"]["known"]) != new)]


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    a, b = x[y], x[~y]
    return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()) if y.any() and (~y).any() else float("nan")


def replay_set(U):
    L = [v["low"] for _, v in U]
    H = [v["high"] for _, v in U]
    e = np.array([[a["err"], b["err"]] for a, b in zip(L, H)])
    r0 = np.array([[a["risk0"], b["risk0"]] for a, b in zip(L, H)])
    r7 = np.array([[a["risk7"], b["risk7"]] for a, b in zip(L, H)])
    s7 = np.array([[a["S7"], b["S7"]] for a, b in zip(L, H)])
    cut = np.array([a["cut"] for a in L])
    cost_m = np.array([[a["dwell"], b["dwell"]] for a, b in zip(L, H)]) * (1024 ** 2)
    sp = np.array([a["specimen"] for a in L])
    con = [k[1:] for k, _ in U]
    out = {}
    for kind in ("low", "rule", "F", "C", "high"):
        if kind == "low":
            u, a = np.zeros(len(U), bool), np.ones(len(U), bool)
        elif kind == "high":
            u, a = np.ones(len(U), bool), np.ones(len(U), bool)
        else:
            k = r0.copy()
            if kind == "F":
                k = np.maximum(k, r7)
            elif kind == "C":
                k = np.where(s7 > cut[:, None], 99.0, k)
            u = k[:, 0] > 5.0
            a = np.where(u, k[:, 1], k[:, 0]) <= 5.0
        fe = np.where(u, e[:, 1], e[:, 0])
        mae_state = float(np.nanmean([fe[a & (sp == s)].mean() if (a & (sp == s)).any() else np.nan for s in SPEC]))
        out[kind] = {
            "n": len(U),
            "n_acc": int(a.sum()),
            "n_slow": int(u.sum()),
            "mae": float(fe[a].mean()),
            "mae_state": mae_state,
            "cov": float(a.mean()),
            "wrong": int((fe[a] > 5.0).sum()),
            "wshare": float((fe[a] > 5.0).mean()),
            "cost": float((cost_m[:, 0] + u * cost_m[:, 1]).mean()),
            "u": u,
            "a": a,
            "fe": fe,
        }
    return out, e, r0, s7, con


def analyse():
    """Replay the frozen rule, write the audit files, and assert everything against summary.json and the trace file."""
    verify_freeze()
    rows = json.loads((FULL / "results/per_image.json").read_text())
    summary = json.loads((FULL / "results/summary.json").read_text())

    prim_u = build_units(rows, "BSE", new=True)
    known_u = build_units(rows, "BSE", new=False)
    prim, e_p, r0_p, s7_p, con_p = replay_set(prim_u)
    known, _, _, _, _ = replay_set(known_u)

    # Assert exact match against frozen summary.json
    for k in ("low", "rule", "F", "C", "high"):
        ref = summary["primary"][k]["point"]
        assert abs(prim[k]["mae"] - ref["mae"]) < 0.005, (k, prim[k]["mae"], ref["mae"])
        assert prim[k]["wrong"] == int(ref["wrong"]), (k, prim[k]["wrong"], ref["wrong"])
        assert abs(prim[k]["cost"] - ref["cost"]) < 0.005, (k, prim[k]["cost"], ref["cost"])
    assert known["rule"]["wrong"] == 0 and known["rule"]["n_acc"] == 10
    assert abs(known["rule"]["mae_state"] - 1.681) < 0.005

    # Audit files and the headline table, all from the same arrays
    res = HERE / "full_test/results"
    pol, sp, e_arr, c_arr, tmeans = audit.policies(rows, prim_u, prim, con_p)
    audit.write_trace(res / "decision_trace_124.csv", prim_u, con_p, pol, e_arr, c_arr, tmeans)
    audit.write_specimen_table(res / "per_specimen_macro.csv", pol, sp, e_arr, c_arr)
    diag = audit.diagnostics(rows, prim_u, pol)
    diag["training_mean_pct_per_held_out_specimen"] = tmeans
    (res / "failure_diagnostics.json").write_text(json.dumps(diag, indent=1, default=float) + "\n")
    everyone = np.ones(len(prim_u), bool)
    M = {k: audit.metrics(pol[k], everyone) for k in pol}
    R = audit.random_expectation(e_arr, c_arr, pol["rule"]["slow"], pol["rule"]["acc"])

    # Assertions: the trace file alone must give back the headline numbers for every policy
    T = audit.rebuild_from_trace(res / "decision_trace_124.csv")
    for k in ("quick", "slow", "rule", "slow_at_5kV_posthoc", "training_mean"):
        m, t = M[k], T[k]
        assert (m["n_accepted"], m["n_wrong"]) == (t["n_accepted"], t["wrong"]), (k, m, t)
        assert abs(m["mae"] - t["mae"]) < 1e-4 and abs(m["coverage"] - t["cov"]) < 1e-9 and abs(m["cost"] - t["cost"]) < 1e-4, (k, m, t)
    for k, kk in (("quick", "low"), ("slow", "high"), ("rule", "rule")):        # and the frozen replay + summary.json
        assert (M[k]["n_wrong"], M[k]["n_accepted"]) == (prim[kk]["wrong"], prim[kk]["n_acc"]), k
        assert abs(M[k]["mae"] - prim[kk]["mae"]) < 1e-9 and abs(M[k]["cost"] - prim[kk]["cost"]) < 1e-9, k
    rnd = summary["primary"]["rule"]["random_all"]
    assert abs(R["mae"] - T["random"]["mae"]) < 1e-4 and abs(R["n_wrong"] - T["random"]["wrong"]) < 1e-4 and abs(R["cost"] - T["random"]["cost"]) < 1e-4
    assert abs(R["mae"] - rnd["rand_mae"]) < 0.02 and abs(R["n_wrong"] - rnd["rand_wrong"]) < 0.1, (R, rnd)   # summary.json used 20 000 simulated draws
    assert M["training_mean"]["n_wrong"] == 124 and abs(M["training_mean"]["mae"] - 14.17) < 0.005
    assert sum(T["effects"].values()) == 124

    return dict(rows=rows, summary=summary, prim_u=prim_u, known=known, prim=prim, e_p=e_p, con_p=con_p, pol=pol, sp=sp, e_arr=e_arr,
                c_arr=c_arr, tmeans=tmeans, diag=diag, M=M, R=R, T=T, everyone=everyone)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot", action="store_true", help="also save result319full.png in current folder")
    args = ap.parse_args()

    n_frozen = verify_freeze()
    print(f"=== 3.19 When to stop SEM imaging (full HCCI test, 124 unused BSE pairs) ===")
    print(f"PLAN.sha1 verified cleanly ({n_frozen}/{n_frozen} frozen files).")

    ctx = analyse()
    rows, summary, prim_u, known, prim, e_p, con_p = (ctx[k] for k in ("rows", "summary", "prim_u", "known", "prim", "e_p", "con_p"))
    pol, M, R, T, everyone = (ctx[k] for k in ("pol", "M", "R", "T", "everyone"))

    print("\nPrimary test: 124 unused quick/slow BSE pairs of the SAME 12 regions (no new samples)")
    print(f"{'Policy':46s} {'MAE (pp)':>9s} {'Answered':>9s} {'Wrong/accepted':>16s} {'Wrong/all':>10s} {'IoU':>6s} {'Cost (M us)':>12s}")
    def line(name, m):
        print(f"{name:46s} {m['mae']:9.2f} {100*m['coverage']:8.0f}% {m['n_wrong']:>7d}/{m['n_accepted']:<4d}({100*m['wrong_of_accepted']:3.0f}%) {100*m['wrong_of_all']:9.1f}% {('-' if m['iou'] != m['iou'] else format(m['iou'], '.3f')):>6s} {m['cost']:12.2f}")
    line(audit.LABEL["training_mean"], M["training_mean"])
    line(audit.LABEL["quick"], M["quick"])
    print(f"{audit.LABEL['random']:46s} {R['mae']:9.2f} {100*R['n_accepted']/R['n']:8.0f}% {R['n_wrong']:7.1f}/{R['n_accepted']:<4d}({100*R['n_wrong']/R['n_accepted']:3.0f}%) {100*R['n_wrong']/R['n']:9.1f}% {'-':>6s} {R['cost']:12.2f}")
    line(audit.LABEL["slow_at_5kV_posthoc"], M["slow_at_5kV_posthoc"])
    line(audit.LABEL["rule"], M["rule"])
    line(audit.LABEL["F"], audit.metrics(pol["F"], everyone))
    line(audit.LABEL["C"], audit.metrics(pol["C"], everyone))
    line(audit.LABEL["slow"], M["slow"])
    print("(slow at 5 kV is post-hoc: found after seeing the results. Training mean takes no image, so cost 0 and no IoU.)")
    print(f"IoU over accepted pairs only: quick {M['quick']['iou']:.3f}, rule {M['rule']['iou']:.3f}, slow {M['slow']['iou']:.3f}, slow at 5 kV {M['slow_at_5kV_posthoc']['iou']:.3f}.")
    print(f"Upgrades by effect (rule): {T['effects']}; refusals: {T['refusals']}")
    print("Wrote full_test/results/decision_trace_124.csv, per_specimen_macro.csv, failure_diagnostics.json; all assertions on the trace passed.")

    # Planned Q1 verdict
    ci_r = summary["primary"]["rule"]["ci"]
    exch_p = summary["primary"]["rule"]["exchange_p"]
    print(f"\nQ1 planned criteria: (a) <=5% wrong accepts -> FAIL ({100*prim['rule']['wshare']:.1f}%, 95% CI {100*ci_r['wshare'][0]:.1f}-{100*ci_r['wshare'][1]:.1f}%)")
    print(f"                     (b) >=70% answered     -> PASS ({100*prim['rule']['cov']:.0f}%, 95% CI {100*ci_r['cov'][0]:.0f}-{100*ci_r['cov'][1]:.0f}%)")
    print(f"                     (c) better than random -> PASS (diff {summary['primary']['rule']['point']['drand']:+.2f} pp, region-exchange p={exch_p:.3f})")
    print("Overall Q1 safety verdict: FAILED (all three were required).")

    # 5 kV breakdown
    u, a, fe = prim["rule"]["u"], prim["rule"]["a"], prim["rule"]["fe"]
    bad = a & (fe > 5.0)
    kv5 = np.array([c[1] == 5 for c in con_p])
    vega = np.array([c[0].startswith("VEGA") for c in con_p])
    print(f"\nWrong accepts breakdown: {int(bad.sum())} total = {int((bad & ~u).sum())} accepted quick + {int((bad & u).sum())} after slow;")
    print(f"  at 5 kV: {int((bad & kv5).sum())} of {int((a & kv5).sum())} accepted ({100*(bad & kv5).sum()/(a & kv5).sum():.0f}%); on VEGA3: {int((bad & vega).sum())} of {int(bad.sum())}.")

    # Earlier 12-region Helios NanoLab 10 kV check (shown ONLY alongside the 124-pair primary result)
    print(f"\nEarlier 12 known regions (Helios NanoLab 10 kV BSE, shown only alongside the 124-pair test):")
    print(f"  Current rule: {known['rule']['mae_state']:.2f} pp (state-avg), {known['rule']['n_acc']}/12 accepted, {known['rule']['wrong']} wrong, cost {known['rule']['cost']:.2f} M us")
    print(f"  Always quick: {known['low']['mae_state']:.2f} pp (1 wrong) | Always slow: {known['high']['mae_state']:.2f} pp (0 wrong, cost {known['high']['cost']:.2f} M us)")

    # Q2 familiarity & Q3 masks
    w3 = summary["warn"]["quick>3"]
    w5 = summary["warn"]["quick>5"]
    mk = summary["mask"]
    print(f"\nQ2 familiarity (S7): quick >3 pp AUC={w3['S7']:.2f} (CI {w3['S7_ci'][0]:.2f}-{w3['S7_ci'][1]:.2f}, p={w3['exch_p_S7']:.3f}; without 3 old bad regions: {w3['without_3_old_bad']['S7']:.2f} vs S0 {w3['without_3_old_bad']['S0']:.2f}); >5 pp AUC={w5['S7']:.2f}.")
    print(f"Q3 reference masks: mean edge offset {mk['mean_pp']:+.2f} pp (CI {mk['ci'][0]:+.2f} to {mk['ci'][1]:+.2f}), {mk['positive']}/12 positive -> NOT systematically too wide.")

    if args.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        fig, (A, B) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.38))
        labels = ["Training mean", "Always quick", "Random (same slow count)", "Slow at 5 kV (post-hoc)", "Current rule", "Rule + fam. (C)", "Always slow"]
        wvals = [100 * M["training_mean"]["wrong_of_accepted"], 100 * M["quick"]["wrong_of_accepted"], 100 * R["n_wrong"] / R["n_accepted"],
                 100 * M["slow_at_5kV_posthoc"]["wrong_of_accepted"], 100 * M["rule"]["wrong_of_accepted"], 100 * prim["C"]["wshare"], 100 * M["slow"]["wrong_of_accepted"]]
        cols = ["#91a4ba", "#91a4ba", "#91a4ba", "#e8a33d", "#3286f6", "#91a4ba", "#91a4ba"]
        y = np.arange(len(labels))[::-1]
        A.barh(y, wvals, height=0.55, color=cols)
        A.axvline(5, color="#d1495b", ls="--", lw=1.5)
        for yi, wv in zip(y, wvals):
            A.text(wv + 0.8, yi, f"{wv:.0f}%", va="center", fontsize=10, fontweight="bold")
        A.set_yticks(y, labels); A.set_xlim(0, 112); A.set_xlabel("Wrong accepts (>5 pp) %")
        A.set_title("124 unused BSE pairs: safety limit (5%) failed")
        sem = ["Helios G4 PFIB CXe", "Helios NanoLab", "Zeiss Gemini", "VEGA3 XMH"]; kvs = [20, 10, 5]
        cm = LinearSegmentedColormap.from_list("b", ["#eef4fc", "#9ec5f4", "#3286f6", "#184f95"])
        for i, s in enumerate(sem):
            for j, kv in enumerate(kvs):
                q = np.array([c == (s, kv) for c in con_p]); yy = 3 - i
                if not q.any():
                    B.add_patch(plt.Rectangle((j + 0.02, yy + 0.02), 0.96, 0.96, fc="#eef0f3"))
                    B.text(j + 0.5, yy + 0.5, "train/known", ha="center", va="center", fontsize=8)
                    continue
                n_a, n_b = int(a[q].sum()), int(bad[q].sum()); v = n_b / max(n_a, 1)
                B.add_patch(plt.Rectangle((j + 0.02, yy + 0.02), 0.96, 0.96, fc=cm(min(v / 0.65, 1.0))))
                tc = "white" if v > 0.35 else "#1b1f24"
                B.text(j + 0.5, yy + 0.55, f"{n_b}/{n_a}", ha="center", va="center", fontweight="bold", color=tc)
                B.text(j + 0.5, yy + 0.25, f"q:{e_p[q,0].mean():.1f}", ha="center", va="center", fontsize=8, color=tc)
        B.set_xlim(0, 3); B.set_ylim(0, 4); B.set_xticks([0.5, 1.5, 2.5], ["20 kV", "10 kV", "5 kV"])
        B.set_yticks([3.5, 2.5, 1.5, 0.5], ["Helios G4", "Helios NanoLab", "Zeiss Gemini", "VEGA3"])
        B.set_title("Wrong / accepted by microscope & kV")
        fig.savefig("result319full.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("\nSaved result319full.png")


if __name__ == "__main__":
    main()
