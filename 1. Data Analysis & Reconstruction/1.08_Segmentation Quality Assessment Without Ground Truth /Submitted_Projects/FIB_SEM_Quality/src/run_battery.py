"""Planted-truth battery P1-P5 for the segqa score.

Runs the pre-registered controls (team log P-009) and prints a verdict that is
produced by the measurements themselves. Every pass message states its
denominator. Exit code is non-zero if any control fails.

    python3 -P src/run_battery.py --synth <dir> --out results/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np
import tifffile
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import segqa  # noqa: E402

P1_RHO_MAX = -0.80
P2_TOP1_MIN = 0.75
NULL_TOL = 1e-9


def load(path):
    return list(csv.DictReader(open(path)))


def run_scorer(labels, root, out, maps=""):
    cmd = [sys.executable, "-P", os.path.join(HERE, "score.py"),
           "--labels", labels, "--root", root, "--out", out]
    if maps:
        cmd += ["--maps", maps]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit("scorer failed")
    return r.stdout


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report: dict = {"criteria": {"P1_rho_max": P1_RHO_MAX,
                                "P2_top1_min": P2_TOP1_MIN,
                                "null_tol": NULL_TOL}}
    fails: list[str] = []

    # ---------------------------------------------------------------- P1
    sc = os.path.join(a.out, "planted_mono_scores.csv")
    run_scorer(os.path.join(a.synth, "labels_mono.csv"), a.synth, sc)
    s = {r["image_id"]: r for r in load(sc)}
    t = load(os.path.join(a.synth, "truth_mono.csv"))
    p1 = {}
    for fam in sorted({r["family"] for r in t}):
        lv = [int(r["level"]) for r in t if r["family"] == fam]
        q = [f(s[r["image_id"]]["Q"]) for r in t if r["family"] == fam]
        rho = float(spearmanr(lv, q).statistic)
        p1[fam] = {"rho": rho, "n": len(lv), "pass": rho <= P1_RHO_MAX}
        if not p1[fam]["pass"]:
            fails.append(f"P1 {fam} rho={rho:+.3f} > {P1_RHO_MAX}")
    report["P1_monotone"] = p1
    print("P1 monotonicity, Spearman rho of Q against degradation level:")
    for fam, v in p1.items():
        print(f"  {fam:9s} rho={v['rho']:+.3f} n={v['n']:3d} "
              f"{'PASS' if v['pass'] else 'FAIL'}")

    # ---------------------------------------------------------------- P2
    def recovery(tag):
        sr = os.path.join(a.out, f"planted_{tag}_scores.csv")
        run_scorer(os.path.join(a.synth, f"labels_{tag}.csv"), a.synth, sr)
        rows = load(sr)
        truth = {(r["image_id"], r["slot"]): r
                 for r in load(os.path.join(a.synth, f"truth_{tag}.csv"))}
        by_img: dict[str, list] = {}
        for r in rows:
            by_img.setdefault(r["image_id"], []).append(r)
        hits = pairs = pwin = 0
        ranks, qv, dv = [], [], []
        for iid, rs in by_img.items():
            qs = {r["slot"]: f(r["Q"]) for r in rs}
            roles = {sl: truth[(iid, sl)]["role"] for sl in qs}
            pf = [sl for sl, ro in roles.items() if ro == "proofread"][0]
            order = sorted(qs, key=lambda sl: -qs[sl])
            hits += int(order[0] == pf)
            ranks.append(order.index(pf) + 1)
            for sl in qs:
                if sl != pf:
                    pairs += 1
                    pwin += int(qs[pf] > qs[sl])
                if roles[sl] != "proofread":
                    qv.append(qs[sl])
                    dv.append(f(truth[(iid, sl)]["dice_to_truth"]))
        n = len(by_img)
        m = {"n_images": n, "top1": hits / n, "n_hits": hits, "chance_top1": 0.25,
             "pairwise": pwin / pairs, "n_pairs": pairs, "n_pair_wins": pwin,
             "mean_rank": float(np.mean(ranks)),
             "spearman_Q_vs_dice": float(spearmanr(qv, dv).statistic),
             "n_model_candidates": len(qv)}
        print(f"  n={n} images: top-1 {hits}/{n} = {m['top1']:.3f} "
              f"(chance 0.250); pairwise {pwin}/{pairs} = {m['pairwise']:.3f} "
              f"(chance 0.500); mean rank {m['mean_rank']:.2f} of 4 "
              f"(chance 2.50); Spearman Q vs Dice "
              f"rho={m['spearman_Q_vs_dice']:+.3f} n={len(qv)}")
        return rows, truth, by_img, m

    print("P2 recovery, planted 4-candidate trials, easy tier "
          "(model degradation levels 2-4):")
    rows, truth, by_img, p2 = recovery("recov")
    p2["pass"] = p2["top1"] >= P2_TOP1_MIN
    if not p2["pass"]:
        fails.append(f"P2 top1={p2['top1']:.3f} < {P2_TOP1_MIN}")
    print(f"  gate P2 top-1 >= {P2_TOP1_MIN}: "
          f"{'PASS' if p2['pass'] else 'FAIL'}")
    report["P2_recovery"] = p2

    print("P2b harder tier, reported not gated (levels 1-2, models only "
          "slightly worse than proofread):")
    _, _, _, p2h = recovery("recovhard")
    report["P2b_recovery_hard"] = p2h

    # ---------------------------------------------------------------- P3
    scor = os.path.join(a.out, "planted_corrupt_scores.csv")
    run_scorer(os.path.join(a.synth, "labels_corrupt.csv"), a.synth, scor)
    got = {r["image_id"]: r for r in load(scor)}
    p3 = {}
    print("P3 corruption catching, clean twin in the same run:")
    for r in load(os.path.join(a.synth, "truth_corrupt.csv")):
        g = got[r["image_id"]]
        caught = bool(g["flags"]) or bool(g["error"])
        want_caught = r["expect"] == "caught"
        ok = caught == want_caught
        p3[r["case"]] = {"caught": caught, "expect": r["expect"],
                         "detail": g["flags"] or g["error"], "pass": ok}
        if not ok:
            fails.append(f"P3 {r['case']} caught={caught} expect={r['expect']}")
        print(f"  {r['case']:22s} expect={r['expect']:7s} "
              f"got={'caught: ' + (g['flags'] or g['error']) if caught else 'scored silently'} "
              f"{'PASS' if ok else 'FAIL'}")
    report["P3_corruption"] = p3

    # ---------------------------------------------------------------- P4
    # (a) duplicate candidates must get identical Q
    img = tifffile.imread(os.path.join(a.synth, "data/corrupt/image.tif"))
    msk = tifffile.imread(os.path.join(a.synth, "data/corrupt/clean_twin.tif"))
    q1 = segqa.score_candidate(img, msk.astype(np.int32), seed=0)["Q"]
    q2 = segqa.score_candidate(img, msk.astype(np.int32), seed=0)["Q"]
    dup_ok = abs(q1 - q2) <= NULL_TOL
    # (b) slot permutation leaves the multiset of Q unchanged, exactly
    lab = load(os.path.join(a.synth, "labels_recov.csv"))
    perm = os.path.join(a.out, "_perm_labels.csv")
    cyc = {"A": "C", "B": "D", "C": "A", "D": "B"}
    with open(perm, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lab[0]))
        w.writeheader()
        for r in lab[:40]:
            r = dict(r)
            r["slot"] = cyc[r["slot"]]
            w.writerow(r)
    sp = os.path.join(a.out, "_perm_scores.csv")
    run_scorer(perm, a.synth, sp)
    base_q = sorted(round(f(r["Q"]), 12) for r in rows[:40])
    perm_q = sorted(round(f(r["Q"]), 12) for r in load(sp))
    slot_ok = base_q == perm_q
    p4 = {"duplicate_dQ": abs(q1 - q2), "duplicate_pass": dup_ok,
          "slot_blind_pass": slot_ok, "n_slot_rows": 40,
          "pass": dup_ok and slot_ok}
    if not p4["pass"]:
        fails.append(f"P4 duplicate={dup_ok} slot_blind={slot_ok}")
    report["P4_null"] = p4
    print(f"P4 nulls: duplicate candidate |dQ|={abs(q1-q2):.2e} "
          f"(tol {NULL_TOL:g}) {'PASS' if dup_ok else 'FAIL'}; "
          f"slot permutation leaves Q multiset unchanged over n=40 rows "
          f"{'PASS' if slot_ok else 'FAIL'}")
    for p in (perm, sp):
        os.remove(p)

    # ---------------------------------------------------------------- P5
    # Each acceptance criterion is broken on purpose and must fire.
    def top1_of(qfun):
        h = 0
        for iid, rs in by_img.items():
            qs = {r["slot"]: qfun(r) for r in rs}
            roles = {sl: truth[(iid, sl)]["role"] for sl in qs}
            pf = [sl for sl, ro in roles.items() if ro == "proofread"][0]
            h += int(max(qs, key=lambda sl: qs[sl]) == pf)
        return h / len(by_img)

    def rho_of(qfun):
        out = {}
        for fam in sorted({r["family"] for r in t}):
            lv = [int(r["level"]) for r in t if r["family"] == fam]
            q = [qfun(s[r["image_id"]]) for r in t if r["family"] == fam]
            out[fam] = float(spearmanr(lv, q).statistic)
        return out

    const = lambda r: 0.5                                   # noqa: E731
    flip = lambda r: -f(r["Q"])                             # noqa: E731
    p5 = {
        "constant_scorer_top1": top1_of(const),
        "constant_scorer_P1_fires": all(
            not (v <= P1_RHO_MAX) for v in
            [x if x == x else 0.0 for x in rho_of(const).values()]),
        "sign_flipped_top1": top1_of(flip),
        "sign_flipped_P1_fires": all(v > P1_RHO_MAX for v in rho_of(flip).values()),
    }
    p5["constant_scorer_P2_fires"] = p5["constant_scorer_top1"] < P2_TOP1_MIN
    p5["sign_flipped_P2_fires"] = p5["sign_flipped_top1"] < P2_TOP1_MIN
    p5["pass"] = all(p5[k] for k in p5 if k.endswith("_fires"))
    if not p5["pass"]:
        fails.append(f"P5 a control could not be made to fail: {p5}")
    report["P5_failability"] = p5
    print("P5 fail-ability, the same criteria applied to deliberately broken "
          "scorers:")
    print(f"  constant score  top1={p5['constant_scorer_top1']:.3f} "
          f"P1 fires={p5['constant_scorer_P1_fires']} "
          f"P2 fires={p5['constant_scorer_P2_fires']}")
    print(f"  sign-flipped    top1={p5['sign_flipped_top1']:.3f} "
          f"P1 fires={p5['sign_flipped_P1_fires']} "
          f"P2 fires={p5['sign_flipped_P2_fires']}")

    report["fails"] = fails
    report["verdict"] = "PASS" if not fails else "FAIL"
    with open(os.path.join(a.out, "planted_battery.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nBATTERY VERDICT: {report['verdict']} "
          f"({len(fails)} failed control(s) of 5 groups)")
    for x in fails:
        print("  FAILED:", x)
    return 0 if not fails else 2


if __name__ == "__main__":
    raise SystemExit(main())
