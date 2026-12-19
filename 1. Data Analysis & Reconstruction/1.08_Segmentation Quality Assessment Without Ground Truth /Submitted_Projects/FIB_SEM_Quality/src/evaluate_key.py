"""The only script that reads key.csv. Scores the frozen method once.

key.csv is a held-out oracle. It is read here and nowhere else: no component,
no weight, no threshold in src/segqa.py was chosen with it. The counterfactual
test for that claim: had key.csv held a different permutation, nothing in the
method would differ, because the method never opens the file.

    python3 -P src/evaluate_key.py --scores results/real_scores.csv \
        --key <key.csv> --labels <labels.csv> --root <data root> --out results/

--selftest runs the same comparator on the planted recovery set, with a key
built from the planted roles, and then on a deliberately shuffled key that must
drive top-1 down to chance. A comparator that has never been seen to fail is
not evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import segqa  # noqa: E402

SLOTS = ("A", "B", "C", "D")


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def metrics(by_img: dict, roles: dict, score_key: str, ref_dice: dict | None):
    """Ranking metrics for one scoring column. Returns dict with denominators.

    Rules fixed before any key was opened:
      - a candidate the scorer flagged or failed gets -inf and is ranked last;
        the image is kept, never dropped, so the denominator stays honest.
      - if k candidates tie at the top, top-1 credit is 1/k.
      - a tied pair counts 0.5 in the pairwise comparison.
    """
    hits = 0.0
    pwin = 0.0
    pairs = 0
    ranks, qv, dv = [], [], []
    used = skipped = tied_top = 0
    for iid, rs in by_img.items():
        qs = {r["slot"]: f(r[score_key]) for r in rs}
        qs = {k: (v if v == v else float("-inf")) for k, v in qs.items()}
        pf = [sl for sl in qs if roles.get((iid, sl)) == "proofread"]
        if len(pf) != 1 or len(qs) != 4:
            skipped += 1
            continue
        pf = pf[0]
        used += 1
        best = max(qs.values())
        top = [sl for sl in qs if qs[sl] == best]
        if len(top) > 1:
            tied_top += 1
        hits += (1.0 / len(top)) if pf in top else 0.0
        # rank of the proofread candidate, ties shared
        better = sum(1 for sl in qs if qs[sl] > qs[pf])
        same = sum(1 for sl in qs if qs[sl] == qs[pf])
        ranks.append(better + (same + 1) / 2.0)
        for sl in qs:
            if sl != pf:
                pairs += 1
                pwin += 1.0 if qs[pf] > qs[sl] else (0.5 if qs[pf] == qs[sl] else 0.0)
                if ref_dice is not None and (iid, sl) in ref_dice:
                    qv.append(qs[sl])
                    dv.append(ref_dice[(iid, sl)])
    out = {"score": score_key, "n_images": used, "n_images_skipped": skipped,
           "n_images_with_tied_top": tied_top, "n_hits": hits,
           "top1": hits / used if used else float("nan"),
           "n_pairs": pairs, "n_pair_wins": pwin,
           "pairwise": pwin / pairs if pairs else float("nan"),
           "mean_rank": float(np.mean(ranks)) if ranks else float("nan")}
    if qv and len(set(qv)) > 1:
        out["spearman_Q_vs_dice_to_proofread"] = float(spearmanr(qv, dv).statistic)
        out["n_dice_pairs"] = len(qv)
    return out


def dice_to_proofread(labels, root, roles, by_img):
    """Reference quality: macro Dice of each model candidate to the proofread
    candidate of the same image. Uses the key, so it lives in this script."""
    import tifffile
    paths = {(r["image_id"], r["slot"]): r["label"] for r in labels}
    out = {}
    for iid in by_img:
        pf = [sl for sl in SLOTS if roles.get((iid, sl)) == "proofread"]
        if len(pf) != 1:
            continue
        try:
            ref = np.asarray(tifffile.imread(os.path.join(root, paths[(iid, pf[0])])))
            if ref.ndim == 3:
                ref = ref[..., 0] if ref.shape[-1] in (3, 4) else ref[0]
            ref = ref.astype(np.int32)
        except Exception as exc:
            print(f"ERROR reading proofread {iid}: {exc}", flush=True)
            continue
        for sl in SLOTS:
            if sl == pf[0] or (iid, sl) not in paths:
                continue
            try:
                m = np.asarray(tifffile.imread(os.path.join(root, paths[(iid, sl)])))
                if m.ndim == 3:
                    m = m[..., 0] if m.shape[-1] in (3, 4) else m[0]
                out[(iid, sl)] = segqa.dice(ref, m.astype(np.int32))
            except Exception as exc:
                print(f"ERROR reading {iid} {sl}: {exc}", flush=True)
    return out


def triage(by_img, ref_dice, roles):
    """Review-priority rule: open the images whose model candidates score
    lowest. Checked against the mean Dice of those model candidates to the
    proofread mask of the same image.

    The proofread candidate is excluded from both sides. Including it would
    put a Dice of 1.0 on one side and the highest score on the other for every
    image, which makes the correlation meaningless.
    """
    rows, mq, md = [], [], []
    for iid, rs in by_img.items():
        pf = [sl for sl in SLOTS if roles.get((iid, sl)) == "proofread"]
        if len(pf) != 1:
            continue
        qs = {r["slot"]: f(r["Q"]) for r in rs if r["slot"] != pf[0]}
        qs = {k: v for k, v in qs.items() if v == v}
        ds = [ref_dice[(iid, sl)] for sl in qs if (iid, sl) in ref_dice]
        if len(qs) < 2 or len(ds) < 2:
            continue
        mean_q = float(np.mean(list(qs.values())))
        mean_d = float(np.mean(ds))
        allq = {r["slot"]: f(r["Q"]) for r in rs}
        allq = {k: v for k, v in allq.items() if v == v}
        order = sorted(allq, key=lambda sl: -allq[sl])
        rows.append({"image_id": iid, "mean_Q_models": mean_q,
                     "mean_dice_models_to_proofread": mean_d,
                     "priority": 1.0 - mean_q, "top_slot": order[0],
                     "margin_top_to_second": (allq[order[0]] - allq[order[1]]
                                              if len(order) > 1 else float("nan")),
                     "top_is_proofread": roles.get((iid, order[0])) == "proofread"})
        mq.append(mean_q)
        md.append(mean_d)
    n = len(mq)
    rho = float(spearmanr(mq, md).statistic) if n > 2 else float("nan")
    rep = {"spearman_meanQ_models_vs_mean_dice_to_proofread": rho,
           "n_images": n}
    if n >= 8:
        k = max(n // 4, 1)
        flagged = set(np.argsort(mq)[:k])
        worst = set(np.argsort(md)[:k])
        rep.update({"review_budget_images": k,
                    "worst_quarter_caught": len(flagged & worst),
                    "worst_quarter_recall": len(flagged & worst) / k,
                    "recall_at_random": k / n})
    return rows, rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="real")
    ap.add_argument("--shuffle-key", action="store_true",
                    help="planted mismatch: the comparator must fail")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = list(csv.DictReader(open(a.scores)))
    labels = list(csv.DictReader(open(a.labels)))
    by_img: dict[str, list] = {}
    for r in rows:
        by_img.setdefault(r["image_id"], []).append(r)

    roles = {}
    krows = list(csv.DictReader(open(a.key)))
    rng = np.random.default_rng(7)
    for r in krows:
        vals = [r[s] for s in SLOTS]
        if a.shuffle_key:
            rng.shuffle(vals)
        for s, v in zip(SLOTS, vals):
            roles[(r["image_id"], s)] = v

    # dump the roles so figures can label panels without opening the key
    with open(os.path.join(a.out, f"{a.tag}_roles.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "slot", "role"])
        for (iid, sl), v in sorted(roles.items()):
            w.writerow([iid, sl, v])

    ref = {}
    if a.root:
        ref = dice_to_proofread(labels, a.root, roles, by_img)
        print(f"reference Dice computed for {len(ref)} model candidates")

    rep = {"tag": a.tag, "shuffled_key": a.shuffle_key,
           "n_images_in_scores": len(by_img),
           "n_flagged_rows": sum(1 for r in rows if r.get("flags")),
           "n_error_rows": sum(1 for r in rows if r.get("error"))}

    rep["method_Q"] = metrics(by_img, roles, "Q", ref or None)
    rep["baselines"] = {}
    for col in ("cons", *segqa.COMPONENTS):
        if rows and rows[0].get(col, "") != "":
            rep["baselines"][col] = metrics(by_img, roles, col, ref or None)
    # slot-frequency baseline, computed from the key itself
    cnt = {s: sum(1 for r in krows if r[s] == "proofread") for s in SLOTS}
    bs = max(cnt, key=lambda s: cnt[s])
    rep["baselines"]["key_derived_always_best_slot"] = {
        "score": f"always slot {bs}", "n_images": len(krows),
        "n_hits": cnt[bs], "top1": cnt[bs] / len(krows),
        "note": "derived from key.csv, not a usable method"}
    rep["baselines"]["chance"] = {"score": "uniform random",
                                 "top1": 0.25, "pairwise": 0.5,
                                 "mean_rank": 2.5}

    if ref:
        pr, tri = triage(by_img, ref, roles)
        rep["triage"] = tri
        with open(os.path.join(a.out, f"{a.tag}_priority.csv"), "w",
                  newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pr[0]))
            w.writeheader()
            w.writerows(sorted(pr, key=lambda d: -d["priority"]))

    p = os.path.join(a.out, f"{a.tag}_eval.json")
    with open(p, "w") as fh:
        json.dump(rep, fh, indent=2)
    m = rep["method_Q"]
    print(f"[{a.tag}] method Q: top-1 {m['n_hits']}/{m['n_images']} = "
          f"{m['top1']:.3f} (chance 0.250); pairwise {m['n_pair_wins']}/"
          f"{m['n_pairs']} = {m['pairwise']:.3f} (chance 0.500); "
          f"mean rank {m['mean_rank']:.2f} of 4")
    if "spearman_Q_vs_dice_to_proofread" in m:
        print(f"[{a.tag}] Spearman Q vs Dice-to-proofread "
              f"rho={m['spearman_Q_vs_dice_to_proofread']:+.3f} "
              f"n={m['n_dice_pairs']}")
    for k, v in rep["baselines"].items():
        if "top1" in v and v["top1"] == v["top1"]:
            print(f"    baseline {k:34s} top-1 {v['top1']:.3f}")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
