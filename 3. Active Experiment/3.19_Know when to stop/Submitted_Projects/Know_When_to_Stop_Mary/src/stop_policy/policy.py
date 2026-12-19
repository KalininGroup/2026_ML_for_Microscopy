"""The decision policy and the control policies, run through the starter Replay.

Our policy, for every region of the held-out specimen:
    1. request bse_low  -> fraction A from the BSE ensemble
    2. request se_low   -> fraction B from the SE ensemble
    3. answer = (A + B) / 2 ; disagreement = |A - B| in pp
    4. ACCEPT if disagreement <= T, else ABSTAIN
High-dwell views are never requested. Labels are read only after all
decisions, for scoring.

Controls: training_mean, always_low, always_high, and equal-budget random
upgrades random_upgrade_b{budget%}_s{seed} at several declared budgets.
The row format matches what reliable_sem.benchmark.summarize expects.

Segmentation IoU (scoring only):
    always_low / always_high / random: IoU of the mask that produced the answer.
    ours: mean of the bse_low-mask IoU and the se_low-mask IoU (the answer is the
          average of the two fractions, so there is no single mask behind it).
    training_mean: None (no segmentation), as in the starter.
"""

import numpy as np

from . import config as C


# ---------------- pure helpers (no torch, easy to test) ----------------
def combine(frac_bse, frac_se):
    """(answer fraction, disagreement in pp) from two fractions in 0..1."""
    return (frac_bse + frac_se) / 2, abs(frac_bse - frac_se) * 100


def decide(disagreement_pp, threshold):
    """True = accept. threshold None means accept everything."""
    return threshold is None or disagreement_pp <= threshold


def policy_name(threshold):
    return "ours_accept_all" if threshold is None else f"ours_T{threshold}"


def random_name(fraction, seed):
    return f"random_upgrade_b{round(fraction * 100)}_s{seed}"


def iou(pred, truth):
    """Binary IoU; 1.0 when both masks are empty."""
    union = np.logical_or(pred, truth).sum()
    return float(np.logical_and(pred, truth).sum() / union) if union else 1.0


def make_row(policy, region, pred, truth, accepted, cost, requested, iou_value=None):
    return dict(policy=policy, specimen=region["specimen"], roi=region["roi"], prediction_fraction=pred,
                reference_fraction=truth, error_pp=abs(pred - truth) * 100, iou=iou_value,
                accepted=bool(accepted), cost_proxy=float(cost), requested=";".join(requested))


def random_upgrade_sets(n_regions, n_seeds=C.N_SEEDS, fraction=C.UPGRADE_FRACTION):
    """Indices that get bse_high, one set per seed (same generator as the reported 50% run).

    All regions are equal-sized crops, so an equal number of upgrades is an
    exactly equal extra budget (docs/evaluation.md, item 7).
    """
    k = int(n_regions * fraction)          # = n_regions // 2 for the default 0.5
    return [set(np.random.default_rng(s).choice(n_regions, k, replace=False)) for s in range(n_seeds)]


# ---------------- full run over the three folds ----------------
def run_policies(dataset, ensembles, device, t_list=C.T_LIST, t_headline=C.T_HEADLINE, n_seeds=C.N_SEEDS,
                 upgrade_fractions=C.UPGRADE_FRACTIONS):
    """Return (rows for summarize, decision trace for the headline threshold).

    ensembles: {(modality, held_out): [models]} from train.fold_ensembles.
    """
    from reliable_sem.core import Replay

    from .predict import ensemble_mask

    rows, trace = [], []
    for held_out, train, test in dataset.folds():
        bse = ensembles[("BSE", held_out)]
        se = ensembles[("SE", held_out)]
        tmean = float(np.mean([dataset.label(r["roi"]).mean() for r in train]))
        f_low, f_high, c_low, c_high, i_low, i_high = [], [], [], [], [], []

        for r in test:
            # ----- our policy: sequential requests through Replay, no labels -----
            rp = Replay(r, dataset.image)
            o1 = rp.request(C.FIRST_VIEW)
            m_bse, _ = ensemble_mask(bse, o1.image, device)
            fb = float(m_bse.mean())
            cost_after_low = rp.cost
            o2 = rp.request(C.SECOND_VIEW)
            m_se, _ = ensemble_mask(se, o2.image, device)
            fs = float(m_se.mean())
            answer, dis = combine(fb, fs)

            # ----- high-dwell control prediction (also decided without labels) -----
            rh = Replay(r, dataset.image)
            rh.request("bse_low")
            oh = rh.request("bse_high")
            m_high, _ = ensemble_mask(bse, oh.image, device)
            fh = float(m_high.mean())

            # ----- evaluation only, after every decision for this region -----
            label = dataset.label(r["roi"])
            truth = float(label.mean())
            iou_b, iou_s, iou_h = iou(m_bse, label), iou(m_se, label), iou(m_high, label)
            iou_ours = (iou_b + iou_s) / 2

            for t in t_list:
                rows.append(make_row(policy_name(t), r, answer, truth, decide(dis, t), rp.cost, rp.requested, iou_ours))
            trace.append(dict(test_metal=held_out, roi=r["roi"], bse_low_pct=fb * 100, se_low_pct=fs * 100,
                              disagree_pp=dis, answer_pct=answer * 100,
                              decision="ACCEPT" if decide(dis, t_headline) else "ABSTAIN",
                              cost=rp.cost, true_pct=truth * 100, error_pp=abs(answer - truth) * 100,
                              err_bse_low_pp=abs(fb - truth) * 100, err_se_low_pp=abs(fs - truth) * 100,
                              bse_high_pct=fh * 100, err_bse_high_pp=abs(fh - truth) * 100,
                              iou_bse_low=iou_b, iou_se_low=iou_s, iou_bse_high=iou_h))

            rows.append(make_row("training_mean", r, tmean, truth, True, cost_after_low, ["bse_low"], None))
            rows.append(make_row("always_low", r, fb, truth, True, cost_after_low, ["bse_low"], iou_b))
            rows.append(make_row("always_high", r, fh, truth, True, rh.cost, rh.requested, iou_h))
            f_low.append(fb); f_high.append(fh); c_low.append(cost_after_low); c_high.append(rh.cost)
            i_low.append(iou_b); i_high.append(iou_h)

        # ----- random upgrades: several declared budgets x n_seeds seeds -----
        for frac in upgrade_fractions:
            for seed, up in enumerate(random_upgrade_sets(len(test), n_seeds, frac)):
                for i, r in enumerate(test):
                    truth = float(dataset.label(r["roi"]).mean())
                    hi = i in up
                    rows.append(make_row(random_name(frac, seed), r, f_high[i] if hi else f_low[i], truth, True,
                                         c_high[i] if hi else c_low[i],
                                         ["bse_low", "bse_high"] if hi else ["bse_low"],
                                         i_high[i] if hi else i_low[i]))
    return rows, trace


# ---------------- examples for the report (from the decision trace) ----------------
def pick_examples(trace, tol=C.TOL, margin=C.EXAMPLE_MARGIN):
    """Regions illustrating when the extra view helped and when the policy failed.

    se_low_helped      averaging with se_low beat bse_low alone by >= margin pp
    se_low_hurt        averaging made the answer worse by >= margin pp
    caught_error       bse_low alone was wrong (> tol) and the policy abstained
    confident_wrong    accepted although the answer was wrong (> tol): a wrong stop
    needless_abstain   abstained although the answer was within tol
    """
    ex = {k: [] for k in ("se_low_helped", "se_low_hurt", "caught_error", "confident_wrong", "needless_abstain")}
    for t in trace:
        gain = t["err_bse_low_pp"] - t["error_pp"]
        if gain >= margin:
            ex["se_low_helped"].append(t)
        if gain <= -margin:
            ex["se_low_hurt"].append(t)
        if t["decision"] == "ABSTAIN" and t["err_bse_low_pp"] > tol:
            ex["caught_error"].append(t)
        if t["decision"] == "ACCEPT" and t["error_pp"] > tol:
            ex["confident_wrong"].append(t)
        if t["decision"] == "ABSTAIN" and t["error_pp"] <= tol:
            ex["needless_abstain"].append(t)
    return ex
