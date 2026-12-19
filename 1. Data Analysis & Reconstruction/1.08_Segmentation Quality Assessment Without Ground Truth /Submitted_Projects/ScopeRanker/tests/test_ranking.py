import numpy as np, pandas as pd
from src.config import load_config
from src.ranking import (compute_scores, GROUPS, composite_from_groups, rank_uncertainty, fit_group_weights, review_priority)


def _df():
    rng = np.random.default_rng(0)
    rows = []
    for r in range(4):
        for v, q in zip("abc", (0.9, 0.6, 0.3)):
            rows.append(dict(roi_id=f"r{r}", variant=v, file=f"r{r}/{v}", consensus_dice=q + rng.normal(0, .02),
                             mean_pairwise_dice=q, boundary_disagreement=1 - q, edge_score=q, grad_percentile=q,
                             small_object_fraction=1 - q, hole_fraction=0.0, roughness=1.0, label_speckle=1 - q,
                             anomaly_score=1 - q, disagree_frac=0.3, img_snr_proxy=5.0, n_variants=3))
    return pd.DataFrame(rows)


def test_ranking_order_and_columns():
    res = compute_scores(_df(), load_config())
    assert (res[res.variant == "a"]["rank"] == 1).all() and (res[res.variant == "c"]["rank"] == 3).all()
    assert res["composite"].between(0, 100).all()
    assert {"rank_lo", "rank_hi", "p_best", "explanation"} <= set(res.columns)
    assert (res[res.variant == "a"]["p_best"] > 0.9).all()


def test_missing_metrics_handled():
    d = _df(); d.loc[:, ["consensus_dice", "mean_pairwise_dice", "boundary_disagreement"]] = np.nan
    res = compute_scores(d, load_config())
    assert res["composite"].notna().all() and res["g_agreement"].isna().all()


def test_weights_affect_composite_and_rank_uncertainty_shape():
    res = compute_scores(_df(), load_config())
    w0 = {g: 0.0 for g in GROUPS}; w0["agreement"] = 1.0
    assert not np.allclose(composite_from_groups(res, w0), res["composite"])
    G = res[[f"g_{g}" for g in GROUPS]].to_numpy()[:3]
    out = rank_uncertainty(G, [1] * 5, 50, 20.0, np.random.default_rng(0))
    assert all(len(o) == 3 for o in out)


def test_calibration_and_priority():
    res = compute_scores(_df(), load_config())
    gt = res[["roi_id", "variant"]].assign(dice=[0.9, 0.6, 0.3] * 4)
    w = fit_group_weights(res, gt)
    assert set(w) == set(GROUPS) and abs(sum(w.values()) - 5) < 1e-6
    assert len(review_priority(res)) == 4
