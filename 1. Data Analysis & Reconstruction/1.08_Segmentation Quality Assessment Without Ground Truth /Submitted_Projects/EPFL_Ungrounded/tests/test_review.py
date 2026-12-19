"""Review order (hack.features.review) on small hand-made tables."""

import numpy as np
import pandas as pd

from hack.features import review as R


def _scores(rows):
    """rows: (volume, pred_id, method, score) -> scores table with rank 1 = best, ties by pred_id."""
    df = pd.DataFrame(rows, columns=["volume", "pred_id", "method", "score"])
    df = df.sort_values(["volume", "method", "score", "pred_id"], ascending=[True, True, False, True])
    df["rank"] = df.groupby(["volume", "method"]).cumcount() + 1
    return df


def _table():
    """10 volumes; v0 lowest best, v1 near tie and other method disagrees, v2 near tie only, v3 disagree only."""
    rows = []
    best = {f"v{i}": 0.5 + 0.05 * i for i in range(10)}
    gap = {f"v{i}": 0.2 for i in range(10)} | {"v1": 0.001, "v2": 0.002, "v9": 0.003}
    for v, b in best.items():
        rows += [(v, "A", "main", b), (v, "B", "main", b - gap[v]), (v, "C", "main", b - 0.3)]
        alt_best = "B" if v in ("v1", "v3") else "A"
        rows += [(v, p, "other", 1.0 if p == alt_best else 0.0) for p in "ABC"]
    return _scores(rows)


def test_tiers_and_order():
    r = R.volume_order(_table(), "main", "other").set_index("volume")
    assert r.loc["v0", "tier"] == 1 and r.loc["v1", "tier"] == 1  # lowest two of ten (20%)
    assert r.loc["v2", "tier"] == 2 and r.loc["v3", "tier"] == 2 and r.loc["v9", "tier"] == 2
    assert (r.drop(index=["v0", "v1", "v2", "v3", "v9"])["tier"] == 3).all()
    order = list(r.sort_values("review_rank").index)
    assert order[:2] == ["v0", "v1"]  # tier 1, lowest best first
    # tier 2: near ties by smallest gap (v2 0.002, v9 0.003); v3 has only the disagreement, gap 0.2, so last
    assert order[2:5] == ["v2", "v9", "v3"]
    assert r.loc["v3", "action"] == "choose between A and B"
    assert r.loc["v2", "action"] == "choose between A and B"
    assert r.loc["v0", "action"] == "check the label of A"
    assert "other picks B" in r.loc["v1", "reason"]
    assert list(r["review_rank"].sort_values()) == list(range(1, 11))


def test_both_signals_before_one():
    t = _table()
    t.loc[(t["volume"] == "v9") & (t["method"] == "other"), "score"] = [0.0, 1.0, 0.0]  # other now picks B on v9
    t = _scores(t[["volume", "pred_id", "method", "score"]].values.tolist())
    r = R.volume_order(t, "main", "other")
    tier2 = list(r.loc[r["tier"] == 2, "volume"])
    assert tier2 == ["v9", "v2", "v3"]  # v9: near tie and disagreement, before v2 with a smaller gap


def test_missing_score_and_single_prediction():
    rows = [("a", "1", "main", np.nan), ("a", "2", "main", np.nan)]
    rows += [(f"b{i}", "1", "main", 0.9 + 0.01 * i) for i in range(5)]  # one prediction each: no gap
    r = R.volume_order(_scores(rows), "main").set_index("volume")
    assert r.loc["a", "tier"] == 1 and "no score" in r.loc["a", "reason"]
    assert r.loc["b0", "tier"] == 3 and np.isnan(r.loc["b0", "gap_pct"])
    assert not r["methods_disagree"].any()


def test_region_order_and_empty_volume():
    vols = R.volume_order(_table(), "main", "other")
    regions = pd.DataFrame({
        "volume": ["v0"] * 5 + ["v5"],
        "prediction": ["A", "A", "A", "A", "B", "B"],  # v0 picks A, so the B region is dropped; v5 picks A too
        "check": ["appearance", "edges", "stray", "sequence", "stray", "stray"],
        "area_nm2": [9e6, 5e5, 1e5, 2e5, 1e9, 1e9],
    })
    out = R.review_list(vols, regions, R.CHECK_ORDER["fibsem"], "area_nm2")
    v0 = out[out["volume"] == "v0"]
    assert list(v0["check"]) == ["sequence", "stray", "edges", "appearance"]  # label-only by area, then image
    assert list(v0["region_rank"]) == [1, 2, 3, 4]
    assert len(out[out["volume"] == "v5"]) == 1 and out.loc[out["volume"] == "v5", "region_rank"].isna().all()
    assert out["volume"].nunique() == 10 and out["review_rank"].is_monotonic_increasing


def test_unlisted_check_goes_last():
    g = R.check_group(pd.Series(["appearance", "new_check", "stray"]), R.CHECK_ORDER["fibsem"])
    assert list(g) == [3, 4, 1]
