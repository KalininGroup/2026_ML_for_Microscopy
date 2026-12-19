"""Deterministic unit tests (plain asserts; no pytest needed). Exit code 0 = all pass."""
import math
import random
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core, reliability as rel  # noqa: E402
from atoms_challenge.data import save_dataset  # noqa: E402

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def V(raw, gauss, rc=None, gc=None):
    raw, gauss = np.asarray(raw, float).reshape(-1, 2), np.asarray(gauss, float).reshape(-1, 2)
    return {"raw": {"xy": raw, "confidence": np.asarray(rc if rc is not None else [0.9] * len(raw), float), "image_confidence": 0.9},
            "gaussian": {"xy": gauss, "confidence": np.asarray(gc if gc is not None else [0.9] * len(gauss), float), "image_confidence": 0.8}}


# ------------------------------------------------------------- matching
@test
def match_empty_inputs():
    for a, b in [([], []), ([[1, 1]], []), ([], [[1, 1]])]:
        p, d, ru, gu = core.cross_view_match(a, b)
        assert len(p) == 0 and len(d) == 0
        assert len(ru) == len(np.reshape(a, (-1, 2))) and len(gu) == len(np.reshape(b, (-1, 2)))


@test
def match_identical_points():
    pts = [[10, 10], [20, 10], [30, 15]]
    p, d, ru, gu = core.cross_view_match(pts, pts)
    assert p.tolist() == [[0, 0], [1, 1], [2, 2]] and np.allclose(d, 0) and len(ru) == len(gu) == 0


@test
def match_cardinality_beats_greedy_distance():
    # Greedy nearest would take A-P (1.0) and leave B unmatched; optimum is A-Q, B-P.
    raw = [[0, 0], [2.0, 0]]
    gauss = [[1.0, 0], [-1.9, 0]]
    p, d, _, _ = core.cross_view_match(raw, gauss)
    assert len(p) == 2 and sorted(p.tolist()) == [[0, 1], [1, 0]]


@test
def match_competing_candidates_min_distance():
    raw = [[0, 0], [3.5, 0]]
    gauss = [[1.8, 0]]
    p, d, ru, gu = core.cross_view_match(raw, gauss)
    assert p.tolist() == [[1, 0]] and math.isclose(d[0], 1.7) and ru.tolist() == [0]


@test
def match_radius_boundary_and_outside():
    p, d, _, _ = core.cross_view_match([[0, 0]], [[2.0, 0]])
    assert len(p) == 1  # official rule: distance <= tolerance matches
    p, d, ru, gu = core.cross_view_match([[0, 0]], [[2.0001, 0]])
    assert len(p) == 0 and ru.tolist() == [0] and gu.tolist() == [0]


@test
def match_one_to_one():
    p, d, ru, gu = core.cross_view_match([[5, 5], [5, 5]], [[5.5, 5]])
    assert len(p) == 1 and len(ru) == 1 and len(gu) == 0


@test
def match_deterministic_and_permutation_invariant():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 50, (40, 2))
    gauss = raw + rng.normal(0, 0.7, raw.shape)
    a = core.cross_view_match(raw, gauss)
    b = core.cross_view_match(raw, gauss)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    perm = rng.permutation(40)
    c = core.cross_view_match(raw[perm], gauss)
    pairs_a = {(tuple(raw[i]), tuple(gauss[j])) for i, j in a[0]}
    pairs_c = {(tuple(raw[perm][i]), tuple(gauss[j])) for i, j in c[0]}
    assert len(a[0]) == len(c[0]) and math.isclose(a[1].sum(), c[1].sum(), rel_tol=1e-12)
    assert pairs_a == pairs_c


# ------------------------------------------------------------- fusion
CAND = {c["name"]: c for c in core.CANDIDATES}


@test
def fusion_policies():
    views = V(raw=[[10, 10], [20, 20], [40, 40]], gauss=[[10.5, 10], [30, 30]],
              rc=[0.9, 0.6, 0.95], gc=[0.8, 0.72])
    xy, conf, src = core.fuse(views, CAND["gaussian_only"])
    assert np.array_equal(xy, views["gaussian"]["xy"])
    xy, conf, src = core.fuse(views, CAND["union"])
    # matched once (Gaussian coordinate), unmatched Gaussian kept, both unmatched raw kept
    assert xy.tolist() == [[10.5, 10], [30, 30], [20, 20], [40, 40]]
    assert src.tolist() == ["matched", "gaussian_only", "raw_only", "raw_only"]
    xy, _, src = core.fuse(views, CAND["filtered_union_t0.7"])
    assert xy.tolist() == [[10.5, 10], [30, 30], [40, 40]]  # 0.72 kept (>=), raw 0.6 dropped
    xy, _, src = core.fuse(views, CAND["filtered_union_t0.85"])
    assert xy.tolist() == [[10.5, 10], [40, 40]]  # matched kept regardless of confidence


@test
def fusion_empty_views():
    for raw, gauss in [([], []), ([[5, 5]], []), ([], [[5, 5]])]:
        for c in core.CANDIDATES:
            xy, conf, src = core.fuse(V(raw, gauss), c)
            assert xy.shape[1] == 2 and len(xy) == len(conf) == len(src)


# ------------------------------------------------------------- scores
@test
def scores_edge_cases():
    s = core.image_scores(V([], []))
    assert s["agreement"] == 0 and s["combined"] == 0
    s = core.image_scores(V([[5, 5]], []))
    assert s["agreement"] == 0 and s["combined"] == 0
    s = core.image_scores(V([[5, 5], [15, 5]], [[5, 5], [15, 5]]))
    assert s["agreement"] == 1 and s["combined"] == 1
    s = core.image_scores(V([[5, 5], [15, 5], [30, 30]], [[5.5, 5], [15.5, 5]]))
    assert math.isclose(s["agreement"], 0.8) and math.isclose(s["median_displacement_px"], 0.5)
    assert math.isclose(s["combined"], 0.8 * math.exp(-1))
    assert s["official_gaussian"] == 0.8 and s["official_raw"] == 0.9
    assert math.isclose(core.column_stability(0.5), math.exp(-1))


# ------------------------------------------------------------- selection rule
@test
def selection_rule():
    rs = [{"name": "gaussian_only", "simplicity": 0, "f1": 0.900, "mean_error_px": 0.40},
          {"name": "union", "simplicity": 1, "f1": 0.904, "mean_error_px": 0.45},
          {"name": "filtered_union_t0.5", "simplicity": 2, "f1": 0.905, "mean_error_px": 0.50}]
    # gaussian 0.900 < 0.905-0.002 is ineligible; union beats t0.5 on error
    name, trace = core.select_candidate(rs)
    assert name == "union" and trace["eligible"] == ["union", "filtered_union_t0.5"]
    rs_strict = [dict(r) for r in rs]
    rs_strict[1]["f1"] = 0.901  # now only t0.5 is within tolerance of F1_max
    assert core.select_candidate(rs_strict)[0] == "filtered_union_t0.5"
    for _ in range(10):  # order independence
        random.shuffle(rs)
        assert core.select_candidate(rs)[0] == "union"
    rs2 = [{"name": "gaussian_only", "simplicity": 0, "f1": 0.904, "mean_error_px": 0.4005},
           {"name": "union", "simplicity": 1, "f1": 0.905, "mean_error_px": 0.4000}]
    assert core.select_candidate(rs2)[0] == "gaussian_only"  # errors tied within 0.001 px
    rs3 = [{"name": "union", "simplicity": 1, "f1": 0.5, "mean_error_px": None},
           {"name": "gaussian_only", "simplicity": 0, "f1": 0.5, "mean_error_px": 0.9}]
    assert core.select_candidate(rs3)[0] == "gaussian_only"  # undefined error = +inf


@test
def merge_identical_policies():
    a = {"i1": np.array([[1.0, 2.0]]), "i2": np.zeros((0, 2))}
    b = {"i1": np.array([[1.0, 2.0]]), "i2": np.zeros((0, 2))}
    c = {"i1": np.array([[1.0, 2.5]]), "i2": np.zeros((0, 2))}
    assert core.merge_identical({"union": a, "t0.5": b, "t0.85": c}) == [["union", "t0.5"], ["t0.85"]]


# ------------------------------------------------------------- CSV + official scorer
@test
def csv_roundtrip_and_zero_detections_are_scored():
    tmp = Path(tempfile.mkdtemp(prefix="trust_tests_", dir=ROOT))
    try:
        img = np.zeros((32, 32), np.float32)
        ref = np.array([[10.0, 10.0], [20.0, 20.0]])
        samples = [dict(image_id=f"s{k}-n0", image=img, xy=ref, group_id=f"s{k}", split="test",
                        domain="unit", noise_level="0", pixel_size_nm="", source="unit") for k in range(3)]
        save_dataset(samples, tmp / "ds", {"dataset": "unit"})
        views = {"s0-n0": V([[10, 10], [20, 20]], [[10, 10], [20, 20]]),
                 "s1-n0": V([], []),  # zero detections in both views
                 "s2-n0": V([[10.5, 10]], [])}
        rows = [r for k, v in views.items() for r in core.view_rows(k, v)]
        core.write_csv(tmp / "cache.csv", rows)
        back = core.load_view_cache(tmp / "cache.csv")
        assert set(back) == set(views)
        for k in views:
            for view in ("raw", "gaussian"):
                assert np.array_equal(back[k][view]["xy"], views[k][view]["xy"])
        pred = []
        for k, v in back.items():
            xy, conf, _ = core.fuse(v, CAND["union"])
            pred += core.prediction_rows(k, xy, conf, core.image_scores(v)["combined"])
        core.write_csv(tmp / "pred.csv", pred)
        summary, per = rel.run_official(tmp / "ds", "test", tmp / "pred.csv", tmp / "eval")
        assert len(per) == 3  # the empty image is not dropped
        empty = [r for r in per if r["image_id"] == "s1-n0"][0]
        assert empty["tp"] == 0 and empty["fn"] == 2 and empty["f1"] == 0 and empty["mean_error_px"] is None
        curve = rel.curve_with_scores(per, {r["image_id"]: 0.0 if r["image_id"] == "s1-n0" else 1.0 for r in per})
        assert curve[-1]["accepted_images"] == 3 and curve[-1]["total_images"] == 3
        assert math.isclose(curve[-1]["accepted_failure_rate"], 2 / 3)  # s1 (F1 0) and s2 (F1 0.667)
    finally:
        shutil.rmtree(tmp)


# ------------------------------------------------------------- reliability helpers
@test
def ties_and_random_baselines():
    rows = [{"image_id": f"i{k}", "group_id": f"g{k // 2}", "f1": 0.5 if k < 3 else 1.0,
             "tp": 1, "fp": 0, "fn": 0, "matched_distance_sum_px": 0.1, "mean_error_px": 0.1} for k in range(10)]
    st = rel.tie_stats({f"i{k}": 1.0 for k in range(10)})
    assert st["n_distinct_scores"] == 1 and st["n_images_in_ties"] == 10
    rnd = rel.random_ranking_curve(rows, n=400)
    assert all(math.isclose(r["theoretical_expected_failure_rate"], 0.3) for r in rnd)
    assert abs(rnd[0]["accepted_failure_rate"] - 0.3) < 0.05
    perfect = {f"i{k}": float(k) for k in range(10)}  # failures (k<3) ranked last
    tb = rel.random_tiebreak_curve(rows, perfect, n=20)
    assert tb[1]["accepted_failure_rate"] == 0.0  # 50% coverage excludes all failures
    sp = rel.spearman_grouped(rows, perfect, "f1", n_boot=200)
    assert sp["rho"] > 0.7 and sp["n_groups"] == 5 and sp["ci_low"] <= sp["rho"] <= sp["ci_high"]


if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
