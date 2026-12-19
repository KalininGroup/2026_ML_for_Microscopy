"""CPU checks of ours.policy (E4) on the starter's synthetic demo with a fabricated outer cache
and hand-built risk models: the sequential rule on hand-made cases with its exact decision-log
rows and reasons, Replay-only access and the label guard, both cost conventions, the equal-cost
random arm, random abstention, order sensitivity and risk-coverage against brute force or hand
values, every metric and count end to end through the CLI against an independent hand
computation, refusals, figures, the second arm, no torch import, and a mutation check."""

import csv
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")  # ours.fuse needs OpenCV, which the starter install used by CI lacks

from reliable_sem.benchmark import run as starter_run
from reliable_sem.core import Dataset
from reliable_sem.demo import make_demo
from ours import policy
from ours import reliability as rel
from ours.common import REPO_ROOT, VIEWS, LeakageError, cache_dir, index_sha256

SIDE = 128
NPIX = SIDE * SIDE
ARM = ("bse_low", "se_low", "bse_high")
ALPHA = (0.0, -10.0, -20.0)  # intercept of the hand-built model at stage 1, 2, 3
GAIN = {"outer_synthetic_0": 1.0, "outer_synthetic_1": 2.0, "outer_synthetic_2": 0.5}  # a different model per fold
LEVELS = ("B0", "B1", "B25", "B50", "B100")
CAP_SHARE = {"B0": 0, "B1": 0, "B25": 0.25, "B50": 0.5, "B100": 1.0}

# Per region in index order: predicted-error bases (stage 1, 2, 3) in pp, and false-carbide blocks
# in pp of the region: a (bse_low and weak se_low), b (bse_low only), s (strong se_low), w (weak
# se_low only), h (bse_high, inside a, b, s, w), h0 (bse_high only). With the map values of
# make_maps the errors are E1 = a + b, E2 = a + s, E3 = h, always_high h + h0, se_low a + s + w.
DESIGN = [
    ((2, 9, 9), (0, 1, 3, 0, 2, 1)),  # accept at stage 1
    ((8, 3, 6), (1, 1, 0, 2, 3, 1)),  # request, accept at 2; the request was unneeded (E1 = 2)
    ((9, 7, 2), (6, 2, 0, 0, 1, 1)),  # reaches the high-dwell stage first in fold 0; accept at 3
    ((9, 8, 7), (8, 1, 0, 0, 4, 1)),  # cap or end of the arm: abstains, final error within at B50+
    ((7, 6, 3), (0, 6, 7, 0, 7, 1)),  # accept at 3 with error 7: wrong accept
    ((6, 9, 4), (2, 1, 0, 0, 1, 1)),  # second at the high stage in fold 1; two unneeded requests
    ((1, 8, 8), (1, 8, 2, 0, 2, 1)),  # accept at 1 with error 9: wrong accept
    ((9, 2, 9), (3, 6, 0, 0, 6, 1)),  # accept at 2
    ((9, 9, 9), (10, 0, 0, 0, 10, 1)),  # abstain everywhere
    ((8, 9, 8), (2, 0, 0, 0, 2, 1)),  # abstain although within
    ((3, 6, 6), (2, 0, 2, 0, 3, 1)),  # accept at 1
    ((4, 7, 1), (0, 4, 6, 0, 2, 1)),  # accept at 1
]
SEED_P = {1: {10: (7, 6, 6)}}  # seed-specific changes, so the seeds differ
SEED_BLOCKS = {2: {0: (0, 3, 3, 0, 2, 1)}}


# --------------------------------------------------------------- fabrication


def stage_model(k, gain):
    """Predicted error = alpha_k + 1000 k gain x tta_spread at stage k."""
    return rel.RiskModel(("tta_spread",), (0.0,), (1.0,), (ALPHA[k - 1], 1000.0 * k * gain), False)


def model_set(gain):
    return {"bse_low": stage_model(1, gain), "bse_low+se_low": stage_model(2, gain),
            "bse_low+se_low+bse_high": stage_model(3, gain),
            "bse_low+bse_high": rel.RiskModel(("tta_spread",), (0.0,), (1.0,), (-10.0, 2000.0 * gain), False)}


def risk_doc(gains=GAIN):
    return {"inner_seed": 0, "folds": {f: {"states": {n: {"chosen": {"model": m.to_dict()}}
                                                      for n, m in model_set(g).items()}} for f, g in gains.items()}}


def spreads(P, gain):
    """Per-view TTA spreads that give the predicted errors P with stage_model."""
    S = [(p - a) / (1000.0 * gain) for p, a in zip(P, ALPHA)]
    return {"bse_low": S[0], "se_low": S[1] - S[0], "bse_high": S[2] - S[1], "se_high": 0.0}


def members(f50, s):
    return [f50 + s * (1 if j % 2 == 0 else -1) for j in range(8)]  # population std exactly s


def design(seed, i):
    base, blocks = DESIGN[i]
    base = SEED_P.get(seed, {}).get(i, base)
    blocks = SEED_BLOCKS.get(seed, {}).get(i, blocks)
    return [b + 0.001 * i + 0.0001 * k for k, b in enumerate(base, 1)], blocks  # no ties in predicted error


def make_maps(lab, blocks, rng):
    a, b, s, w, h, h0 = (round(x / 100 * lab.size) for x in blocks)
    bg = rng.permutation(np.flatnonzero(~lab))
    A, B, S, W = np.split(bg[:a + b + s + w], np.cumsum([a, b, s]))
    H1, H0 = bg[:h], bg[a + b + s + w:a + b + s + w + h0]
    assert h <= a + b + s + w
    low = np.where(lab, 0.8, 0.2)
    low.flat[np.r_[A, B]] = 0.8
    se = np.where(lab, 0.6, 0.1)
    se.flat[np.r_[A, W]] = 0.6
    se.flat[S] = 0.95
    high = np.where(lab, 1.0, 0.0)
    high.flat[np.r_[H1, H0]] = 1.0
    return {"bse_low": low, "se_low": se, "bse_high": high, "se_high": high.copy()}


def write_outer_cache(data, root, seed, design_fn=design):
    ds = Dataset(data)
    index = [r["roi"] for r in ds.regions]
    for held, train, test in ds.folds():
        fold = f"outer_{held}"
        d = cache_dir(root, fold, seed)
        d.mkdir(parents=True, exist_ok=True)
        entries = {}
        for r in test:
            i = index.index(r["roi"])
            P, blocks = design_fn(seed, i)
            maps = make_maps(ds.label(r["roi"]), blocks, np.random.default_rng([seed, i]))
            sp = spreads(P, GAIN[fold])
            for view, p in maps.items():
                p16 = p.astype(np.float16)
                np.save(d / f"{r['roi']}__{view}.npy", p16)
                f50 = float((p16.astype(np.float32) > 0.5).mean())
                entries[f"{r['roi']}__{view}"] = {"roi": r["roi"], "view": view, "fraction_p50": f50,
                                                  "member_fraction_p50": members(f50, sp[view])}
        meta = {"fold": fold, "seed": seed, "checkpoint": "synthetic", "checkpoint_sha256": "0" * 64,
                "created": {"local": "n/a", "utc": "n/a"}, "data_index_sha256": index_sha256(data),
                "predict_rois": [r["roi"] for r in test], "training_rois": [r["roi"] for r in train],
                "entries": entries}
        (d / "meta.json").write_text(json.dumps(meta))


def e4(w, out, *extra, seeds=("0",), data=None, cache=None, risk=None, prereg=None):
    return policy.main(["--data", str(data or w["data"]), "--cache-root", str(cache or w["cache"]),
                        "--risk-models", str(risk or w["risk"]), "--seeds", *seeds, "--out", str(out),
                        "--prereg", str(prereg or w["prereg"]), *extra])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("e4")
    data = root / "demo"
    make_demo(data, side=SIDE)
    for seed in (0, 1, 2):
        write_outer_cache(data, root / "cache", seed)
    risk = root / "risk_models.json"
    risk.write_text(json.dumps(risk_doc()))
    prereg = root / "prereg.md"
    prereg.write_text("stand-in for PREREGISTRATION.md\n")
    fitted, otsu = root / "fitted", root / "otsu"
    starter_run(data, fitted, "fitted")
    starter_run(data, otsu, "otsu")
    w = {"root": root, "data": data, "cache": root / "cache", "risk": risk, "prereg": prereg,
         "baselines": (fitted, otsu), "out": root / "out"}
    assert e4(w, w["out"], "--baseline-dirs", str(fitted), str(otsu), seeds=("0", "1", "2")) == 0
    return w


def read_csv(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------- in-memory rule fixtures


class MemorySource:
    """Stand-in for policy.RegionSource: maps and entries of one region in memory."""

    def __init__(self, roi, maps, entries):
        self.roi, self.maps, self.entries, self.loads = roi, maps, entries, []

    def load(self, roi, view):
        assert roi == self.roi
        self.loads.append(view)
        return self.maps[view]

    def entry(self, view):
        return self.entries[view]


MINI = 96
MINI_LOW = (5e-7, 3e-7, 5e-7, 3e-7)  # low dwell per region: differs within the fold


def mini_fold(bases, gain=1.0):
    """Four regions (r0..r3) with designed predicted errors (exact bases, no offsets)."""
    rng = np.random.default_rng(5)
    from scipy import ndimage
    field = ndimage.gaussian_filter(rng.normal(size=(MINI, MINI)), 3)
    lab = field > np.quantile(field, 0.7)
    regions, sources = [], {}
    for i, P in enumerate(bases):
        roi = f"r{i}"
        regions.append({"roi": roi, "specimen": "S", "crop_yxhw": [0, 0, MINI, MINI],
                        "views": {v: {"dwell_s": 1e-5 if v.endswith("_high") else MINI_LOW[i]} for v in VIEWS}})
        maps = {v: m.astype(np.float16) for v, m in make_maps(lab, (0, 0, 0, 0, 0, 0), rng).items()}
        sp = spreads(P, gain)
        entries = {v: {"member_fraction_p50": members(0.3, sp[v])} for v in VIEWS}
        sources[roi] = MemorySource(roi, maps, entries)
    return regions, sources, model_set(gain)


def costs_by_hand(i):
    low = MINI_LOW[i] * 1e6 * MINI * MINI
    high = 1e-5 * 1e6 * MINI * MINI
    return low, high


def steps_of(outcome):
    return [(s["step"], rel.state_name(s["state"]), s["decision"], s["reason"]) for s in outcome["steps"]]


ABOVE = "is above 5 pp"


def check_rule_cases():
    """Hand-made cases with their exact decision-log rows and reasons. Bases per region:
    r0 accepts at stage 1, r1 requests then accepts at 2, r2 requests twice then accepts at 3,
    r3 reaches the high-dwell stage after r2 and never accepts."""
    regions, sources, models = mini_fold([(2, 9, 9), (8, 3, 6), (9, 7, 2), (9, 8, 7)])
    expected = {
        "B25": [
            [(1, "bse_low", "accept", "predicted error 2.00 pp is at most 5 pp; accepted")],
            [(1, "bse_low", "request se_low", f"predicted error 8.00 pp {ABOVE}; requested se_low"),
             (2, "bse_low+se_low", "accept", "predicted error 3.00 pp is at most 5 pp; accepted")],
            [(1, "bse_low", "request se_low", f"predicted error 9.00 pp {ABOVE}; requested se_low"),
             (2, "bse_low+se_low", "request bse_high", f"predicted error 7.00 pp {ABOVE}; requested bse_high"),
             (3, "bse_low+se_low+bse_high", "accept", "predicted error 2.00 pp is at most 5 pp; accepted")],
            [(1, "bse_low", "request se_low", f"predicted error 9.00 pp {ABOVE}; requested se_low"),
             (2, "bse_low+se_low", "abstain", f"predicted error 8.00 pp {ABOVE} and the high-dwell cap of this "
                                              "fold (1 of 4 regions at B25) is used up; abstained")],
        ],
    }
    expected["B50"] = expected["B25"][:3] + [[
        (1, "bse_low", "request se_low", f"predicted error 9.00 pp {ABOVE}; requested se_low"),
        (2, "bse_low+se_low", "request bse_high", f"predicted error 8.00 pp {ABOVE}; requested bse_high"),
        (3, "bse_low+se_low+bse_high", "abstain",
         f"predicted error 7.00 pp {ABOVE} and the arm has no further view; abstained")]]
    expected["B100"] = expected["B50"]
    b1 = f"{ABOVE} and budget level B1 allows no high-dwell view; abstained"
    expected["B1"] = expected["B25"][:2] + [
        [(1, "bse_low", "request se_low", f"predicted error 9.00 pp {ABOVE}; requested se_low"),
         (2, "bse_low+se_low", "abstain", f"predicted error 7.00 pp {b1}")],
        [(1, "bse_low", "request se_low", f"predicted error 9.00 pp {ABOVE}; requested se_low"),
         (2, "bse_low+se_low", "abstain", f"predicted error 8.00 pp {b1}")]]
    b0 = f"{ABOVE} and budget level B0 allows no extra view; abstained"
    expected["B0"] = [expected["B25"][0]] + [[(1, "bse_low", "abstain", f"predicted error {p:.2f} pp {b0}")]
                                             for p in (8, 9, 9)]
    caps = {"B0": 0, "B1": 0, "B25": 1, "B50": 2, "B100": 4}
    for level, rows in expected.items():
        out = policy.run_fold(regions, sources, models, ARM, level, {})
        assert [steps_of(o) for o in out] == rows, level
        assert [o["accepted"] for o in out] == [rows_i[-1][2] == "accept" for rows_i in rows]
        assert all(o["high_cap"] == caps[level] for o in out)
        for i, o in enumerate(out):  # cost so far at every step, both conventions, by hand
            low, high = costs_by_hand(i)
            for s in o["steps"]:
                k = s["step"]
                assert s["cost_charged"] == pytest.approx(low * min(k, 2) + high * (k == 3), rel=1e-12)
                assert s["cost_se_free"] == pytest.approx(low + high * (k == 3), rel=1e-12)
                assert s["assessment"].predicted_error_pp == pytest.approx(
                    [(2, 9, 9), (8, 3, 6), (9, 7, 2), (9, 8, 7)][i][k - 1], abs=1e-9)
            assert o["views"] == ARM[:o["stage"]]
    # the fold cap goes to the first region in processing order that reaches the high stage
    flipped = policy.run_fold([regions[3], regions[2], regions[0], regions[1]], sources, models, ARM, "B25", {})
    assert steps_of(flipped[0])[-1][2:] == ("abstain", f"predicted error 7.00 pp {ABOVE} and the arm has no "
                                                       "further view; abstained")
    assert steps_of(flipped[1])[-1][2:] == ("abstain", f"predicted error 7.00 pp {ABOVE} and the high-dwell cap "
                                                       "of this fold (1 of 4 regions at B25) is used up; abstained")
    assert [o["roi"] for o in flipped] == ["r3", "r2", "r0", "r1"] and [o["position"] for o in flipped] == [1, 2, 3, 4]


def test_sequential_rule_hand_cases():
    check_rule_cases()


def test_budget_caps_and_high_views():
    assert [policy.high_cap(level, 4) for level in LEVELS] == [0, 0, 1, 2, 4]
    assert [policy.high_cap(level, 3) for level in LEVELS] == [0, 0, 0, 1, 3]
    assert policy.is_high("bse_high") and policy.is_high("se_high") and not policy.is_high("se_low")
    b = policy.FoldBudget("B50", 4)
    assert b.refusal("se_low") is None and b.refusal("bse_high") is None
    b.charge("se_low")
    b.charge("bse_high")
    b.charge("bse_high")
    assert b.used == 2 and "used up" in b.refusal("bse_high") and b.refusal("se_low") is None
    with pytest.raises(ValueError):
        policy.FoldBudget("B75", 4)


# ------------------------------------------------------------------- access


def test_unrequested_views_are_unreachable():
    regions, sources, models = mini_fold([(9, 9, 9)] * 4)
    src = sources["r0"]
    acq = policy.Acquisition(regions[0], src)
    acq.request("bse_low")
    assert src.loads == ["bse_low"] and acq.views == ("bse_low",)
    acq.map("bse_low")
    acq.entry("bse_low")
    for call in (lambda: acq.map("se_low"), lambda: acq.entry("se_low"), lambda: acq.map("bse_high"),
                 lambda: policy.assess(acq, models, ("bse_low", "se_low"), {})):
        with pytest.raises(LeakageError):
            call()
    assert src.loads == ["bse_low"]  # nothing else was even loaded
    assert not hasattr(acq, "dataset") and not any("label" in k.lower() for k in vars(acq))
    # the rule: only the views it requested were loaded, in the arm's order
    out = policy.run_fold(regions, sources, models, ARM, "B0", {})
    assert all(sources[f"r{i}"].loads[-1] == "bse_low" for i in range(4)) and out[1]["views"] == ("bse_low",)
    # a disk source refuses another region
    world_like = policy.RegionSource(Path("."), {"roi": "x", "crop_yxhw": [0, 0, 4, 4]}, {})
    with pytest.raises(LeakageError):
        world_like.load("y", "bse_low")


def test_label_guard(world):
    ds = Dataset(world["data"])
    folds = [(f"outer_{h}", h, train, test) for h, train, test in ds.folds()]
    labels = policy.Labels(ds, folds)
    lab = ds.label("synthetic_0_1")
    assert labels.training("outer_synthetic_1", "synthetic_0_1") == float(lab.mean())
    for call in (lambda: labels.training("outer_synthetic_0", "synthetic_0_1"),  # its own held-out region
                 lambda: labels.training("outer_synthetic_0", "nope"),
                 lambda: labels.held_out("synthetic_0_1"),  # before decision_log.csv exists
                 lambda: labels.open_held_out(world["root"] / "missing.csv")):
        with pytest.raises(LeakageError):
            call()
    log = world["root"] / "fake_log.csv"
    log.write_text("x\n")
    labels.open_held_out(log)
    assert labels.held_out("synthetic_0_1") == float(lab.mean())
    with pytest.raises(LeakageError):
        labels.open_held_out(log)  # only once
    assert [x[:2] for x in labels.log] == [("decide", "training"), ("score", "held_out")]


# -------------------------------------------------------------------- costs


def check_costs():
    regions, sources, _ = mini_fold([(9, 9, 9)] * 4)
    for i, region in enumerate(regions):
        low, high = costs_by_hand(i)
        for views, charged, se_free in (
                (("bse_low",), low, low), (("bse_low", "se_low"), 2 * low, low),
                (("bse_low", "bse_high"), low + high, low + high), (ARM, 2 * low + high, low + high),
                (("bse_low", "se_low", "bse_high", "se_high"), 2 * low + 2 * high, low + high),
                (("se_low",), low, low), (("bse_high", "se_high"), 2 * high, high)):
            acq = policy.Acquisition(region, sources[region["roi"]])
            for v in views:
                acq.request(v)
            acq.request(views[0])  # a repeated request is not charged again
            got = acq.costs()
            assert got[0] == pytest.approx(charged, rel=1e-12) and got[1] == pytest.approx(se_free, rel=1e-12), \
                (region["roi"], views, got)
            assert got[0] == acq.replay.cost
    assert costs_by_hand(0)[0] != costs_by_hand(1)[0]  # low dwell differs between regions of the fold


def test_costs_both_conventions():
    check_costs()


# --------------------------------------------------------- equal-cost random


def brute_equal_cost(errors, costs, budget):
    out = []
    for a in itertools.product(*(range(1, len(c) + 1) for c in costs)):
        total = sum(costs[i][k - 1] for i, k in enumerate(a))
        if abs(total - budget) <= 1e-6 + 1e-12 * abs(budget):
            out.append(a)
    maes = [np.mean([errors[i][k - 1] for i, k in enumerate(a)]) for a in out]
    return out, maes


def table(errors, costs_c, costs_s, low, ours):
    return {"fold": "f", "errors": errors, "wrong": [[float(e > 5) for e in r] for r in errors],
            "costs": {"charged": costs_c, "se_free": costs_s},
            "costs_low": {"charged": [[c / l for c in r] for r, l in zip(costs_c, low)],
                          "se_free": [[c / l for c in r] for r, l in zip(costs_s, low)]},
            "ours": ours,
            "budget": {"charged": sum(costs_c[i][k - 1] for i, k in enumerate(ours)),
                       "se_free": sum(costs_s[i][k - 1] for i, k in enumerate(ours))}}


def check_equal_cost():
    rng = np.random.default_rng(11)
    lows = [8192.0, 4915.2, 8192.0, 4915.2]  # two low dwells in one fold
    high = 163840.0
    costs_c = [[l, 2 * l, 2 * l + high] for l in lows]
    costs_s = [[l, l, l + high] for l in lows]
    tables = []
    for f, ours in enumerate([(1, 2, 3, 1), (2, 2, 1, 3), (1, 1, 1, 1)]):
        errors = rng.uniform(0, 12, (4, 3)).round(3).tolist()
        t = table(errors, costs_c, costs_s, lows, ours)
        t["fold"] = f"f{f}"
        tables.append(t)
    for conv in ("charged", "se_free"):
        res = policy.equal_cost_random(tables, conv)
        exact_means, mins, maxes = [], [], []
        for t, pf in zip(tables, res["per_fold"]):
            sets, maes = brute_equal_cost(t["errors"], t["costs"][conv], t["budget"][conv])
            assert [tuple(a) for a in pf["assignments"]] == sets == policy.equal_cost_set(t["costs"][conv],
                                                                                          t["budget"][conv])
            assert tuple(t["ours"]) in sets and pf["set_size"] == len(sets)
            ours_mae = np.mean([t["errors"][i][k - 1] for i, k in enumerate(t["ours"])])
            assert pf["mae_all_pp"]["mean"] == pytest.approx(np.mean(maes), abs=1e-12)
            assert pf["mae_all_pp"]["min"] == pytest.approx(min(maes), abs=1e-12)
            assert pf["mae_all_pp"]["max"] == pytest.approx(max(maes), abs=1e-12)
            assert pf["fraction_with_mae_le_ours"] == pytest.approx(np.mean([m <= ours_mae + 1e-12 for m in maes]))
            exact_means.append(np.mean(maes))
            mins.append(min(maes))
            maxes.append(max(maes))
        e = res["exact"]["mae_all_pp"]
        assert (e["mean"], e["min"], e["max"]) == pytest.approx((np.mean(exact_means), np.mean(mins), np.mean(maxes)))
        draws = []
        for s in range(20):  # independent re-draw
            g = np.random.default_rng(s)
            picks = [pf["assignments"][int(g.integers(pf["set_size"]))] for pf in res["per_fold"]]
            draws.append(np.mean([np.mean([t["errors"][i][k - 1] for i, k in enumerate(a)])
                                  for t, a in zip(tables, picks)]))
        assert res["draws"]["macro_mae_all_pp"] == pytest.approx(draws, abs=1e-12)
        assert res["draws"]["seeds"] == list(range(20))
        assert policy.equal_cost_random(tables, conv) == res  # reproducible
        assert res["per_fold"][2]["set_size"] == (1 if conv == "charged" else 16)  # all bse_low: one set / 2^4
    return tables


def test_equal_cost_random_against_brute_force():
    check_equal_cost()


def test_equal_cost_single_element_set():
    t = table([[3.0], [4.0]], [[10.0], [20.0]], [[10.0], [20.0]], [10.0, 20.0], (1, 1))
    res = policy.equal_cost_random([t], "charged")
    assert res["set_sizes"] == [1] and res["draws"]["macro_mae_all_pp"] == [3.5] * 20
    assert res["exact"]["mae_all_pp"] == {"mean": 3.5, "min": 3.5, "max": 3.5}
    assert res["fraction_with_mae_le_ours"] == [1.0]


# --------------------------------------------------------- random abstention


def hand_gated(rows):
    """Two-level accepted MAE and wrong-stop shares, written out by hand."""
    specimens = sorted({r["specimen"] for r in rows})
    mae, ws_all, ws_acc, cov = [], [], [], []
    for s in specimens:
        g = [r for r in rows if r["specimen"] == s]
        acc = [r for r in g if r["accepted"]]
        cov.append(len(acc) / len(g))
        wrong = sum(r["error_pp"] > 5 for r in acc)
        ws_all.append(wrong / len(g))
        if acc:
            mae.append(np.mean([r["error_pp"] for r in acc]))
            ws_acc.append(wrong / len(acc))
    return {"coverage": np.mean(cov), "mae_accepted_pp": np.mean(mae) if mae else None,
            "wrong_stop_fraction_of_all": np.mean(ws_all), "wrong_stop_fraction_of_accepted": np.mean(ws_acc) if ws_acc else None}


def ra_records(errors, accepted):
    return [{"fold": f"f{f}", "specimen": f"S{f}", "roi": f"r{f}{i}", "error_pp": e, "accepted": a, "cost_charged": 1.0}
            for f, (es, accs) in enumerate(zip(errors, accepted)) for i, (e, a) in enumerate(zip(es, accs))]


def brute_abstention(errors, accepted):
    n_abs = [sum(not a for a in accs) for accs in accepted]
    results = []
    for combo in itertools.product(*(itertools.combinations(range(len(es)), a) for es, a in zip(errors, n_abs))):
        acc = [[i not in c for i in range(len(es))] for es, c in zip(errors, combo)]
        results.append(hand_gated(ra_records(errors, acc)))
    return results


def test_random_abstention_against_brute_force():
    errors = [[1.0, 7.0, 3.0, 9.0], [2.0, 6.0, 4.0, 0.5], [8.0, 1.5, 5.5, 2.5]]
    accepted = [[True, False, True, False], [True, True, False, True], [True, True, True, True]]
    res = policy.random_abstention(ra_records(errors, accepted))
    brute = brute_abstention(errors, accepted)
    assert res["n_combinations"] == len(brute) == math.comb(4, 2) * math.comb(4, 1) * 1 == 24
    assert res["abstained_per_fold"] == {"f0": 2, "f1": 1, "f2": 0} and not res["degenerate"]
    ours = hand_gated(ra_records(errors, accepted))
    for k in ("mae_accepted_pp", "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted"):
        values = [b[k] for b in brute]
        assert res[k]["mean"] == pytest.approx(np.mean(values), abs=1e-12)
        assert (res[k]["min"], res[k]["max"]) == pytest.approx((min(values), max(values)), abs=1e-12)
        assert res["ours"][k] == pytest.approx(ours[k], abs=1e-12)
    le = np.mean([b["mae_accepted_pp"] <= ours["mae_accepted_pp"] + 1e-12 for b in brute])
    assert res["fraction_with_mae_le_ours"] == pytest.approx(le)
    for accepted in ([[True] * 4] * 3, [[False] * 4, [True] * 4, [False] * 4]):  # degenerate cases
        res = policy.random_abstention(ra_records(errors, accepted))
        assert res["degenerate"] and res["n_combinations"] == 1
        assert res["mae_accepted_pp"]["mean"] == pytest.approx(hand_gated(ra_records(errors, accepted))["mae_accepted_pp"])
    res = policy.random_abstention(ra_records(errors, [[False] * 4] * 3))
    assert res["degenerate"] and res["ours"]["mae_accepted_pp"] is None and res["fraction_with_mae_le_ours"] is None


# --------------------------------------------------------- order sensitivity


def hand_rule(P, level, high_left):
    """(stage, accepted, uses a high view) of one region for designed predicted errors."""
    k = 1
    while True:
        if P[k - 1] <= 5:
            return k, True
        if k == len(P) or level == "B0":
            return k, False
        if k == 2:  # the next view (bse_high) is high dwell
            if level == "B1" or high_left[0] <= 0:
                return k, False
            high_left[0] -= 1
        k += 1


def test_order_outcomes_against_brute_force():
    bases = [(9, 7, 2), (2, 9, 9), (9, 6, 9), (8, 9, 1)]  # three regions reach the high-dwell stage
    regions, sources, models = mini_fold(bases)
    for level in LEVELS:
        got = policy.order_outcomes(regions, sources, models, ARM, level, {})
        counts = {}
        for order in itertools.permutations(range(4)):
            left = [policy.high_cap(level, 4)]
            res = {i: hand_rule(bases[i], level, left) for i in order}
            sig = tuple(res[i] for i in range(4))
            counts[sig] = counts.get(sig, 0) + 1
        assert got["n_orders"] == 24 and dict(got["outcomes"]) == counts, level
        assert len(counts) == {"B0": 1, "B1": 1, "B25": 3, "B50": 3, "B100": 1}[level]


class FakeRun:
    def __init__(self, folds):
        self.folds = folds


def test_order_sensitivity_metrics_against_brute_force():
    bases = [[(9, 7, 2), (2, 9, 9), (9, 6, 9), (8, 9, 1)], [(9, 9, 3), (9, 9, 4), (1, 9, 9), (9, 9, 9)]]
    rng = np.random.default_rng(2)
    folds, tables, orders = [], [], {}
    for f, bs in enumerate(bases):
        regions, sources, models = mini_fold(bs)
        for r in regions:
            r["roi"], r["specimen"] = f"f{f}{r['roi']}", f"S{f}"
        sources = {f"f{f}{k}": v for k, v in sources.items()}
        for k, s in sources.items():
            s.roi = k
        folds.append((f"f{f}", f"S{f}", [], regions))
        lows = [costs_by_hand(i)[0] for i in range(4)]
        high = costs_by_hand(0)[1]
        t = table(rng.uniform(0, 10, (4, 3)).round(2).tolist(), [[l, 2 * l, 2 * l + high] for l in lows],
                  [[l, l, l + high] for l in lows], lows, (1, 1, 1, 1))
        t["fold"] = f"f{f}"
        tables.append(t)
        orders[f"f{f}"] = policy.order_outcomes(regions, sources, models, ARM, "B25", {})
    res = policy.order_sensitivity(FakeRun(folds), tables, orders)
    assert res["n_combinations"] == 24 * 24 and [pf["n_orders"] for pf in res["per_fold"]] == [24, 24]
    per_order = []  # brute force: every one of the 24 x 24 order pairs, metrics by hand
    for f, bs in enumerate(bases):
        fold_values = []
        for order in itertools.permutations(range(4)):
            left = [1]
            res_f = {i: hand_rule(bs[i], "B25", left) for i in order}
            fold_values.append([(res_f[i][0], res_f[i][1]) for i in range(4)])
        per_order.append(fold_values)
    values = {k: [] for k in policy.HEADLINE}
    for o0, o1 in itertools.product(*per_order):
        rows = []
        for f, outcome in enumerate((o0, o1)):
            t = tables[f]
            for i, (k, acc) in enumerate(outcome):
                rows.append({"specimen": f"S{f}", "error_pp": t["errors"][i][k - 1], "accepted": acc,
                             "cc": t["costs_low"]["charged"][i][k - 1], "cs": t["costs_low"]["se_free"][i][k - 1]})
        g = hand_gated(rows)
        values["coverage"].append(g["coverage"])
        values["mae_accepted_pp"].append(g["mae_accepted_pp"])
        values["wrong_stop_fraction_of_all"].append(g["wrong_stop_fraction_of_all"])
        values["wrong_stop_fraction_of_accepted"].append(g["wrong_stop_fraction_of_accepted"])
        values["mae_all_pp"].append(np.mean([np.mean([r["error_pp"] for r in rows if r["specimen"] == s]) for s in ("S0", "S1")]))
        for key, c in (("cost_charged_low_units", "cc"), ("cost_se_free_low_units", "cs")):
            values[key].append(np.mean([np.mean([r[c] for r in rows if r["specimen"] == s]) for s in ("S0", "S1")]))
    for k in policy.HEADLINE:
        v = values[k]
        m = res["metrics"][k]
        assert (m["mean"], m["min"], m["max"]) == pytest.approx((np.mean(v), min(v), max(v)), abs=1e-12), k
    assert res["metrics"]["coverage"]["min"] < res["metrics"]["coverage"]["max"]  # the cap made order matter


# ------------------------------------------------------------- risk-coverage


def test_risk_coverage_hand_values():
    rc = policy.risk_coverage([3, 1, 7, 5], [2, 4, 1, 6])
    assert rc["order"] == [1, 0, 3, 2]
    assert rc["risk_pp"] == pytest.approx([4, 3, 4, 3.25])
    assert rc["oracle_pp"] == pytest.approx([1, 1.5, 7 / 3, 3.25])
    assert rc["worst_pp"] == pytest.approx([6, 5, 4, 3.25])
    assert rc["random_pp"] == 3.25 and rc["coverage"] == [0.25, 0.5, 0.75, 1.0]
    assert rc["area"] == pytest.approx({"risk": 14.25 / 4, "random": 3.25, "oracle": (1 + 1.5 + 7 / 3 + 3.25) / 4,
                                        "worst": 18.25 / 4})
    assert rc["operating_point"] == {"accepted": 3, "coverage": 0.75, "risk_pp": 4.0}  # 5 pp itself is accepted
    tie = policy.risk_coverage([2, 2, 1], [5, 1, 3])  # ties keep the region order
    assert tie["order"] == [2, 0, 1] and tie["risk_pp"] == pytest.approx([3, 4, 3])
    none = policy.risk_coverage([6, 7], [1, 2])
    assert none["operating_point"] == {"accepted": 0, "coverage": 0.0, "risk_pp": None}


# ------------------------------------------------------------------ metrics


def check_metrics():
    rows = [("A", 1.0, True, 10.0, 5.0), ("A", 7.0, False, 30.0, 10.0), ("A", 6.0, True, 20.0, 10.0),
            ("B", 2.0, False, 10.0, 10.0), ("B", 9.0, True, 40.0, 20.0)]
    records = [{"specimen": s, "roi": f"r{i}", "error_pp": e, "accepted": a, "cost_charged": c, "cost_se_free": f,
                "cost_bse_low": 10.0, "cost_charged_low_units": c / 10, "cost_se_free_low_units": f / 10}
               for i, (s, e, a, c, f) in enumerate(rows)]
    m = policy.policy_metrics(records)
    assert m["coverage"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert m["mae_accepted_pp"] == pytest.approx((3.5 + 9) / 2)
    assert m["mae_all_pp"] == pytest.approx((14 / 3 + 5.5) / 2)
    assert m["wrong_stop_fraction_of_all"] == pytest.approx((1 / 3 + 1 / 2) / 2)
    assert m["wrong_stop_fraction_of_accepted"] == pytest.approx((1 / 2 + 1) / 2)
    assert m["cost_charged"] == pytest.approx((20 + 25) / 2) and m["cost_se_free"] == pytest.approx((25 / 3 + 15) / 2)
    assert m["cost_charged_low_units"] == pytest.approx(2.25) and m["n_accepted"] == 3


def test_metrics_by_hand():
    check_metrics()


# --------------------------------------------------------------- end to end


def load_region(cache, fold, seed, roi):
    d = cache / fold / f"seed{seed}"
    meta = read_json(d / "meta.json")
    return ({v: np.load(d / f"{roi}__{v}.npy") for v in VIEWS},
            {v: meta["entries"][f"{roi}__{v}"] for v in VIEWS})


@pytest.fixture(scope="module")
def hand(world):
    """Every region of every seed, computed independently of ours.fuse, ours.reliability and
    ours.policy: zero-shift pixel means, predicted errors from the meta.json members and the
    hand-built model parameters, costs from the index."""
    ds = Dataset(world["data"])
    train_mean = {f"outer_{h}": np.mean([ds.label(r["roi"]).mean() for r in train]) for h, train, _ in ds.folds()}
    out = {}
    for seed in (0, 1, 2):
        regions = []
        for held, _, test in ds.folds():
            fold = f"outer_{held}"
            gain = GAIN[fold]
            for r in test:
                maps, entries = load_region(world["cache"], fold, seed, r["roi"])
                lab = ds.label(r["roi"])
                ref = lab.sum() / lab.size

                def frac(views):
                    return (np.mean([maps[v].astype(np.float64) for v in views], axis=0) > 0.5).sum() / NPIX

                def std(v):
                    x = np.array(entries[v]["member_fraction_p50"])
                    return np.sqrt(np.mean((x - x.mean()) ** 2))

                P = [max(0.0, ALPHA[k - 1] + 1000 * k * gain * np.mean([std(v) for v in ARM[:k]])) for k in (1, 2, 3)]
                est = [frac(ARM[:k]) for k in (1, 2, 3)]
                regions.append({
                    "fold": fold, "specimen": r["specimen"], "roi": r["roi"], "ref": ref, "P": P, "est": est,
                    "E": [abs(e - ref) * 100 for e in est],
                    "low": r["views"]["bse_low"]["dwell_s"] * 1e6 * NPIX,
                    "se": r["views"]["se_low"]["dwell_s"] * 1e6 * NPIX,
                    "high": r["views"]["bse_high"]["dwell_s"] * 1e6 * NPIX,
                    "controls": {"always_low": est[0], "always_bse_se_low": est[1], "always_all": est[2],
                                 "always_high": frac(("bse_low", "bse_high")),
                                 "always_se_low": (maps["se_low"].astype(np.float64) > 0.5).sum() / NPIX,
                                 "training_mean": train_mean[fold]}})
        out[seed] = regions
    return out


def hand_charged(r, k):
    return r["low"] + (r["se"] if k >= 2 else 0) + (r["high"] if k == 3 else 0)


def hand_se_free(r, k):
    return r["low"] + (r["high"] if k == 3 else 0)


def hand_ours(regions, level):
    out = []
    for fold in dict.fromkeys(r["fold"] for r in regions):
        rs = [r for r in regions if r["fold"] == fold]
        left = [int(CAP_SHARE[level] * len(rs))]
        for r in rs:
            k, acc = hand_rule(r["P"], level, left)
            out.append({**r, "k": k, "accepted": acc, "error_pp": r["E"][k - 1],
                        "cost_charged": hand_charged(r, k), "cost_se_free": hand_se_free(r, k)})
    return out


def two_level(rows, key):
    specimens = sorted({r["specimen"] for r in rows})
    return np.mean([np.mean([r[key] for r in rows if r["specimen"] == s]) for s in specimens])


def hand_metrics(rows):
    g = hand_gated(rows)
    for r in rows:
        r["cl"], r["sl"] = r["cost_charged"] / r["low"], r["cost_se_free"] / r["low"]
    return {**g, "mae_all_pp": two_level(rows, "error_pp"), "cost_charged": two_level(rows, "cost_charged"),
            "cost_se_free": two_level(rows, "cost_se_free"), "cost_charged_low_units": two_level(rows, "cl"),
            "cost_se_free_low_units": two_level(rows, "sl"), "n_accepted": sum(r["accepted"] for r in rows)}


def hand_control_rows(regions, name):
    rows = []
    for r in regions:
        est = r["controls"][name]
        if name in ("always_low", "training_mean"):
            charged = se_free = r["low"]
        elif name in ("always_bse_se_low", "always_se_low"):
            charged, se_free = r["low"] + r["se"], r["low"]
        elif name == "always_high":
            charged = se_free = r["low"] + r["high"]
        else:
            charged, se_free = hand_charged(r, 3), hand_se_free(r, 3)
        rows.append({**r, "accepted": True, "error_pp": abs(est - r["ref"]) * 100, "cost_charged": charged,
                     "cost_se_free": se_free})
    return rows


METRIC_KEYS = ("coverage", "mae_all_pp", "mae_accepted_pp", "wrong_stop_fraction_of_all",
               "wrong_stop_fraction_of_accepted", "cost_charged", "cost_se_free", "cost_charged_low_units",
               "cost_se_free_low_units", "n_accepted")


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and a == pytest.approx(b, rel=1e-9, abs=1e-9))


def test_design_exercises_every_path(world, hand):
    """The fabricated world hits what the hand checks are meant to cover (seed 0)."""
    log = [r for r in read_csv(world["out"] / "decision_log.csv") if r["seed"] == "0"]
    reasons = {r["level"]: " ".join(x["reason"] for x in log if x["level"] == r["level"]) for r in log}
    assert "cap of this fold (1 of 4 regions at B25) is used up" in reasons["B25"]
    assert "no further view" in reasons["B100"] and "B1 allows no high-dwell" in reasons["B1"]
    assert "B0 allows no extra view" in reasons["B0"]
    assert all(r["mode"] == ("single" if r["state"] == "bse_low" else "pixel") for r in log)  # zero-shift fusion
    for r in hand[0]:  # the designed errors came out as designed (to rounding of pixel counts)
        i = int(r["roi"].rsplit("_", 1)[1]) + 4 * int(r["roi"].split("_")[1])
        a, b, s, w, h, h0 = DESIGN[i][1]
        assert r["E"] == pytest.approx([a + b, a + s, h], abs=0.01)
    s = read_json(world["out"] / "summary.json")
    c = s["counts"]["0"]
    assert c["B25"]["wrong_accepts"] >= 1 and c["B25"]["unneeded_requests"] >= 2
    assert c["B50"]["abstained_within_tolerance"] >= 1 and c["B100"]["accepted_at_stage"]["3"] >= 2


def test_cli_metrics_and_counts_match_hand_computation(world, hand):
    s = read_json(world["out"] / "summary.json")
    assert s["seeds_evaluated"] == [0, 1, 2] and s["primary_seed"] == 0 and s["n_regions"] == 12
    assert s["block_b_policies"] == [*policy.CONTROLS, *(f"ours@{x}" for x in LEVELS)]
    results = read_csv(world["out"] / "policy_results.csv")
    for seed in (0, 1, 2):
        regions = hand[seed]
        for level in LEVELS:
            rows = hand_ours(regions, level)
            got = s["per_seed"][str(seed)][f"ours@{level}"]
            want = hand_metrics(rows)
            for k in METRIC_KEYS:
                assert same(got[k], want[k]), (seed, level, k, got[k], want[k])
            c = s["counts"][str(seed)][level]
            stages = {str(k): sum(r["accepted"] and r["k"] == k for r in rows) for k in (1, 2, 3)}
            unneeded = sum(r["E"][k - 1] <= 5 for r in rows for k in range(1, r["k"]))
            assert c == {"n_regions": 12, "accepted_at_stage": stages, "abstained": sum(not r["accepted"] for r in rows),
                         "wrong_accepts": sum(r["accepted"] and r["error_pp"] > 5 for r in rows),
                         "unneeded_requests": unneeded,
                         "abstained_within_tolerance": sum(not r["accepted"] and r["error_pp"] <= 5 for r in rows),
                         "high_dwell_views": sum(r["k"] == 3 for r in rows)}, (seed, level)
            pr = [x for x in results if x["seed"] == str(seed) and x["policy"] == f"ours@{level}"]
            assert [x["roi"] for x in pr] == [r["roi"] for r in rows]
            for x, r in zip(pr, rows):
                assert x["final_state"] == "+".join(ARM[:r["k"]]) and x["views_acquired"] == ";".join(ARM[:r["k"]])
                assert x["accepted"] == str(r["accepted"]) and int(x["stage"]) == r["k"]
                assert float(x["estimate"]) == pytest.approx(r["est"][r["k"] - 1], abs=1e-12)
                assert float(x["predicted_error_pp"]) == pytest.approx(r["P"][r["k"] - 1], abs=1e-9)
                assert float(x["error_pp"]) == pytest.approx(r["error_pp"], abs=1e-9)
                assert float(x["signed_error_pp"]) == pytest.approx((r["est"][r["k"] - 1] - r["ref"]) * 100, abs=1e-9)
        for name in policy.CONTROLS:
            got = s["per_seed"][str(seed)][name]
            want = hand_metrics(hand_control_rows(regions, name))
            for k in METRIC_KEYS:
                assert same(got[k], want[k]), (seed, name, k)
        alone = s["per_seed"][str(seed)]["always_se_low"]["view_alone"]
        assert alone["cost_charged"] == pytest.approx(two_level(regions, "se"))
        assert alone["cost_charged_low_units"] == pytest.approx(1.0) == alone["cost_se_free_low_units"]
    assert s["training_mean_fraction"] == pytest.approx(
        {f: hand[0][[r["fold"] for r in hand[0]].index(f)]["controls"]["training_mean"] for f in GAIN})
    spread = s["over_seeds"]["ours@B1"]["mae_all_pp"]
    assert spread["by_seed"] == {str(x): s["per_seed"][str(x)]["ours@B1"]["mae_all_pp"] for x in (0, 1, 2)}
    assert spread["min"] < spread["max"]  # the seeds differ by design


def test_cli_decision_log_matches_hand_rule(world, hand):
    log = read_csv(world["out"] / "decision_log.csv")
    expected = []
    for seed in (0, 1, 2):
        for level in LEVELS:
            for r in hand_ours(hand[seed], level):
                for k in range(1, r["k"] + 1):
                    last = k == r["k"]
                    decision = ("accept" if r["accepted"] else "abstain") if last else f"request {ARM[k]}"
                    expected.append((str(seed), level, r["fold"], r["roi"], str(k), "+".join(ARM[:k]), decision,
                                     hand_charged(r, k), hand_se_free(r, k), r["P"][k - 1], r["est"][k - 1]))
    assert len(log) == len(expected)
    for row, e in zip(log, expected):
        assert (row["seed"], row["level"], row["fold"], row["roi"], row["step"], row["state"], row["decision"]) == e[:7]
        assert float(row["cost_charged_so_far"]) == pytest.approx(e[7], rel=1e-12)
        assert float(row["cost_se_free_so_far"]) == pytest.approx(e[8], rel=1e-12)
        assert float(row["predicted_error_pp"]) == pytest.approx(e[9], abs=1e-9)
        assert float(row["estimate"]) == pytest.approx(e[10], abs=1e-12)
        assert row["model"] == "tta_spread" and row["model_inputs"] == f"tta_spread={float(row['tta_spread']):.6g}"
        assert row["reason"].startswith(f"predicted error {float(row['predicted_error_pp']):.2f} pp ")
        assert (row["disagree_frac"] == "") == (row["state"] == "bse_low")
    assert set(read_csv(world["out"] / "decision_log.csv")[0]) == set(policy.DECISION_FIELDS)


def hand_tables(regions, level):
    tables = []
    ours = hand_ours(regions, level)
    for fold in dict.fromkeys(r["fold"] for r in regions):
        rs = [r for r in ours if r["fold"] == fold]
        tables.append({"errors": [r["E"] for r in rs],
                       "charged": [[hand_charged(r, k) for k in (1, 2, 3)] for r in rs],
                       "se_free": [[hand_se_free(r, k) for k in (1, 2, 3)] for r in rs],
                       "ours": tuple(r["k"] for r in rs)})
    return tables


def test_cli_random_arm_and_abstention_against_brute_force(world, hand):
    s = read_json(world["out"] / "summary.json")
    for seed in (0, 1, 2):
        for level in LEVELS:
            tables = hand_tables(hand[seed], level)
            for conv in ("charged", "se_free"):
                got = s["equal_cost_random"][str(seed)][level][conv]
                means, mins, maxes = [], [], []
                for t, pf in zip(tables, got["per_fold"]):
                    budget = sum(t[conv][i][k - 1] for i, k in enumerate(t["ours"]))
                    sets, maes = brute_equal_cost(t["errors"], t[conv], budget)
                    assert [tuple(a) for a in pf["assignments"]] == sets and t["ours"] in sets
                    ours_mae = np.mean([t["errors"][i][k - 1] for i, k in enumerate(t["ours"])])
                    assert pf["fraction_with_mae_le_ours"] == pytest.approx(np.mean([m <= ours_mae + 1e-12 for m in maes]))
                    means.append(np.mean(maes))
                    mins.append(min(maes))
                    maxes.append(max(maes))
                e = got["exact"]["mae_all_pp"]
                assert (e["mean"], e["min"], e["max"]) == pytest.approx((np.mean(means), np.mean(mins), np.mean(maxes)))
                if level == "B0":
                    assert got["set_sizes"] == ([1, 1, 1] if conv == "charged" else [16, 16, 16])
            rows = hand_ours(hand[seed], level)
            errors = [[r["error_pp"] for r in rows if r["fold"] == f] for f in GAIN]
            accepted = [[r["accepted"] for r in rows if r["fold"] == f] for f in GAIN]
            brute = brute_abstention(errors, accepted)
            got = s["random_abstention"][str(seed)][level]
            assert got["n_combinations"] == len(brute)
            for k in ("mae_accepted_pp", "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted"):
                assert got[k]["mean"] == pytest.approx(np.mean([b[k] for b in brute]), abs=1e-9)
            assert got["degenerate"] == all(sum(a) in (0, 4) for a in accepted)


def test_cli_order_sensitivity_against_brute_force(world, hand):
    """Per fold, every one of the 24 orders by the hand rule; no fold abstains everything in
    this design, so each macro metric is the mean over folds and its exact mean, min and max
    over all order combinations are the means of the per-fold mean, min and max."""
    s = read_json(world["out"] / "summary.json")
    for seed in (0, 1, 2):
        for level in LEVELS:
            per_fold = {k: [] for k in policy.HEADLINE}
            for fold in GAIN:
                rs = [r for r in hand[seed] if r["fold"] == fold]
                values = {k: [] for k in policy.HEADLINE}
                for order in itertools.permutations(range(4)):
                    left = [int(CAP_SHARE[level] * 4)]
                    out = {i: hand_rule(rs[i]["P"], level, left) for i in order}
                    rows = [{**rs[i], "k": out[i][0], "accepted": out[i][1], "error_pp": rs[i]["E"][out[i][0] - 1]}
                            for i in range(4)]
                    acc = [r for r in rows if r["accepted"]]
                    assert acc
                    values["coverage"].append(len(acc) / 4)
                    values["mae_all_pp"].append(np.mean([r["error_pp"] for r in rows]))
                    values["mae_accepted_pp"].append(np.mean([r["error_pp"] for r in acc]))
                    values["wrong_stop_fraction_of_all"].append(sum(r["error_pp"] > 5 for r in acc) / 4)
                    values["wrong_stop_fraction_of_accepted"].append(sum(r["error_pp"] > 5 for r in acc) / len(acc))
                    values["cost_charged_low_units"].append(np.mean([hand_charged(r, r["k"]) / r["low"] for r in rows]))
                    values["cost_se_free_low_units"].append(np.mean([hand_se_free(r, r["k"]) / r["low"] for r in rows]))
                for k, v in values.items():
                    per_fold[k].append((np.mean(v), min(v), max(v)))
            got = s["order_sensitivity"][str(seed)][level]
            assert got["n_combinations"] == 24 ** 3
            for k in policy.HEADLINE:
                want = tuple(np.mean([x[j] for x in per_fold[k]]) for j in range(3))
                m = got["metrics"][k]
                assert (m["mean"], m["min"], m["max"]) == pytest.approx(want, abs=1e-9), (seed, level, k)


def test_cli_risk_coverage_matches_hand(world, hand):
    s = read_json(world["out"] / "summary.json")
    for seed in (0, 1, 2):
        regions = hand[seed]
        curves = {"+".join(ARM[:k]): ([r["P"][k - 1] for r in regions], [r["E"][k - 1] for r in regions])
                  for k in (1, 2, 3)}
        b100 = hand_ours(regions, "B100")
        curves["ours@B100"] = ([r["P"][r["k"] - 1] for r in b100], [r["error_pp"] for r in b100])
        assert list(s["risk_coverage"][str(seed)]) == list(curves)
        for name, (pred, act) in curves.items():
            got = s["risk_coverage"][str(seed)][name]
            order = sorted(range(12), key=lambda i: pred[i])
            risk = [np.mean([act[i] for i in order[:k]]) for k in range(1, 13)]
            oracle = [np.mean(sorted(act)[:k]) for k in range(1, 13)]
            worst = [np.mean(sorted(act, reverse=True)[:k]) for k in range(1, 13)]
            assert got["risk_pp"] == pytest.approx(risk) and got["oracle_pp"] == pytest.approx(oracle)
            assert got["worst_pp"] == pytest.approx(worst) and got["random_pp"] == pytest.approx(np.mean(act))
            assert got["area"]["risk"] == pytest.approx(np.mean(risk))
            n_ok = sum(p <= 5 for p in pred)
            assert got["operating_point"]["accepted"] == n_ok
            assert same(got["operating_point"]["risk_pp"], risk[n_ok - 1] if n_ok else None)


def test_cli_table_rules_and_block_a(world):
    s = read_json(world["out"] / "summary.json")
    table = (world["out"] / "table3.md").read_text(encoding="utf-8")
    assert table.startswith("# Table 3 (E4)") and "SYNTHETIC DATA" in table
    names = [line.split(" | ")[0][2:] for line in table.splitlines() if line.startswith("| A.") or line.startswith("| B.")]
    a_rows = [f"A. starter {m}: {c}" for m in ("fitted", "otsu")
              for c in ("training_mean", "always_low", "always_high", "random_upgrade", "quality_gate")]
    b_rows = [f"B. {p}" for p in s["block_b_policies"]]
    r_rows = [f"B. equal_cost_random@{x}, {c} cost matched" for x in LEVELS for c in ("charged", "SE free")]
    assert names == a_rows + b_rows + r_rows
    for directory in world["baselines"]:
        doc = read_json(directory / "summary.json")
        method = doc["method"]
        for c in ("always_low", "quality_gate"):
            line = next(x for x in table.splitlines() if x.startswith(f"| A. starter {method}: {c} |"))
            cells = line.split(" | ")
            assert cells[2] == f"{doc['policies'][c]['mae_pp']:.2f}"
            assert cells[4] == f"{doc['policies'][c]['wrong_stop_fraction_of_all']:.2f}"
    v = s["per_seed"]["0"]["ours@B25"]
    line = next(x for x in table.splitlines() if x.startswith("| B. ours@B25 |"))
    assert f"{v['coverage']:.2f} ({v['n_accepted']}/12)" in line and f"{v['mae_all_pp']:.2f}" in line
    assert "view alone" in next(x for x in table.splitlines() if x.startswith("| B. always_se_low |"))
    for phrase in ("Claims about the stop rule come only from block B", "fitted on inner seed 0",
                   "inner errors are probably larger and limits fitted on them are cautious",
                   "cache through Replay", "SE free = an SE view costs nothing", "Budget levels are caps",
                   s["preregistration"]["sha256"], s["risk_models"]["sha256"], "## Order sensitivity",
                   "## Random abstention", "## Spread over outer seeds", "## The rule per fold",
                   "Accepted at stage 3", "Unneeded requests"):
        assert phrase in table, phrase
    for fold, r in s["rules"].items():
        assert len(r["lines"]) == 3 and all(f"- {x}" in table for x in r["lines"])
        g = GAIN[fold]
        assert r["lines"][1] == (f"stage 2, bse_low+se_low: predicted error = max(0, -10 + {2000 * g:.4g} x "
                                 "(tta_spread - 0) / 1) pp; accept if at most 5 pp, otherwise request bse_high if "
                                 "the budget level allows it, else abstain")
    assert s["risk_models"]["sha256"] == __import__("hashlib").sha256(world["risk"].read_bytes()).hexdigest()
    assert s["risk_models"]["inner_seed"] == 0


def test_figures_are_written(world):
    from matplotlib.image import imread

    for name, panels in (("figure2.png", 2), ("figure_risk_coverage.png", 4)):
        path = world["out"] / name
        assert path.stat().st_size > 20_000
        img = imread(path)
        assert img.shape[1] > 1.3 * img.shape[0] and img.std() > 0.01, name


def test_no_torch_import():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import ours.policy; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    done = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "src")], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_defaults():
    a = policy.parse_args([])
    assert a.arm == list(policy.DEFAULT_ARM) == list(ARM) and a.out == "results/e4"
    assert a.risk_models == "results/e3/risk_models.json" and a.prereg == str(policy.PREREG_PATH)
    assert policy.PREREG_PATH == REPO_ROOT / "PREREGISTRATION.md" and policy.TOLERANCE_PP == 5.0
    assert policy.LEVELS == LEVELS and policy.DRAW_SEEDS == tuple(range(20))


# ------------------------------------------------------------ order of work


def test_held_out_labels_change_nothing_in_the_decision_log(world, tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "figure2", lambda s, out: out / "figure2.png")
    monkeypatch.setattr(policy, "figure_risk_coverage", lambda s, out: out / "figure_risk_coverage.png")
    data = tmp_path / "demo"
    shutil.copytree(world["data"], data)
    for i in range(4):
        path = data / "labels" / f"synthetic_1_{i}.npy"
        lab = np.load(path)
        lab[: SIDE // 2] = ~lab[: SIDE // 2]
        np.save(path, lab)
    out = tmp_path / "out"
    e4(world, out, data=data)
    a = [r for r in read_csv(world["out"] / "decision_log.csv") if r["seed"] == "0"]
    b = read_csv(out / "decision_log.csv")
    assert a == b
    ra = [r for r in read_csv(world["out"] / "policy_results.csv") if r["seed"] == "0"]
    rb = read_csv(out / "policy_results.csv")
    held = [i for i, r in enumerate(ra) if r["specimen"] == "synthetic_1"]
    assert all(ra[i]["error_pp"] != rb[i]["error_pp"] for i in held)  # the labels did change the scores
    tm = [i for i, r in enumerate(ra) if r["policy"] == "training_mean" and r["specimen"] != "synthetic_1"]
    assert all(ra[i]["estimate"] != rb[i]["estimate"] for i in tm)  # synthetic_1 trains those folds


def test_labels_are_poisoned_until_the_decision_log_exists(world, tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "figure2", lambda s, out: out / "figure2.png")
    monkeypatch.setattr(policy, "figure_risk_coverage", lambda s, out: out / "figure_risk_coverage.png")
    out = tmp_path / "out"
    state = {"training": None, "open": False, "reads": []}
    real_label, real_training, real_open = Dataset.label, policy.Labels.training, policy.Labels.open_held_out

    def poisoned(self, roi):
        if state["open"]:
            state["reads"].append(("score", roi))
        elif state["training"] is not None:
            held = state["training"].removeprefix("outer_")
            assert roi.rsplit("_", 1)[0] != held
            state["reads"].append(("training", roi))
        else:
            raise AssertionError(f"label {roi} read outside training_mean before the decision log exists")
        return real_label(self, roi)

    def training(self, fold, roi):
        state["training"] = fold
        try:
            return real_training(self, fold, roi)
        finally:
            state["training"] = None

    def open_held_out(self, path):
        assert (out / "decision_log.csv").is_file() and len(read_csv(out / "decision_log.csv")) > 0
        assert all(r["error_pp"] == "" for r in read_csv(out / "policy_results.csv"))
        real_open(self, path)
        state["open"] = True

    monkeypatch.setattr(Dataset, "label", poisoned)
    monkeypatch.setattr(policy.Labels, "training", training)
    monkeypatch.setattr(policy.Labels, "open_held_out", open_held_out)
    assert e4(world, out) == 0
    kinds = [k for k, _ in state["reads"]]
    assert kinds == ["training"] * 24 + ["score"] * 12  # 8 training labels per fold, then the 12 held-out


# ----------------------------------------------------------------- refusals


def test_refusals(world, tmp_path):
    w = world
    with pytest.raises(SystemExit, match="refusing to evaluate"):
        e4(w, tmp_path / "a", prereg=tmp_path / "PREREGISTRATION.md")
    cache = tmp_path / "cache"
    shutil.copytree(w["cache"], cache, ignore=shutil.ignore_patterns("seed1", "seed2"))
    gone = cache / "outer_synthetic_2" / "seed0" / "synthetic_2_1__se_low.npy"
    kept = gone.read_bytes()
    gone.unlink()
    with pytest.raises(SystemExit, match="incomplete cache"):
        e4(w, tmp_path / "b", cache=cache)
    gone.write_bytes(kept)
    meta_path = cache / "outer_synthetic_0" / "seed0" / "meta.json"
    good = meta_path.read_text()
    for corruption, message in (("members", "member_fraction_p50"), ("seed", "seed"), ("leak", "trained on held-out")):
        meta = json.loads(good)
        if corruption == "members":
            meta["entries"]["synthetic_0_2__bse_high"]["member_fraction_p50"] = [0.1] * 7
        elif corruption == "seed":
            meta["seed"] = 4
        else:
            meta["training_rois"].append(meta["predict_rois"][0])
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(SystemExit, match=message):
            e4(w, tmp_path / "c", cache=cache)
    meta_path.write_text(good)
    doc = risk_doc()
    del doc["folds"]["outer_synthetic_1"]
    del doc["folds"]["outer_synthetic_2"]["states"]["bse_low+se_low"]
    bad = tmp_path / "risk.json"
    bad.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="lacks fold outer_synthetic_1; state bse_low\\+se_low of fold outer_synthetic_2"):
        e4(w, tmp_path / "d", risk=bad)
    with pytest.raises(SystemExit, match="not found"):
        e4(w, tmp_path / "d", risk=tmp_path / "none.json")
    doc = risk_doc()
    for f in doc["folds"].values():
        del f["states"]["bse_low+bse_high"]
    bad.write_text(json.dumps(doc))
    assert e4(w, tmp_path / "ok", risk=bad, cache=cache) == 0  # the default arm does not need that state
    with pytest.raises(SystemExit, match="lacks state bse_low\\+bse_high of fold outer_synthetic_0"):
        e4(w, tmp_path / "e", "--arm", "bse_low", "bse_high", risk=bad, cache=cache)
    for arm in (["se_low", "bse_low"], ["bse_low", "bse_low"], ["bse_low", "xyz"]):
        with pytest.raises(SystemExit, match="--arm"):
            e4(w, tmp_path / "f", "--arm", *arm)
    assert not any((tmp_path / x).exists() for x in "abcdef")


# --------------------------------------------------------------- second arm


def test_second_arm_end_to_end(world, hand, tmp_path):
    out = tmp_path / "out"
    assert e4(world, out, "--arm", "bse_low", "bse_high") == 0
    s = read_json(out / "summary.json")
    assert s["arm"] == ["bse_low", "bse_high"] and s["state_names"] == ["bse_low", "bse_low+bse_high"]
    log = read_csv(out / "decision_log.csv")
    assert {r["state"] for r in log} <= {"bse_low", "bse_low+bse_high"}
    assert all("se_low" not in r["decision"] for r in log)
    b1 = [r for r in log if r["level"] == "B1"]
    assert all(r["decision"] in ("accept", "abstain") for r in b1)
    assert any("B1 allows no high-dwell view" in r["reason"] for r in b1)
    per = s["per_seed"]["0"]
    for k in METRIC_KEYS:
        assert same(per["always_all"][k], per["always_high"][k])
    assert all(len(a) == 4 and set(a) <= {1, 2} for pf in s["equal_cost_random"]["0"]["B50"]["charged"]["per_fold"]
               for a in pf["assignments"])
    assert list(s["counts"]["0"]["B25"]["accepted_at_stage"]) == ["1", "2"]
    assert all(len(r["lines"]) == 2 for r in s["rules"].values())
    assert "bse_low -> bse_high" in (out / "table3.md").read_text(encoding="utf-8")
    assert (out / "figure_risk_coverage.png").stat().st_size > 10_000
    # B0 is the same rule whatever the arm: bse_low only
    main = [r for r in read_csv(world["out"] / "decision_log.csv") if r["seed"] == "0" and r["level"] == "B0"]
    assert [(r["roi"], r["decision"]) for r in log if r["level"] == "B0"] == [(r["roi"], r["decision"]) for r in main]


# ------------------------------------------------------------ mutation check


def test_mutations_are_caught(monkeypatch):
    """Break the code five ways in memory; the checks above must fail on each."""
    real_set_cost, real_rows = policy.set_cost, policy.starter_rows
    mutations = {
        "accept above tolerance": (rel, "accepted", lambda p, tolerance_pp=5.0: True, check_rule_cases),
        "ignore the fold cap": (policy, "high_cap", lambda level, n: n if level not in ("B0", "B1") else 0,
                                check_rule_cases),
        "charge SE under SE free": (policy, "set_cost", lambda region, views, se_free=False: real_set_cost(region, views),
                                    check_costs),
        "unequal-cost random arm": (policy, "equal_cost_set",
                                    lambda costs, budget: policy.assignments(len(costs), len(costs[0])), check_equal_cost),
        "abstained scored as accepted": (policy, "starter_rows",
                                         lambda records, accepted=None: real_rows(records, True), check_metrics),
    }
    for name, (module, attr, mutant, check) in mutations.items():
        check()  # passes on the real code
        with monkeypatch.context() as m:
            m.setattr(module, attr, mutant)
            with pytest.raises(AssertionError):
                check()
        check()
