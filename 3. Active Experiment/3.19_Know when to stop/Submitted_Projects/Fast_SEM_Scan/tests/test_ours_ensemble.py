"""CPU checks of ours.ensemble (E8, seed ensemble; post hoc extension, logs/e8_choices_before_run.md) on the
starter's synthetic demo with fabricated member caches (training seeds 0, 1, 2; every outer and inner fold): the
ensemble map, the two seed features and the ensemble tta_spread against hand computations; the builder's cache
(accepted by the existing checks) and its refusals; e3 with the seed features end to end (seed features and the
ensemble tta_spread of every calibration and held-out row re-derived from the member maps, a seed feature chosen,
its predictions re-computed by hand); e4 on both arms (the decision log shows the seed features); E8b (a fixed
model, used even where another candidate scores better, equal to a hand ridge); a one-member ensemble reproducing
ours.evaluate e3 and ours.policy exactly; and that the existing modules are unchanged after the E8 runs (every
replaced attribute restored, ours.evaluate e3 then gives the same output as before)."""

import functools
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")  # ours.fuse needs OpenCV

from reliable_sem.core import Dataset  # noqa: E402
from test_ours_evaluate import (  # noqa: E402  (helpers of the E3 tests: demo data, cache layout, hand ridge)
    build_demo,
    hand_predict,
    hand_ridge,
    read_csv,
    read_json,
    write_fold_cache,
)

from ours import ensemble, evaluate, policy  # noqa: E402
from ours import reliability as rel  # noqa: E402
from ours.common import REPO_ROOT, VIEWS, sha256_file  # noqa: E402

MEMBERS = (0, 1, 2)
CODE = 9012
NUMBERED = ("uncertain_share", "thr_sens", "boundary_len", "sdc", "tta_spread", "disagree_frac", "disagree_pixels")
SEED = ("seed_frac_spread", "seed_pair_dice")
STATES = ("bse_low", "bse_low+se_low", "bse_low+se_low+bse_high", "bse_low+bse_high")
SPECIMENS = ("synthetic_0", "synthetic_1", "synthetic_2")


# --------------------------------------------------------------- fabrication


def member_maps(fold, seed, i, lab):
    """One member's maps of region i of a fold. Shared by the members: the label map (BSE 0.95 / 0.05,
    SE 0.9 / 0.1), swapped pixel pairs (as many background pixels set high as label pixels set low, so
    the fraction is unchanged), and per view uncertain pixels at 0.45 and 0.35 (below 0.5, so they never
    change a mask). Members 0 and 1 also mark a set D of background pixels high, member 2 does not: the
    ensemble value there is 0.65 (BSE) or 0.633 (SE), so every state's error is |D| / N, while the seed
    fractions differ by exactly |D| / N. The seed features therefore track the error; the map features see
    D mixed with the random uncertain pixels, and tta_spread is noise."""
    base = [sum(map(ord, fold)), i]
    rng = np.random.default_rng(base + [1])
    n = lab.size
    bg, fg = rng.permutation(np.flatnonzero(~lab)), rng.permutation(np.flatnonzero(lab))
    nd, nb = round(rng.uniform(0.004, 0.06) * n), round(rng.uniform(0.0, 0.015) * n)
    disagree, swap_in, swap_out, free = bg[:nd], bg[nd:nd + nb], fg[:nb], bg[nd + nb:]
    maps, offsets = {}, {}
    for k, view in enumerate(VIEWS):
        hi, lo = (0.95, 0.05) if view.startswith("bse") else (0.9, 0.1)
        m = np.where(lab, hi, lo)
        m.flat[swap_in] = hi
        m.flat[swap_out] = lo
        if seed != 2:
            m.flat[disagree] = hi
        noise = np.random.default_rng(base + [2, k])
        pixels = noise.permutation(free)
        n1, n2 = round(noise.uniform(0, 0.08) * n), round(noise.uniform(0, 0.08) * n)
        m.flat[pixels[:n1]] = 0.45
        m.flat[pixels[n1:n1 + n2]] = 0.35
        maps[view] = m
        offsets[view] = np.random.default_rng(base + [3, k, seed]).uniform(-0.01, 0.01, 8)
    return maps, offsets


def fabricate_members(data, root):
    for specimen in SPECIMENS:
        for seed in MEMBERS:
            for kind in ("outer", "inner"):
                write_fold_cache(data, root, f"{kind}_{specimen}", seed, make_maps=member_maps)


def snapshot():
    return {key: getattr(*key) for key in ensemble._ORIGINAL}


def plain_e3(w, out):
    return evaluate.main(["e3", "--data", str(w["data"]), "--cache-root", str(w["src"]), "--seeds", "0",
                          "--inner-seed", "0", "--out", str(out), "--prereg", str(w["prereg"]), "--states", *STATES])


def ens_e3(w, ens, out, *extra):
    return ensemble.main(["e3", "--ensemble", str(ens), "--out", str(out), "--data", str(w["data"]),
                          "--prereg", str(w["prereg"]), *extra])


def ens_e4(w, ens, risk, out, *extra):
    return ensemble.main(["e4", "--ensemble", str(ens), "--risk-models", str(risk), "--out", str(out),
                          "--data", str(w["data"]), "--prereg", str(w["prereg"]), *extra])


def build(w, members, out, *extra, src=None):
    return ensemble.main(["build", "--members", *map(str, members), "--source", str(src or w["src"]),
                          "--out", str(out), "--data", str(w["data"]), *extra])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Every run, in this order: plain ours.evaluate e3 on seed 0 (before anything of E8 ran), the
    three-member ensemble with e3 (seed features), e4 on both arms, E8b e3 and e4, the one-member
    ensemble with e3 and e4 and ours.policy on seed 0, then plain ours.evaluate e3 again."""
    root = tmp_path_factory.mktemp("e8")
    data = build_demo(root / "demo")
    w = {"root": root, "data": data, "src": root / "cache", "prereg": root / "prereg.md",
         "ens": root / "ens_s012", "ens0": root / "ens_s0"}
    fabricate_members(data, w["src"])
    w["prereg"].write_text("stand-in for PREREGISTRATION.md\n")
    w["before"] = snapshot()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "e3_figures", lambda *a: [])  # figures of the plain runs are not tested here
        assert plain_e3(w, root / "plain_before") == 0
    assert build(w, MEMBERS, w["ens"]) == 0
    assert ens_e3(w, w["ens"], root / "e3", "--seed-features") == 0
    assert ens_e4(w, w["ens"], root / "e3" / "risk_models.json", root / "e4") == 0
    assert ens_e4(w, w["ens"], root / "e3" / "risk_models.json", root / "e4_bb", "--arm", "bse_low", "bse_high") == 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "e3_figures", lambda *a: [])
        mp.setattr(policy, "figure2", lambda s, out: out / "figure2.png")
        mp.setattr(policy, "figure_risk_coverage", lambda s, out: out / "figure_risk_coverage.png")
        assert ens_e3(w, w["ens"], root / "e3_fixed", "--fixed-model", "seed_frac_spread") == 0
        assert ens_e4(w, w["ens"], root / "e3_fixed" / "risk_models.json", root / "e4_fixed") == 0
        assert build(w, (0,), w["ens0"]) == 0
        assert ens_e3(w, w["ens0"], root / "e3_one") == 0
        assert ens_e4(w, w["ens0"], root / "e3_one" / "risk_models.json", root / "e4_one") == 0
        assert policy.main(["--data", str(data), "--cache-root", str(w["src"]), "--risk-models",
                            str(root / "plain_before" / "risk_models.json"), "--seeds", "0",
                            "--out", str(root / "plain_e4"), "--prereg", str(w["prereg"])]) == 0
    w["after"] = snapshot()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "e3_figures", lambda *a: [])
        assert plain_e3(w, root / "plain_after") == 0
    return w


# ------------------------------------------------------------- hand values


@functools.lru_cache(maxsize=None)
def member_mask(src, fold, seed, roi, view):
    p = np.load(Path(src) / fold / f"seed{seed}" / f"{roi}__{view}.npy")
    return p.astype(np.float64) > 0.5


@functools.lru_cache(maxsize=None)
def member_meta(src, fold, seed):
    return read_json(Path(src) / fold / f"seed{seed}" / "meta.json")


def hand_seed_features(src, fold, roi, state, members=MEMBERS):
    """seed_frac_spread and seed_pair_dice of one region at one state, from the member maps."""
    spreads, dices = [], []
    for v in state.split("+"):
        masks = [member_mask(str(src), fold, s, roi, v) for s in members]
        fr = [m.sum() / m.size for m in masks]
        mu = sum(fr) / len(fr)
        spreads.append(np.sqrt(sum((f - mu) ** 2 for f in fr) / len(fr)))
        pair = []
        for a, b in itertools.combinations(range(len(masks)), 2):
            total = masks[a].sum() + masks[b].sum()
            pair.append(1.0 if total == 0 else 2 * (masks[a] & masks[b]).sum() / total)
        dices.append(np.mean(pair))
    return {"seed_frac_spread": np.mean(spreads), "seed_pair_dice": np.mean(dices)}


def hand_tta(src, fold, roi, state, members=MEMBERS):
    """Mean over the members of (mean over the state's views of the population std of the member's
    own 8 member_fraction_p50 values)."""
    per = []
    for s in members:
        entries = member_meta(str(src), fold, s)["entries"]
        spreads = []
        for v in state.split("+"):
            x = np.array(entries[f"{roi}__{v}"]["member_fraction_p50"])
            spreads.append(np.sqrt(np.mean((x - x.mean()) ** 2)))
        per.append(np.mean(spreads))
    return np.mean(per)


def numbers(row, keys):
    return {k: float(row[k]) for k in keys if row.get(k, "") != ""}


# ------------------------------------------------------------- unit tests


def test_ensemble_map_is_the_float16_mean():
    rng = np.random.default_rng(0)
    maps = [rng.uniform(0, 1, (6, 9)).astype(np.float16) for _ in range(3)]
    got = ensemble.ensemble_map(maps)
    hand = ((maps[0].astype(np.float64) + maps[1].astype(np.float64) + maps[2].astype(np.float64)) / 3)
    assert got.dtype == np.float16 and np.array_equal(got, hand.astype(np.float16))
    assert np.max(np.abs(got.astype(np.float64) - hand)) <= 2 ** -11  # one float16 rounding
    one = ensemble.ensemble_map([maps[1]])
    assert one.dtype == np.float16 and one.tobytes() == maps[1].tobytes()  # one member: the same map, bit for bit
    pixel = [np.array([[x]], np.float16) for x in (0.95, 0.95, 0.05)]
    assert float(ensemble.ensemble_map(pixel)[0, 0]) == pytest.approx(0.65, abs=5e-4)
    with pytest.raises(ValueError):
        ensemble.ensemble_map([maps[0].astype(np.float32)])
    with pytest.raises(ValueError):
        ensemble.ensemble_map([maps[0], maps[1][:3]])


def test_seed_frac_spread_by_hand():
    entries = {"bse_low": {"seed_fraction_p50": [0.1, 0.2, 0.3]}, "se_low": {"seed_fraction_p50": [0.5, 0.5, 0.5]},
               "bse_high": {"seed_fraction_p50": [0.2, 0.3]}}
    low = np.sqrt(0.02 / 3)  # population std of 0.1, 0.2, 0.3 (the sample std would be 0.1)
    assert ensemble.seed_frac_spread(entries, ["bse_low"]) == pytest.approx(low, rel=1e-12)
    assert ensemble.seed_frac_spread(entries, ["bse_low", "se_low"]) == pytest.approx(low / 2, rel=1e-12)
    assert ensemble.seed_frac_spread(entries, ["bse_high"]) == pytest.approx(0.05, rel=1e-12)
    with pytest.raises(ValueError, match="at least 2 members"):
        ensemble.seed_frac_spread({"bse_low": {"seed_fraction_p50": [0.3]}}, ["bse_low"])


def test_seed_pair_dice_by_hand():
    a = np.array([[1, 1, 0, 0]], bool)
    b = np.array([[1, 0, 1, 0]], bool)
    empty = np.zeros((1, 4), bool)
    assert ensemble.dice(a, b) == 0.5  # 2 * 1 / (2 + 2)
    assert ensemble.dice(a, a) == 1.0 and ensemble.dice(a, empty) == 0.0
    assert ensemble.dice(empty, empty) == 1.0  # both empty
    with pytest.raises(ValueError):
        ensemble.dice(a, np.zeros((2, 2), bool))
    entries = {"bse_low": {"seed_pair_dice": [0.5, 0.0, 1.0]}, "bse_high": {"seed_pair_dice": [1.0]}}
    assert ensemble.seed_pair_dice(entries, ["bse_low"]) == pytest.approx(0.5, rel=1e-12)
    assert ensemble.seed_pair_dice(entries, ["bse_low", "bse_high"]) == pytest.approx(0.75, rel=1e-12)
    feats = ensemble.seed_features({**entries, "bse_low": {**entries["bse_low"], "seed_fraction_p50": [0.2, 0.4]}},
                                   ["bse_low"])
    assert feats == {"seed_frac_spread": pytest.approx(0.1, rel=1e-12), "seed_pair_dice": pytest.approx(0.5)}


def test_ensemble_tta_spread_is_the_mean_of_the_member_values():
    rng = np.random.default_rng(3)
    by_seed = {v: [list(rng.uniform(0.2, 0.4, 8)) for _ in range(3)] for v in ("bse_low", "se_low")}
    entries = {v: {"member_fraction_p50_by_seed": x,
                   "member_fraction_p50": list(np.mean(np.array(x), axis=0))} for v, x in by_seed.items()}

    def pop_std(x):
        x = np.array(x)
        return np.sqrt(np.mean((x - x.mean()) ** 2))

    views = ["bse_low", "se_low"]
    hand = np.mean([np.mean([pop_std(by_seed[v][s]) for v in views]) for s in range(3)])
    assert ensemble.ensemble_tta_spread(entries, views) == pytest.approx(hand, rel=1e-12)
    # not the std of the element-wise mean (what the unchanged code would compute from member_fraction_p50)
    assert abs(rel.tta_spread(entries, views) - hand) > 1e-4
    # one member: exactly the existing value
    one = {v: {"member_fraction_p50_by_seed": [x[0]], "member_fraction_p50": x[0]} for v, x in by_seed.items()}
    assert ensemble.ensemble_tta_spread(one, views) == rel.tta_spread(one, views)
    with pytest.raises(ValueError, match="not an ensemble"):
        ensemble.ensemble_tta_spread({v: {"member_fraction_p50": x[0]} for v, x in by_seed.items()}, views)


def test_seed_code_and_members():
    assert [ensemble.seed_code(m) for m in ((0, 1, 2), (2, 0, 1), (0, 1), (0, 2), (1, 2), (0,))] == \
        [9012, 9012, 901, 902, 912, 90]
    for bad in ((), (0, 0), (10,), (-1, 2)):
        with pytest.raises(SystemExit, match="--members"):
            ensemble.check_members(bad)


def rebuilt_columns(features):
    """The column lists as ours.evaluate and ours.policy define them, for a given feature list."""
    cal = ("fold", "held_out_specimen", "state_index", "state", "calibration_specimen", "roi", "inner_model",
           "estimate", "mode", "reference_fraction", "error_pp", "signed_error_pp", *features, *rel.STARTER_FEATURES,
           "starter_threshold_model")
    pred = ("seed", "fold", "held_out_specimen", "state_index", "state", "roi", "estimate", "mode", "mode_rare",
            *features, *rel.STARTER_FEATURES, "chosen_model",
            *(k for m in evaluate.E3_MODELS for k in (evaluate.pred_key(m), evaluate.accept_key(m))),
            *(f"extrapolated_{f}" for f in features))
    decision = ("seed", "level", "fold", "specimen", "roi", "position", "high_cap", "step", "state", "estimate",
                "mode", "model", "model_inputs", *features, "predicted_error_pp", "decision", "reason",
                "cost_charged_so_far", "cost_se_free_so_far")
    return cal, pred, (*pred, *evaluate.E3_TRUTH_FIELDS), decision


def test_scope_replaces_and_restores():
    before = snapshot()
    originals = (evaluate.E3_CAL_FIELDS, evaluate.E3_PREDICTION_FIELDS, evaluate.E3_HELDOUT_FIELDS,
                 policy.DECISION_FIELDS)
    assert rebuilt_columns(NUMBERED) == originals and rel.FEATURES == NUMBERED
    with ensemble.e8_scope():
        assert rel.tta_spread is ensemble.ensemble_tta_spread and rel.FEATURES == NUMBERED
        assert rel.state_features is before[rel, "state_features"] and rel.select_model is before[rel, "select_model"]
    with pytest.raises(RuntimeError, match="inside"):
        with ensemble.e8_scope(True, "seed_frac_spread"):
            assert rel.FEATURES == NUMBERED + SEED == ensemble.E8_FEATURES
            assert (evaluate.E3_CAL_FIELDS, evaluate.E3_PREDICTION_FIELDS, evaluate.E3_HELDOUT_FIELDS,
                    policy.DECISION_FIELDS) == rebuilt_columns(NUMBERED + SEED)
            assert rel.state_features is ensemble.state_features_with_seed
            assert rel.select_model is not before[rel, "select_model"]
            with pytest.raises(RuntimeError, match="nested"):
                with ensemble.e8_scope():
                    pass
            raise RuntimeError("an error inside the scope")
    after = snapshot()
    assert all(after[k] is before[k] for k in before)  # the very same objects
    with pytest.raises(ValueError, match="needs the seed features"):
        with ensemble.e8_scope(False, "seed_frac_spread"):
            pass
    assert all(getattr(*k) is before[k] for k in before)


# ------------------------------------------------------------------ build


def test_build_writes_a_cache_the_existing_checks_accept(world):
    ens, src = world["ens"], world["src"]
    doc = read_json(ens / "ensemble.json")
    assert doc["members"] == [0, 1, 2] and doc["seed_code"] == CODE and doc["note"] == ensemble.NOTE
    ds = Dataset(world["data"])
    index_sha = sha256_file(world["data"] / "index.json")
    specs = ensemble.fold_specs(ds)
    assert [s.fold for s in specs] == [f"outer_{s}" for s in SPECIMENS] + [f"inner_{s}" for s in SPECIMENS]
    for spec in specs:
        d = ens / spec.fold / f"seed{CODE}"
        meta = evaluate.check_meta(d / "meta.json", spec.fold, CODE, spec.train_regions, spec.predict_regions,
                                   index_sha)
        evaluate.check_e3_entries(meta, d, spec.predict_rois, VIEWS)
        assert doc["meta_sha256"][spec.fold] == sha256_file(d / "meta.json")
        e = meta["ensemble"]
        assert e["members"] == [0, 1, 2] and e["seed_code"] == CODE and e["note"] == ensemble.NOTE
        assert [m["meta_sha256"] for m in e["member_caches"]] == \
            [sha256_file(src / spec.fold / f"seed{s}" / "meta.json") for s in MEMBERS]
        assert meta["checkpoint_sha256"] == ["0" * 64] * 3
        for region in spec.predict_regions:
            roi = region["roi"]
            for view in VIEWS:
                entry = meta["entries"][f"{roi}__{view}"]
                members = [np.load(src / spec.fold / f"seed{s}" / f"{roi}__{view}.npy") for s in MEMBERS]
                stored = np.load(d / f"{roi}__{view}.npy")
                hand = sum(m.astype(np.float64) for m in members) / 3
                assert stored.dtype == np.float16 and np.array_equal(stored, hand.astype(np.float16))
                evaluate.load_checked_map(d, region, view, meta["entries"], 0.5)
                masks = [m.astype(np.float64) > 0.5 for m in members]
                assert entry["seed_fraction_p50"] == [m.mean() for m in masks]
                assert entry["seed_pairs"] == [[0, 1], [0, 2], [1, 2]]
                for (a, b), value in zip(itertools.combinations(range(3), 2), entry["seed_pair_dice"]):
                    assert value == pytest.approx(2 * (masks[a] & masks[b]).sum() / (masks[a].sum() + masks[b].sum()),
                                                  rel=1e-15)
                by_seed = [member_meta(str(src), spec.fold, s)["entries"][f"{roi}__{view}"]["member_fraction_p50"]
                           for s in MEMBERS]
                assert entry["member_fraction_p50_by_seed"] == by_seed
                assert entry["member_fraction_p50"] == pytest.approx(list(np.mean(by_seed, axis=0)), rel=1e-15)
                for t in (40, 50, 60):
                    assert entry[f"fraction_p{t}"] == (stored.astype(np.float64) > t / 100).mean()
                assert entry["member_map_sha256"] == [sha256_file(src / spec.fold / f"seed{s}" / f"{roi}__{view}.npy")
                                                      for s in MEMBERS]
    # the planted design: members 0 and 1 agree, member 2 misses D, so pair (0, 1) has Dice 1
    entry = read_json(ens / "outer_synthetic_1" / f"seed{CODE}" / "meta.json")["entries"]["synthetic_1_2__bse_low"]
    assert entry["seed_pair_dice"][0] == 1.0 and entry["seed_pair_dice"][1] < 1
    assert entry["seed_fraction_p50"][0] == entry["seed_fraction_p50"][1] > entry["seed_fraction_p50"][2]


def test_build_refuses_missing_or_incomplete_members(world, tmp_path, capsys):
    src = tmp_path / "cache"
    shutil.copytree(world["src"], src)
    assert build(world, MEMBERS, tmp_path / "x", "--check-only", src=src) == 0
    assert "member caches complete" in capsys.readouterr().out and not (tmp_path / "x").exists()
    (src / "inner_synthetic_1" / "seed2" / "meta.json").unlink()
    (src / "outer_synthetic_0" / "seed1" / "synthetic_0_2__se_low.npy").unlink()
    shutil.rmtree(src / "outer_synthetic_2" / "seed2")
    for extra in ((), ("--check-only",)):
        with pytest.raises(SystemExit) as err:
            build(world, MEMBERS, tmp_path / "a", *extra, src=src)
        msg = str(err.value)
        assert "nothing written" in msg and "member seed 2, inner_synthetic_1" in msg and "meta.json missing" in msg
        assert "member seed 1, outer_synthetic_0: 1 of 16 maps missing" in msg and "synthetic_0_2__se_low.npy" in msg
        assert "member seed 2, outer_synthetic_2" in msg and "does not exist" in msg
        assert not (tmp_path / "a").exists()
    with pytest.raises(SystemExit, match="member seed 3, outer_synthetic_0"):
        build(world, (0, 3), tmp_path / "b")
    used = tmp_path / "used"
    used.mkdir()
    (used / "old.txt").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        build(world, MEMBERS, used)
    # a map that disagrees with its meta.json is found when it is read: no ensemble.json, so it is unusable
    src2 = tmp_path / "cache2"
    shutil.copytree(world["src"], src2)
    meta_path = src2 / "inner_synthetic_0" / "seed1" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["entries"]["synthetic_2_1__bse_high"]["fraction_p50"] += 0.01
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="map and meta.json disagree"):
        build(world, MEMBERS, tmp_path / "c", src=src2)
    assert not (tmp_path / "c" / "ensemble.json").exists()
    with pytest.raises(SystemExit, match="not a complete ensemble cache"):
        ensemble.load_ensemble(tmp_path / "c", world["data"])


# --------------------------------------------------------------------- E3


def test_e3_with_seed_features(world):
    out, src = world["root"] / "e3", world["src"]
    for name in (*evaluate.PRE_SCORE_FILES, "heldout.csv", "summary.json", "table_e3.md", "figure3.png"):
        assert (out / name).is_file(), name
    doc = read_json(out / "risk_models.json")
    assert doc["features"] == list(NUMBERED + SEED) and doc["inner_seed"] == CODE
    cal = read_csv(out / "calibration.csv")
    assert list(cal[0]) == list(rebuilt_columns(NUMBERED + SEED)[0]) and len(cal) == 3 * 4 * 8
    for row in cal:  # seed features and the ensemble tta_spread from the inner member maps
        hand = hand_seed_features(src, row["inner_model"], row["roi"], row["state"])
        for f in SEED:
            assert float(row[f]) == pytest.approx(hand[f], rel=1e-12, abs=1e-15), (row["fold"], row["roi"], f)
        assert float(row["tta_spread"]) == pytest.approx(hand_tta(src, row["inner_model"], row["roi"], row["state"]),
                                                         rel=1e-12)
        # the planted error equals the seed disagreement: |D| / N = 3 / sqrt(2) x the seed spread
        assert float(row["error_pp"]) == pytest.approx(100 * 3 / np.sqrt(2) * hand["seed_frac_spread"], rel=1e-9)
    s = read_json(out / "summary.json")
    with_seed = 0
    for fold, f in doc["folds"].items():
        for name in STATES:
            st = f["states"][name]
            available = [x for x in NUMBERED + SEED if rel.has_disagreement(name.split("+")) or
                         x not in ("disagree_frac", "disagree_pixels")]
            assert st["available_features"] == available
            cands = [tuple(c["features"]) for c in st["candidates"]]
            assert cands == [(x,) for x in available] + list(itertools.combinations(available, 2))
            assert ("seed_frac_spread",) in cands and ("seed_frac_spread", "seed_pair_dice") == cands[-1]
            assert s["choices"][fold][name]["n_selectable"] == (29 if len(available) == 7 else 45)
            with_seed += bool(set(st["chosen"]["model"]["features"]) & set(SEED))
    assert with_seed >= 1  # the planted signal is found through a seed feature
    held = read_csv(out / "heldout.csv")
    assert len(held) == 12 * 4 and {r["seed"] for r in held} == {str(CODE)}
    assert list(held[0]) == list(rebuilt_columns(NUMBERED + SEED)[2])
    applied = 0
    for row in held:
        hand = hand_seed_features(src, row["fold"], row["roi"], row["state"])
        for f in SEED:
            assert float(row[f]) == pytest.approx(hand[f], rel=1e-12, abs=1e-15)
        assert float(row["tta_spread"]) == pytest.approx(hand_tta(src, row["fold"], row["roi"], row["state"]),
                                                         rel=1e-12)
        st = doc["folds"][row["fold"]]["states"][row["state"]]
        model = st["chosen"]["model"]
        values = {**numbers(row, NUMBERED + rel.STARTER_FEATURES), **hand}
        assert float(row["predicted_error_chosen_pp"]) == pytest.approx(hand_predict(model, values), rel=1e-9, abs=1e-9)
        assert row["chosen_model"] == model["name"]
        for f in SEED:
            if f in model["features"]:
                lo, hi = st["calibration_range"][f]
                assert (row[f"extrapolated_{f}"] == "True") == (not lo <= hand[f] <= hi)
                applied += 1
            else:
                assert row[f"extrapolated_{f}"] == ""
    assert applied >= 4
    e8 = s["e8"]
    assert list(s)[0] == "e8" and e8["note"] == ensemble.NOTE == "post hoc extension, see logs/e8_choices_before_run.md"
    assert e8["members"] == [0, 1, 2] and e8["seed_code"] == CODE and e8["seed_features"] is True
    assert e8["selection"]["mode"] == "E3 rule" and e8["features"] == list(NUMBERED + SEED)
    here = REPO_ROOT / "src" / "ours"
    assert e8["code_sha256"] == {n: sha256_file(here / n) for n in ensemble.MODULES_USED}
    assert s["code_sha256"]["ensemble.py"] == sha256_file(here / "ensemble.py")
    assert s["seeds_evaluated"] == [CODE] and s["inner_seed"] == CODE and s["experiment"] == "E3"
    assert s["pre_score_sha256"] == {n: sha256_file(out / n) for n in evaluate.PRE_SCORE_FILES}
    table = (out / "table_e3.md").read_text(encoding="utf-8").splitlines()
    assert table[0].startswith("# E3") and ensemble.NOTE in table[2] and "Seed 9012" in table[2]


# --------------------------------------------------------------------- E4


def test_e4_both_arms_show_the_seed_features(world):
    src = world["src"]
    doc = read_json(world["root"] / "e3" / "risk_models.json")
    used = 0
    for name, arm in (("e4", policy.DEFAULT_ARM), ("e4_bb", ("bse_low", "bse_high"))):
        out = world["root"] / name
        for f in ("decision_log.csv", "policy_results.csv", "summary.json", "table3.md", "figure2.png",
                  "figure_risk_coverage.png"):
            assert (out / f).is_file(), (name, f)
        s = read_json(out / "summary.json")
        assert s["arm"] == list(arm) and s["seeds_evaluated"] == [CODE] and s["risk_models"]["inner_seed"] == CODE
        assert s["e8"]["members"] == [0, 1, 2] and s["e8"]["note"] == ensemble.NOTE and s["e8"]["seed_features"]
        assert s["e8"]["risk_models"]["sha256"] == sha256_file(world["root"] / "e3" / "risk_models.json")
        assert ensemble.NOTE in (out / "table3.md").read_text(encoding="utf-8")
        log = read_csv(out / "decision_log.csv")
        assert list(log[0]) == list(rebuilt_columns(NUMBERED + SEED)[3])
        assert {r["state"] for r in log} <= {"+".join(arm[:k]) for k in range(1, len(arm) + 1)}
        for row in log:
            hand = hand_seed_features(src, row["fold"], row["roi"], row["state"])
            for f in SEED:
                assert float(row[f]) == pytest.approx(hand[f], rel=1e-12, abs=1e-15)
            model = doc["folds"][row["fold"]]["states"][row["state"]]["chosen"]["model"]
            assert row["model"] == model["name"]
            values = {**numbers(row, NUMBERED), **hand}
            assert float(row["predicted_error_pp"]) == pytest.approx(hand_predict(model, values), rel=1e-9, abs=1e-9)
            inputs = dict(x.split("=") for x in row["model_inputs"].split("; ")) if not model["constant"] else {}
            assert list(inputs) == model["features"]
            for f in set(SEED) & set(inputs):
                assert float(inputs[f]) == pytest.approx(hand[f], rel=1e-5)
                used += 1
        results = read_csv(out / "policy_results.csv")
        assert {r["seed"] for r in results} == {str(CODE)} and len(results) == 12 * (5 + len(policy.CONTROLS))
    assert used > 0


def test_e8b_fixed_model(world):
    out, src = world["root"] / "e3_fixed", world["src"]
    doc = read_json(out / "risk_models.json")
    cal = read_csv(out / "calibration.csv")
    s = read_json(out / "summary.json")
    assert s["e8"]["selection"] == {**s["e8"]["selection"], "mode": "fixed", "feature": "seed_frac_spread"}
    assert s["e8"]["variant"].startswith("E8b") and doc["features"] == list(NUMBERED + SEED)
    better_elsewhere = 0
    for fold, f in doc["folds"].items():
        for name in STATES:
            st = f["states"][name]
            c = st["chosen"]
            assert c["model"]["features"] == ["seed_frac_spread"] and not c["fallback_used"]
            assert c["reason"].startswith("fixed model seed_frac_spread (E8b)")
            assert s["choices"][fold][name]["model"] == "seed_frac_spread"
            scores = {tuple(x["features"]): x["loo_score_pp"] for x in st["candidates"]}
            assert c["loo_score_pp"] == scores[("seed_frac_spread",)]
            better_elsewhere += min(scores.values()) < c["loo_score_pp"] - 1e-9
            rows = [r for r in cal if r["fold"] == fold and r["state"] == name]
            x = np.array([[float(r["seed_frac_spread"])] for r in rows])
            y = np.array([float(r["error_pp"]) for r in rows])
            center, scale, beta = hand_ridge(x, y)  # the hand ridge of the E3 tests
            assert c["model"]["coefficients"] == pytest.approx(list(beta), rel=1e-8, abs=1e-9)
            assert c["model"]["center"] == pytest.approx(list(center), rel=1e-12)
            assert c["model"]["scale"] == pytest.approx(list(scale), rel=1e-12)
            for r in (r for r in read_csv(out / "heldout.csv") if r["fold"] == fold and r["state"] == name):
                v = hand_seed_features(src, fold, r["roi"], name)["seed_frac_spread"]
                pred = max(0.0, float(np.r_[1.0, (v - center) / scale] @ beta))
                assert float(r["predicted_error_chosen_pp"]) == pytest.approx(pred, rel=1e-9, abs=1e-9)
                assert r["chosen_model"] == "seed_frac_spread"
    assert better_elsewhere >= 1  # the fixed model is kept although another candidate scores better
    table = (out / "table_e3.md").read_text(encoding="utf-8")
    assert "E8b: selection switched off" in table
    log = read_csv(world["root"] / "e4_fixed" / "decision_log.csv")
    assert log and {r["model"] for r in log} == {"seed_frac_spread"}
    assert all(r["model_inputs"].startswith("seed_frac_spread=") for r in log)
    e4 = read_json(world["root"] / "e4_fixed" / "summary.json")["e8"]
    assert e4["variant"] == "E8b (fixed model seed_frac_spread)" and e4["selection"]["fixed_model"] == "seed_frac_spread"


# -------------------------------------------------------- one-member regression


def without_seed(rows):
    return [{k: v for k, v in r.items() if k != "seed"} for r in rows]


def test_one_member_ensemble_reproduces_the_existing_code(world):
    """A one-member ensemble of seed 0 (seed code 90), no seed features: the same calibration table,
    risk models, held-out rows, decisions and policy results as ours.evaluate e3 and ours.policy on
    seed 0; only the seed label differs."""
    root, src = world["root"], world["src"]
    for fold in [f"{k}_{s}" for k in ("outer", "inner") for s in SPECIMENS]:
        meta = read_json(world["ens0"] / fold / "seed90" / "meta.json")
        member = member_meta(str(src), fold, 0)
        for key, entry in meta["entries"].items():
            assert np.load(world["ens0"] / fold / "seed90" / f"{key}.npy").tobytes() == \
                np.load(src / fold / "seed0" / f"{key}.npy").tobytes()
            for k in ("member_fraction_p50", "fraction_p40", "fraction_p50", "fraction_p60"):
                assert entry[k] == member["entries"][key][k], (fold, key, k)
            assert entry["member_fraction_p50_by_seed"] == [member["entries"][key]["member_fraction_p50"]]
    one, plain = root / "e3_one", root / "plain_before"
    assert read_csv(one / "calibration.csv") == read_csv(plain / "calibration.csv")
    for name in ("heldout_predictions.csv", "heldout.csv"):
        a, b = read_csv(one / name), read_csv(plain / name)
        assert {r["seed"] for r in a} == {"90"} and {r["seed"] for r in b} == {"0"}
        assert without_seed(a) == without_seed(b)
    a, b = read_json(one / "risk_models.json"), read_json(plain / "risk_models.json")
    assert a["folds"] == b["folds"] and a["features"] == b["features"] == list(NUMBERED)
    assert (a["inner_seed"], b["inner_seed"]) == (90, 0)
    assert read_json(one / "summary.json")["e8"]["seed_features"] is False
    for name in ("policy_results.csv", "decision_log.csv"):
        a, b = read_csv(root / "e4_one" / name), read_csv(root / "plain_e4" / name)
        assert {r["seed"] for r in a} == {"90"} and without_seed(a) == without_seed(b)


# ---------------------------------------------- existing modules unchanged


def test_existing_modules_unchanged_after_the_e8_runs(world):
    before, after = world["before"], world["after"]
    assert all(after[k] is before[k] for k in before)  # every replaced attribute restored
    assert rel.FEATURES == NUMBERED
    assert not set(SEED) & (set(evaluate.E3_HELDOUT_FIELDS) | set(policy.DECISION_FIELDS))
    assert rebuilt_columns(NUMBERED) == (evaluate.E3_CAL_FIELDS, evaluate.E3_PREDICTION_FIELDS,
                                         evaluate.E3_HELDOUT_FIELDS, policy.DECISION_FIELDS)
    a, b = world["root"] / "plain_before", world["root"] / "plain_after"
    for name in ("calibration.csv", "risk_models.json", "heldout_predictions.csv", "heldout.csv", "table_e3.md"):
        if name == "table_e3.md":  # the table ends with the run time
            assert (a / name).read_text().splitlines()[:-1] == (b / name).read_text().splitlines()[:-1]
        else:
            assert (a / name).read_bytes() == (b / name).read_bytes(), name
    sa, sb = read_json(a / "summary.json"), read_json(b / "summary.json")
    assert {k: v for k, v in sa.items() if k != "run_time"} == {k: v for k, v in sb.items() if k != "run_time"}
    assert "e8" not in sb


# ---------------------------------------------------------------- refusals


def test_refusals(world, tmp_path):
    w = world
    with pytest.raises(SystemExit, match="at least two members"):
        ens_e3(w, w["ens0"], tmp_path / "a", "--seed-features")
    with pytest.raises(SystemExit, match="at least two members"):
        ens_e3(w, w["ens0"], tmp_path / "a", "--fixed-model", "seed_frac_spread")
    with pytest.raises(SystemExit, match="not empty"):
        ens_e3(w, w["ens"], w["root"] / "e3", "--seed-features")
    with pytest.raises(SystemExit, match="not empty"):
        ens_e4(w, w["ens"], w["root"] / "e3" / "risk_models.json", w["root"] / "e4")
    with pytest.raises(SystemExit, match="not a complete ensemble cache"):
        ens_e3(w, w["src"], tmp_path / "b")
    with pytest.raises(SystemExit, match="inner"):  # risk models of another ensemble
        ens_e4(w, w["ens"], w["root"] / "e3_one" / "risk_models.json", tmp_path / "c")
    with pytest.raises(SystemExit, match="inner"):  # risk models of the plain single-seed run
        ens_e4(w, w["ens"], w["root"] / "plain_before" / "risk_models.json", tmp_path / "c")
    copy = tmp_path / "ens"
    shutil.copytree(w["ens"], copy)
    meta_path = copy / "inner_synthetic_2" / f"seed{CODE}" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["entries"]["synthetic_0_0__bse_low"]["seed_pair_dice"] = [1.0]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="differs from the one written by the build"):
        ensemble.load_ensemble(copy, w["data"])
    assert not any((tmp_path / x).exists() for x in "abc")


def test_ensemble_does_not_import_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import ours.ensemble; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    done = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "src")], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_cli_defaults():
    a = ensemble.parse_args(["e3", "--ensemble", "x", "--out", "y"])
    assert a.states == list(STATES) and not a.seed_features and a.fixed_model is None
    assert a.prereg == str(evaluate.PREREG_PATH) and a.data == "data/processed"
    b = ensemble.parse_args(["e4", "--ensemble", "x", "--risk-models", "r", "--out", "y"])
    assert b.arm == list(policy.DEFAULT_ARM) and b.baseline_dirs == []
    c = ensemble.parse_args(["build", "--members", "0", "1", "2", "--out", "z"])
    assert c.source == "cache/probs" and c.members == [0, 1, 2] and not c.check_only
