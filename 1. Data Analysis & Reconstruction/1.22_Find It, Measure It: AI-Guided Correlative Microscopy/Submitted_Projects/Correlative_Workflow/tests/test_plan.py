import itertools
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

import case_planner as case  # studies/ (Task 2): the world, the scoring loop, and the constants of case a
from find_it_measure_it.config import load_config
from find_it_measure_it.pipeline import STAGES, Context, load_stage
from find_it_measure_it.core import Channel, Scene
from find_it_measure_it.plan import (
    AFM_REPOSITION_S,
    SE_IMAGE_S,
    candidate_blocks,
    cost_s,
    plan_stage,
    heuristic_plan,
    replacement_frames,
)

EDS_S = case.MAX_EDS * case.C_EDS  # EDS of one block in case a: 9 units of 0.5 s


def test_costs_of_section_7_10():
    c = {"eds_pixel": 0.5, "afm_line": 2.0, "fire_line": 4.0}
    assert cost_s("eds_map", c, pixels=90 * 90) == 4050.0  # 67.5 min
    assert cost_s("afm_frame", c, lines=500) == 1000.0 + AFM_REPOSITION_S  # 16.7 min plus the assumed repositioning
    # the 28-line, 1.35 µm window in a 24.01 µm frame, with the tip at frame speed
    assert cost_s("afm_window", c, lines=28, width_um=1.35, frame_width_um=24.01, reposition_s=0.0) == pytest.approx(
        28 * 2.0 * 1.35 / 24.01
    )
    assert cost_s("afm_window", c, lines=28, reposition_s=0.0) == 56.0  # without width: frequency kept
    assert cost_s("fire_frame", c, lines=31) == 124.0  # 0.25 line/s
    assert cost_s("eds_block", c, pixels=9) == EDS_S
    assert cost_s("se_image", c) == SE_IMAGE_S
    assert np.isnan(cost_s("afm_window", {}, lines=34, width_um=1.35, frame_width_um=60.0))  # the wire: no times
    assert np.isnan(cost_s("afm_frame", {}, lines=500))


def _plan_for_request(request, sample="polymer"):
    """The plan stage on polymer, over a synthetic 2 × 2 block field with already measured classes."""
    cfg = load_config(sample)
    px = next(c.px_um for c in cfg.channels if c.name == cfg.state.grid)
    n = 2 * round(1.35 / px[0])
    labels = np.zeros((n, n), int)
    labels[:, n // 2 :] = 1  # half soft, half stiff
    channels = {
        c.name: Channel(c.name, labels.astype(float), np.ones((n, n), bool), px, c.unit, {})
        for c in cfg.channels
        if c.name in [*cfg.frame(cfg.state.grid), cfg.state.probe_height[0]]
    }
    ctx = SimpleNamespace(
        sample=sample,
        cfg=cfg,
        scene=Scene(sample, channels, {}, []),
        request=request,
        results={
            "materials": {
                "channel": cfg.state.grid,
                "classes": cfg.classes,
                "labels": labels,
                "logv": None,
                "weights": None,
            }
        },
    )
    plan_stage(ctx)
    return ctx.results["plan"]


def test_high_resolution_changes_the_objective_measurement_not_the_plan():
    text = "find soft regions and recommend where to measure stiffness"
    before, fine = _plan_for_request(text), _plan_for_request(text + " in high resolution")
    # the 31-line block of 0.04402 µm is 1.3646 µm: 136 lines at the 10 nm step, the tip diameter, at 4 s each
    assert {c["objective_action"].cost_s for c in before["response"]} == {31 * 4.0}
    assert {c["objective_action"].cost_s for c in fine["response"]} == {136 * 4.0}
    assert [c["objective_action"].footprint_um for c in fine["response"]] == [
        c["objective_action"].footprint_um for c in before["response"]
    ]
    assert (fine["plan"], fine["cost"], fine["not_applicable"]) == (
        before["plan"],
        before["cost"],
        before["not_applicable"],
    )
    assert "step of 0.01 µm" in fine["ledger"][0].test and "step of" not in before["ledger"][0].test


def test_high_resolution_without_physical_basis_reports_the_reason():
    text = "find regions and recommend where to map Sn"  # EDS: no limit in the configuration
    before, fine = _plan_for_request(text, "wire"), _plan_for_request(text + " in high resolution", "wire")
    assert "eds_map" in fine["not_applicable"]["high resolution"] and "high resolution" not in before["not_applicable"]


@pytest.mark.parametrize("sample, channel", [("brass", "afm_trace"), ("polymer", "fire_stiffness"), ("wire", "afm_60")])
def test_tip_radius_is_the_one_in_the_metadata(data, sample, channel):
    cfg = load_config(sample)
    sidecar = (data / next(c.file for c in cfg.channels if c.name == channel)).with_suffix(".json")
    radii = set(
        re.findall(
            r'"afm_tip_radius": "([\d.]+)\s*nm"',
            json.dumps(json.loads(sidecar.read_text(encoding="utf-8")), ensure_ascii=False),
        )
    )
    assert radii == (set() if cfg.tip_radius_um is None else {f"{1000 * cfg.tip_radius_um:.2f}"})


def test_frames_in_place_of_windows():
    foot = np.array([[0, 0, 3.5, 3.5], [5, 5, 8.5, 8.5], [10, 10, 13.5, 13.5], [40, 40, 43.5, 43.5]])  # µm
    (q,) = replacement_frames(foot, np.full(4, 400.0), (24.0, 24.0), 1060.0)  # 3 × 400 s > 1060 s; the fourth,
    # far away, stays
    assert q[0] == (0.0, 0.0, 24.0, 24.0) and list(q[1]) == [0, 1, 2]
    assert replacement_frames(foot, np.full(4, 300.0), (24.0, 24.0), 1060.0) == []  # 900 s: windows are cheaper
    # the wire, no times: no replacement
    assert replacement_frames(foot, np.full(4, np.nan), (24.0, 24.0), np.nan) == []


def test_heuristic_follows_the_order_skips_decided_and_stops_the_candidate():
    p = {0: 0.5, 1: 0.99, 2: 0.3, 3: 0.5}
    steps = heuristic_plan(
        np.array([0.2, 0.9, np.nan, 0.5]), lambda i: p[i], np.array([True, True, True, False]), np.ones(4, bool)
    )
    completed = []
    for i, k in steps:
        completed.append((i, k))
        if (i, k) == (0, "cheap"):
            p[0] = 0.01  # the cheap measurement decided candidate 0: the expensive one does not come
    assert completed == [(3, "expensive"), (0, "cheap"), (2, "cheap"), (2, "expensive")]


def test_candidate_blocks():
    m = np.ones((100, 100), bool)
    m[96:, :] = False
    block_slices, footprints = candidate_blocks(m, (0.0279, 0.0279))  # 1.35 / 0.0279 = 48.4: 48 px blocks
    assert len(block_slices) == 4 and block_slices[3] == (slice(48, 96), slice(48, 96))
    assert footprints[0] == pytest.approx((-0.5 * 0.0279, -0.5 * 0.0279, 47.5 * 0.0279, 47.5 * 0.0279))


# --- case a: the scoring loop is the case's; only the heuristic policy swaps generator
def _fixed_by_plan(original):
    def fixed_policy(estimates, order, phase, zn_only=False, eds_first=False):
        if not zn_only:  # the case's baselines stay as they are
            return original(estimates, order, phase, zn_only, eds_first)
        n = len(order)
        points = np.empty(n)
        points[order] = n - np.arange(n)  # the case order (relief by BSD) becomes scores
        steps = heuristic_plan(points, lambda i: float(estimates.p_target()[i]), np.full(n, phase), np.ones(n, bool))
        return (("eds", i, case.MAX_EDS) if k == "cheap" else ("afm", i, 1) for i, k in steps)

    return fixed_policy


@pytest.fixture
def heuristic_on_case(monkeypatch):
    # case.run_policy calls case.fixed_policy(..., zn_only=True) under the heuristic policy:
    # swapping it measures this task's plan with the same scoring loop, without copying the case code
    monkeypatch.setattr(case, "fixed_policy", _fixed_by_plan(case.fixed_policy))


def test_case_a_heuristic_beats_raster_and_random(heuristic_on_case):  # 1 s: 60 runs of the case loop
    B = {
        p: np.array([case.run_policy(case.world(s, 0.45), p, True, case.S_AFM, s)[0] for s in case.SEEDS])
        for p in ("heuristic", "full_raster", "random")
    }
    assert np.median(B["heuristic"]) == pytest.approx(0.0244, abs=0.002)  # measured: 0.0244; the case rule, 0.0243
    assert np.median(B["full_raster"]) == pytest.approx(0.0422, abs=1e-4)  # registered output of case a
    assert np.median(B["random"]) == pytest.approx(0.0455, abs=1e-4)
    for base in ("full_raster", "random"):
        assert np.mean(B["heuristic"] < B[base]) >= 0.9  # measured: 20 out of 20 seeds


def test_case_a_without_information_ties_with_random(heuristic_on_case):
    d = []
    for s in case.SEEDS:
        w = case.world(s, 0.0, control=True)
        d.append(case.run_policy(w, "heuristic", False, 1e-3, s)[0] - case.run_policy(w, "random", False, 1e-3, s)[0])
    q10, q90 = np.percentile(d, [10, 90])
    assert q10 <= 0 <= q90  # measured: -0.0006 [-0.0072; +0.0044]; the case's null control criterion


# --- miniature: 6 open blocks; the others enter decided
def _state(w, open_windows, completed):
    estimates = case.EvidenceState(w, case.S_AFM, known_phase=False)
    estimates.lo[np.setdiff1d(np.arange(case.N), open_windows)] = -case.LO_MAX
    for kind, i in completed:
        estimates.eds(i, case.MAX_EDS) if kind == "eds" else estimates.afm(i)
    return estimates


def _brier(estimates, w, open_windows):
    return float(np.mean((estimates.p_target()[open_windows] - w["target"][open_windows]) ** 2))


def _hindsight_bound(w, open_windows):
    """Exhaustive search by dynamic programming over the 4^N action sets: the state of case a depends only on the
    set performed. It knows the world realization, so it is the best plan looking backward, a lower bound."""
    actions = [(t, i) for i in open_windows for t in ("eds", "afm")]
    dur = [EDS_S if t == "eds" else case.C_AFM for t, _ in actions]
    T, n = sum(dur), len(actions)
    B = [
        _brier(_state(w, open_windows, [actions[k] for k in range(n) if m >> k & 1]), w, open_windows)
        for m in range(1 << n)
    ]
    V = {}
    for m in sorted(range(1 << n), key=lambda x: -bin(x).count("1")):
        spent = sum(dur[k] for k in range(n) if m >> k & 1)
        V[m] = min([B[m] * (T - spent)] + [B[m] * dur[k] + V[m | 1 << k] for k in range(n) if not m >> k & 1])
    return V[0] / T, T


def _evaluation_mask(w, open_windows, policy, T):
    """Integrated Brier from 0 to T, divided by T; whoever stops early keeps the last Brier until T."""
    estimates, total, t = _state(w, open_windows, []), 0.0, 0.0
    for kind, i in policy(estimates):
        d = EDS_S if kind == "eds" else case.C_AFM
        total, t = total + _brier(estimates, w, open_windows) * d, t + d
        estimates.eds(i, case.MAX_EDS) if kind == "eds" else estimates.afm(i)
    return (total + _brier(estimates, w, open_windows) * (T - t)) / T


def _heuristic(w):
    def polymer(estimates):
        ones = np.ones(case.N, bool)
        steps = heuristic_plan(w["b"], lambda i: float(estimates.p_target()[i]), ones, ones)
        return (("eds" if k == "cheap" else "afm", i) for i, k in steps)

    return polymer


def _greedy(open_windows):
    """The greedy of case a (information gain / cost), restricted to miniature actions."""

    def polymer(estimates):
        while True:
            pz, mu, v = estimates.post()
            pr = case.norm.sf((case.TAU - mu) / np.sqrt(v))
            p = pz * pr
            ab = np.zeros(case.N, bool)
            ab[open_windows] = (p[open_windows] > 0.05) & (p[open_windows] < 0.95)
            eds_gain = np.where(ab & (estimates.ne == 0), case.eig_eds(pz, pr, case.MAX_EDS) / EDS_S, -np.inf)
            afm_gain = np.where(ab & (estimates.na == 0), case.eig_afm(pz, mu, v, estimates.s) / case.C_AFM, -np.inf)
            ie, ia = int(np.argmax(eds_gain)), int(np.argmax(afm_gain))
            value, kind, i = max((eds_gain[ie], "eds", ie), (afm_gain[ia], "afm", ia))
            if not np.isfinite(value) or value <= 1e-9:
                return
            yield kind, i

    return polymer


def _random(open_windows, seed):
    def polymer(estimates):
        for i in np.random.default_rng(1000 + seed).permutation(open_windows):
            yield "eds", int(i)
            yield "afm", int(i)

    return polymer


def _instance(seed):
    """6 blocks from the case a world, drawn until there is a target: without a target, the bound wins just by not
    measuring."""
    w, rng = case.world(seed, 0.45), np.random.default_rng(500 + seed)
    while True:
        ab = np.sort(rng.choice(case.N, 6, replace=False))
        if w["target"][ab].any():
            return w, ab


def test_hindsight_bound_matches_brute_force():
    for s in range(3):
        w, ab = case.world(s, 0.45), np.arange(3)
        limit, T = _hindsight_bound(w, ab)
        actions = [(t, i) for i in ab for t in ("eds", "afm")]
        unsmoothed = min(
            _evaluation_mask(w, ab, lambda estimates, seq=seq: iter(seq), T)
            for k in range(len(actions) + 1)
            for seq in itertools.permutations(actions, k)
        )
        assert limit == pytest.approx(unsmoothed, abs=1e-12)  # measured: equal in 10 out of 10 seeds


@pytest.mark.slow
def test_miniature_bound_and_distances():
    L = []
    for s in range(20):
        w, ab = _instance(s)
        limit, T = _hindsight_bound(w, ab)
        L.append(
            [limit] + [_evaluation_mask(w, ab, polymer, T) for polymer in (_heuristic(w), _greedy(ab), _random(ab, s))]
        )
    L = np.array(L)
    assert (L[:, :1] <= L[:, 1:] + 1e-12).all()  # the bound stays below the three in the 20 instances
    d = np.median(L[:, 1:] - L[:, :1], axis=0)  # median distance: heuristic, greedy, random
    assert d == pytest.approx([0.0070, 0.0148, 0.0446], abs=0.002)  # measured; p90 of 0.0456, 0.0815 and 0.0943


@pytest.mark.slow
def test_brass_recommends_only_where_a_measurement_is_missing(data, tmp_path):
    from find_it_measure_it.features import features_stage
    from find_it_measure_it.geometry import geometry_stage
    from find_it_measure_it.brass_materials import brass_materials_stage
    from find_it_measure_it.registration import registration_stage
    from find_it_measure_it.relief import relief_stage

    ctx = Context("brass", load_config("brass"), data, tmp_path)
    for stage in (
        load_stage,
        registration_stage,
        brass_materials_stage,
        features_stage,
        relief_stage,
        geometry_stage,
        plan_stage,
    ):
        stage(ctx)
    pl = ctx.results["plan"]
    assert pl["query"]["material"]["class_name"] == "Cu-rich" and pl["relief_rule"] == "3 × noise"
    assert pl["relief_threshold_nm"] == pytest.approx(3 * ctx.results["relief"]["noise_nm"])  # 3.24 nm
    assert "3 × the AFM noise" in pl["interpretation"]
    candidates = {c["index"]: c for c in pl["response"]}
    ps = [c["p"] for c in pl["response"]]
    assert ps == sorted(ps, reverse=True)
    assert pl["plan"] and all(candidates[i]["status"] == "undecided" for e in pl["plan"] for i in e["covers"])
    assert all(not candidates[i]["relief_measured"] for e in pl["plan"] if e["decide"] == "relief" for i in e["covers"])
    assert all(np.isfinite(e["action"].cost_s) for e in pl["plan"])
    visits = [e["index"] for e in pl["plan"] if e["index"] is not None]  # the frame has no index
    order = [candidates[i]["order"] for i in dict.fromkeys(visits)]  # first visit of each
    assert all(a >= b or np.isnan(b) for a, b in zip(order, order[1:]))
    c = pl["cost"]
    assert c["relief_window"]["lines"] == 74  # (1.338 + 2 × 1.11) µm / 0.04816 µm
    assert c["relief_window"]["line_frequency_hz"] == pytest.approx(3.37, abs=0.01)
    # measured over steps 2 to 4: 60 pending windows; without repositioning, no frames; with 60 s, one frame covers 43;
    # in the old model, frames cover all
    assert c["reposition_sensitivity_s"]["0"]["frames"] == 0
    assert c["reposition_sensitivity_s"]["60"]["frames"] >= 1
    assert all(c["constant_frequency_s"][d]["windows"] == 0 for d in ("0", "60", "300"))
    assert c["reposition_sensitivity_s"]["60"]["plan_s"] < c["constant_frequency_s"]["60"]["plan_s"]  # 2997 3724
    ev = pl["ledger"][0]
    assert (ev.value, ev.interval, ev.state) == (34, (34, 201), "undecidable")  # 179 discarded by the measurement


@pytest.mark.slow
def test_wire_counts_as_decided_only_what_the_measurement_decided(data, tmp_path):
    ctx = Context("wire", load_config("wire"), data, tmp_path)
    for stage in STAGES["wire"][: STAGES["wire"].index(plan_stage) + 1]:  # the real list, with the bridge
        stage(ctx)
    pl = ctx.results["plan"]
    assert pl["relief_rule"] == "relative" and set(pl["not_applicable"]) == {"order from BSD", "cost"}
    # the interpretation, in the plan and in the ledger, cites the applied rule,
    # not the 3 × noise threshold, which the wire does not have
    assert "relative rule" in pl["interpretation"] and "noise" not in pl["interpretation"]
    assert pl["interpretation"] in pl["ledger"][0].test
    resp = pl["response"]
    assert (len(resp), sum(c["relief_measured"] for c in resp)) == (1849, 190)
    assert sum(c["status"] == "does not satisfy" for c in resp) == 1847  # the majority only from the base rate, 1.05%
    ev = pl["ledger"][0]
    assert (ev.value, ev.interval, ev.state) == (0, (0, 1464), "undecidable")  # 385 discarded by the measurement


@pytest.mark.slow
def test_polymer_replaces_stiffness_windows_with_the_frame(data, tmp_path):
    ctx = Context("polymer", load_config("polymer"), data, tmp_path)
    for stage in STAGES["polymer"][: STAGES["polymer"].index(plan_stage) + 1]:
        stage(ctx)
    steps = ctx.results["plan"]["plan"]
    # 116 windows of 124 s cost 14384 s; the full stiffness frame, 500 lines at 4 s, costs 2000 s
    assert [(e["action"].kind, e["action"].cost_s, len(e["covers"]), e["index"]) for e in steps] == [
        ("fire_frame", 2000.0, 116, None)
    ]
    assert ctx.results["plan"]["cost"]["reposition_sensitivity_s"]["60"] == {
        "plan_s": 2000.0,
        "windows": 0,
        "frames": 1,
    }
