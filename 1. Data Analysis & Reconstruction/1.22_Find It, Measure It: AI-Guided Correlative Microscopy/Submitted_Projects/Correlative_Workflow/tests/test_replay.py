from dataclasses import replace

import numpy as np
import pytest
from scipy import ndimage as ndi

from find_it_measure_it.config import load_config
from find_it_measure_it.pipeline import STAGES, Context
from find_it_measure_it.request_parser import parse_request
from find_it_measure_it.plan import plan_stage
from find_it_measure_it.replay import (
    PLAN_CONDITIONS,
    INTERLACED_STUDY,
    EXEMPTIONS,
    METRIC_NAMES,
    N_PILOT,
    POLICIES,
    SEEDS,
    WINDOWS_ONLY,
    Knowledge,
    PurchasedData,
    UnpurchasedReadError,
    World,
    cuts,
    interlaced,
    replay_stage,
    execute,
    heuristic,
    scan_pass,
    prepare,
    frame,
    reference,
    repeats,
    summary,
    run_policy,
    eds_time_per_pixel,
    switch_to_frame,
    verdict,
)
from find_it_measure_it.sensors.eds import block_wald

F_CU, F_ZN = 0.3223, 0.3819  # Cu and Zn fractions


def small_world(seed=0):
    """16 blocks of 9 EDS pixels (alternating phases, 744 counts per pixel, the brass median) and AFM windows of
    50 × 50 px at 0.048 µm/px, with the retrace equal to the trace plus noise."""
    rng = np.random.default_rng(seed)
    h = ndi.gaussian_filter(rng.standard_normal((200, 200)), 3) * 40
    totals = rng.poisson(744, 16 * 9)
    zn = rng.binomial(totals, np.where(np.arange(16 * 9) // 9 % 2 == 0, F_CU, F_ZN))
    win = [(slice(50 * (k // 4), 50 * (k // 4) + 50), slice(50 * (k % 4), 50 * (k % 4) + 50)) for k in range(16)]
    everywhere = [np.ones((50, 50), bool)] * 16
    return World(
        n=16,
        bsd_order=rng.random(16),
        costs={"eds_pixel": 0.5, "afm_line": 2.0},
        block_px=[np.arange(9 * i, 9 * i + 9) for i in range(16)],
        zn_px=zn,
        cu_px=totals - zn,
        t_px_s=np.full(16 * 9, 0.5),
        raster_px=np.arange(16 * 9),
        window=win,
        footprint=everywhere,
        background=everywhere,
        trace_nm=h + rng.normal(0, 1, h.shape),
        retrace_nm=h + rng.normal(0, 1, h.shape),
        afm_mask=np.ones(h.shape, bool),
        px_afm=(0.048, 0.048),
        frame_lines=200,
        frame_width_um=200 * 0.048,
        window_lines=50,
        window_width_um=50 * 0.048,
        t_raster_s=np.arange(1, 16 * 9 + 1) * 0.5,
        t_map_s=16 * 9 * 0.5,
    )


def cheater(knowledge, seed):
    """Orders by the true roughness, read through the back door, without going through PurchasedData."""
    m = knowledge.dc.world
    return heuristic(knowledge, np.array([m.window_product(i)["rms_nm"] for i in range(m.n)]))


def test_thinning_is_nested_binomial_and_bounded():
    m = small_world()
    means = {k: [] for k in (1, 8, 32)}
    for s in range(200):
        dc = PurchasedData(m, s)
        before = np.zeros(9)
        for k in (1, 8, 32, 64):
            dc.buy_eds(0, k - int(dc.steps[0]))
            zn, cu = dc.eds_pixels(0)
            assert (zn >= before).all()  # nested: the shorter is part of the longer
            before = zn
            if k in means:
                means[k].append(zn.sum() / m.zn_px[:9].sum())
        assert np.array_equal(zn, m.zn_px[:9]) and np.array_equal(cu, m.cu_px[:9])  # the full time is the data
        with pytest.raises(ValueError):
            dc.buy_eds(0, 1)  # does not exceed the acquired time
    for k, v in means.items():
        assert np.mean(v) == pytest.approx(k / 64, rel=0.03)  # binomial with t / acquired t = k / 64
    dc = PurchasedData(m, 0)
    dc.buy_eds(3, 5)
    assert dc.t == pytest.approx(5 / 64 * 9 * 0.5)  # the time of each pixel, from the metadata


def test_replay_wald_is_block_wald():
    m = small_world()
    for s in range(5):
        knowledge = Knowledge(PurchasedData(m, s), fractions=(F_CU, F_ZN, 0.5))  # fixed fractions: no pilot EM
        all_data = PurchasedData(m, s)  # same seed, step by step
        for i in range(m.n):
            execute(("eds", i), knowledge)
            accumulated = []
            for _ in range(64):
                all_data.buy_eds(i, 1)
                accumulated.append([c.sum() for c in all_data.eds_pixels(i)])
            zn, cu = np.diff(np.array([[0, 0], *accumulated]), axis=0).T  # counts of each step
            k, dec, _ = block_wald(zn[None], cu[None], F_CU, F_ZN)
            assert knowledge.dc.steps[i] == k[0] and np.sign(knowledge.llr(i)) == dec[0]


def test_read_without_purchase_is_caught_and_recorded():
    dc = PurchasedData(small_world(), 0)
    with pytest.raises(UnpurchasedReadError):
        dc.afm(2)
    dc.buy_afm(2)
    assert dc.afm(2)["lines"] == 50 and dc.reads == [("afm", 2), ("afm", 2)]
    assert dc.t == pytest.approx(50 * 2.0 * 50 / 200 + 60.0)  # the 50 px line in a 200 px frame


def test_window_does_not_exceed_the_acquired_resolution():
    m = small_world()
    assert m.window_product(0, 2)["lines"] == 25  # decimation: one line in two
    for step in (0.5, 3):  # finer than acquired; σ1 below 1 px
        with pytest.raises(ValueError):
            m.window_product(0, step)


def test_frame_pays_the_repositioning_and_enters_by_the_task_13_rule():
    m = small_world()
    knowledge = Knowledge(PurchasedData(m, 0), fractions=(F_CU, F_ZN, 0.5))
    for a in frame(knowledge):
        execute(a, knowledge)
    assert (
        knowledge.dc.t == pytest.approx(60.0 + 200 * 2.0) and knowledge.dc.afm_step.all()
    )  # repositioning and 200 lines
    # replacement_frames over the 16 undecided windows without AFM, at full cost: 16 × (25 s + 60 s) > 460 s
    assert switch_to_frame(Knowledge(PurchasedData(m, 0), fractions=(F_CU, F_ZN, 0.5)))
    dc = PurchasedData(replace(m, reposition_s=0.0), 0)
    for i in range(8):
        dc.buy_afm(i)  # no repositioning, 8 open: 8 × 25 s < 400 s
    assert not switch_to_frame(Knowledge(dc, fractions=(F_CU, F_ZN, 0.5)))


def test_counterfactual_repeats_the_honest_and_catches_the_cheater():
    m = small_world()
    ref = reference(m)
    for name in POLICIES:
        r0 = run_policy(m, ref, name, 0)
        assert all(repeats(m, ref, name, 0, r0, k) for k in (*range(len(r0["purchases"])), None))  # every cut
    r0 = run_policy(m, ref, "heuristic", 0, generator=cheater)
    assert not all(repeats(m, ref, "heuristic", 0, r0, k, cheater) for k in range(len(r0["purchases"])))


def test_interlaced_uses_only_even_lines_in_the_first_pass_and_ends_at_the_with_stopping_answer():
    m = small_world()
    ref = reference(m)
    r, e = run_policy(m, ref, "interlaced raster", 0), run_policy(m, ref, "raster with stopping", 0)
    assert np.array_equal(r["p"], e["p"]) and r["noise_nm"] == pytest.approx(e["noise_nm"])
    assert r["t_end"] == pytest.approx(e["t_end"] + m.reposition_s)  # the second pass
    # the odd lines of the frame become noise: until the second pass, the state is the same
    odd = np.random.default_rng(5).normal(0.0, 50.0, m.trace_nm.shape)
    odd[::2] = 0.0
    fake = replace(m, trace_nm=m.trace_nm + odd, retrace_nm=m.retrace_nm - odd, cache={})
    before = next(k for k, c in enumerate(r["purchases"]) if c[1] == "afm" and c[3] == 1)
    r2 = run_policy(fake, ref, "interlaced raster", 0)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(r["events"][:before], r2["events"][:before]))
    assert not np.array_equal(r["events"][-1][1], r2["events"][-1][1])  # and afterwards, it is not


def test_half_pass_does_not_shift_the_relief_threshold():
    # the noise varies across the frame: halfway through the second pass, the complete windows cannot weigh more than
    # the others
    m = small_world()
    rng, shape = np.random.default_rng(8), m.trace_nm.shape
    noise = np.where(np.arange(shape[0]) < shape[0] // 2, 3.0, 0.3)[:, None]
    m = replace(m, trace_nm=m.trace_nm + noise * rng.normal(size=shape), cache={})
    knowledge, threshold = Knowledge(PurchasedData(m, 0), fractions=(F_CU, F_ZN, 0.5)), []
    with pytest.raises(ValueError, match="even lines already purchased"):
        # alone, it would read lines it did not pay for
        next(scan_pass(knowledge, 1))
    for start in (0, 1):
        for a in scan_pass(knowledge, start):
            execute(a, knowledge)
            threshold.append(knowledge.threshold_nm())
    coarse, full = threshold[m.n], threshold[-1]
    assert max(abs(np.array(threshold[m.n :]) / full - 1)) <= abs(coarse / full - 1) + 0.05


def test_counterfactual_catches_reading_the_second_pass_before_paying():
    m = small_world()
    ref = reference(m)

    def spy(knowledge, s):  # the purchase order is fixed; only the state reveals it
        for a in interlaced(knowledge):
            yield a
            if a[0] == "afm" and a[3] == 2:
                knowledge.rms[a[1]] = knowledge.dc.world.window_product(a[1], 1)["rms_nm"]

    r0 = run_policy(m, ref, "interlaced raster", 0, generator=spy)
    second = next(k for k in cuts(r0)[2:] if r0["purchases"][k][3] == 1)
    assert not repeats(m, ref, "interlaced raster", 0, r0, second, spy)
    r0 = run_policy(m, ref, "interlaced raster", 0)
    assert repeats(m, ref, "interlaced raster", 0, r0, second)


def test_coarse_window_follows_the_frame_grid():
    m = small_world()
    fy, fx = m.window[0]
    m = replace(m, window=[(slice(fy.start + 1, fy.stop + 1), fx), *m.window[1:]], cache={})  # starts on an odd line
    zero = m.trace_nm.copy()
    zero[1::2] = 1e6
    assert m.window_product(0, 2) == replace(m, trace_nm=zero, cache={}).window_product(0, 2)


def test_value_and_state_use_the_same_cuts():
    assert [verdict(f) for f in (1.0, 0.8, 0.75, 0.25, 0.2, 0.0)] == [
        ("wins", "established"),
        ("wins", "probable"),
        ("no winner", "undecidable"),
        ("no winner", "undecidable"),
        ("loses", "probable"),
        ("loses", "established"),
    ]
    assert verdict(1.0, "probable") == ("wins", "probable")
    assert verdict(1.0, "undecidable") == ("no winner", "undecidable")


def test_replay_only_proves_the_example_request(tmp_path):
    # the replay targets are those of the example request; with another query, the reason, without a scene
    # and without running
    ctx = Context("brass", load_config("brass"), tmp_path, tmp_path)
    example, interpretation = parse_request(ctx.cfg.example_request)
    ctx.results["plan"] = {"query": example.model_copy(update={"budget_s": 1800.0}).model_dump()}
    replay_stage(ctx)
    rp = ctx.results["replay"]
    assert rp["ledger"] == [] and interpretation in rp["not_applicable"]["replay"]


# ------------------------------------------------------------------ real brass
@pytest.fixture(scope="module")
def plan_ctx(data, tmp_path_factory):
    """The context that replay_stage receives: the brass stages up to the plan stage, which records the relief window.
    The registration (8 s) is the position oracle."""
    ctx = Context("brass", load_config("brass"), data, tmp_path_factory.mktemp("replay"))
    for stage in STAGES["brass"][: STAGES["brass"].index(plan_stage) + 1]:
        stage(ctx)
    return ctx


@pytest.fixture(scope="module")
def brass(plan_ctx):
    scene = plan_ctx.scene
    m = prepare(
        scene,
        scene.transforms,
        eds_time_per_pixel(scene.channels["eds_cube"]),
        plan_ctx.cfg.costs_s,
        plan_ctx.results["plan"]["cost"]["relief_window"],
    )
    return m, reference(m)


@pytest.mark.slow
def test_brass_candidates_and_reference(brass):
    m, ref = brass
    assert (
        m.n == 281 and int(ref["target"].sum()) == 89 and np.mean(ref["p_cu"] > 0.5) == pytest.approx(0.520, abs=5e-4)
    )
    assert ref["noise_nm"] == pytest.approx(1.0660, abs=5e-5)  # whole frame: 1.0804
    # the relief window: (1.338 + 2 × 1.11) µm ÷ 0.04816 µm = 73.9, rounded; 41 cropped in the field
    assert (m.window_lines, round(m.window_width_um, 3)) == (74, 3.558)
    assert np.median([m.window_product(i)["lines"] for i in range(m.n)]) == 74


@pytest.mark.slow
def test_brass_without_leakage(brass):
    m, ref = brass
    for name in POLICIES:
        r0 = run_policy(m, ref, name, 0)
        assert all(repeats(m, ref, name, 0, r0, k) for k in cuts(r0))
        assert sum(c[4] for c in r0["purchases"]) == pytest.approx(r0["t_end"])
        afm = {c[2] for c in r0["purchases"] if c[1] == "afm"}
        assert {i for t, i in r0["reads"] if t == "afm"} <= afm
    r0 = run_policy(m, ref, "heuristic", 0, generator=cheater)
    assert not repeats(m, ref, "heuristic", 0, r0, N_PILOT, cheater)  # the order read through the back door
    r = run_policy(m, ref, "full raster", 0)
    # everything purchased: the reference
    assert np.array_equal(r["p"], ref["p"]) and tuple(r["events"][-1][1][1:3]) == (1.0, 1.0)


@pytest.mark.slow
def test_brass_negative_control(brass):
    """With windows only (WINDOWS_ONLY): with the frame, the control is uninformative in brass, because the plan does
    not use the expensive data when it buys the frame (F1 +0.0012 [−0.0040; +0.0060]). In the mean F1 over [0, H],
    chosen after the Brier score did not separate the two; criterion accepted."""
    m, ref = brass

    def difference(world, r, s):
        R = summary(
            {n: [run_policy(world, r, n, s, generator=WINDOWS_ONLY[n])] for n in WINDOWS_ONLY},
            5110.0,
            np.arange(0.0, 6000.0, 10.0),
        )
        return R["heuristic"]["mean_f1"][0] - R["random order"]["mean_f1"][0]

    shuffled = []
    for s in SEEDS:
        mp = m.permuted(np.random.default_rng(3000 + s).permutation(m.n))
        shuffled.append(difference(mp, reference(mp), s))
    q10, q90 = np.percentile(shuffled, [10, 90])
    assert q10 <= 0 <= q90  # shuffled, measured: +0.0029 [−0.0897; +0.0873]
    q = np.percentile([difference(m, ref, s) for s in SEEDS], [10, 50, 90])
    # The contract asks, without shuffling, for the range above 0. With the tip speed maintained, the main one, it
    # contains 0: the criterion fails. With the frequency maintained, the sensitivity, it passes: +0.0869 [+0.0383;
    # +0.2327].
    assert q == pytest.approx([-0.02100, 0.03183, 0.10800], abs=5e-6)


@pytest.mark.slow
def test_brass_curves_with_median_and_range(brass):
    m, ref = brass
    runs = {n: [run_policy(m, ref, n, s) for s in SEEDS] for n in POLICIES}
    H = runs["full raster"][0]["t_end"]
    R = summary(runs, H, np.arange(0.0, 6000.0, 10.0))
    for v in R.values():
        assert set(v["curves"]) == set(METRIC_NAMES)
        for c in v["curves"].values():
            assert (c["p10"] <= c["median"] + 1e-12).all() and (c["median"] <= c["p90"] + 1e-12).all()
    median = {n: float(np.median(v["mean_brier"])) for n, v in R.items()}
    assert H == 5110.0 and median == pytest.approx(
        {
            "heuristic": 0.05717,
            "random order": 0.05746,
            "full raster": 0.07261,
            "raster with stopping": 0.05805,
            "interlaced raster": 0.04189,
        },
        abs=5e-6,
    )
    assert np.mean(R["heuristic"]["mean_brier"] < R["full raster"]["mean_brier"]) == 0.95
    t = {n: float(np.median(v["t90_s"])) for n, v in R.items()}
    assert (t["interlaced raster"], t["raster with stopping"], t["heuristic"]) == (680.0, 1170.0, 1140.0)


@pytest.mark.slow
def test_replay_stage_on_brass(plan_ctx):
    replay_stage(plan_ctx)
    rp = plan_ctx.results["replay"]
    assert (rp["candidates"], rp["targets"], rp["window"]["lines"]) == (281, 89, 74)
    jr = plan_ctx.results["plan"]["cost"]["relief_window"]
    # the one from the plan, not computed separately
    assert rp["window"] == {"lines": jr["lines"], "width_um": jr["width_um"]}
    assert {k: list(v) for k, v in rp["variants"].items()} == {
        "speed": ["0", "60", "300"],
        "frequency": ["0", "60", "300"],
    }
    d60 = rp["variants"]["speed"]["60"]
    assert d60["horizon_s"] == 5110.0 and all(d60["leakage_free"].values())
    assert d60["wins"] == {"random order": 0.6, "full raster": 0.95}
    assert d60["arrives_first"] == {"random order": 0.1, "full raster": 1.0}
    assert d60["both_criteria"] == {"random order": 0.05, "full raster": 0.95}  # 19 of 20: on the threshold
    cn = d60["negative_control"]
    assert not cn["passes"] and cn["with_frame"] == "uninformative"  # windows only, without shuffling contains 0
    assert rp["variants"]["frequency"]["60"]["negative_control"]["passes"]
    a, b, c = rp["ledger"]
    # (c): the worst fraction across the cost variants, against the two rasters
    assert (c.value, c.state) == ("wins", "probable") and all(t in c.test for t in (*INTERLACED_STUDY, *EXEMPTIONS))
    assert (
        min(f for v in rp["variants"].values() for r in v.values() for f in r["interlaced_both_criteria"].values())
        >= 0.95
    )
    # 19 of 20 in this rule and position; the two review conditions change the conclusion, and the ledger includes them
    assert (a.value, a.state) == ("no winner", "undecidable") and all(c in a.test for c in PLAN_CONDITIONS)
    # the two exemptions, spelled out, in the tests of (a) and (b)
    assert all(i in a.test and i in b.test for i in EXEMPTIONS) and rp["exemptions"] == list(EXEMPTIONS)
    assert (b.value, b.state) == ("no winner", "undecidable") and "was not shown" in b.test


# ------------------------------------------------------------------ independent review
# The criteria were written before running; the test that only records a measured number says "fixation" in the
# docstring. Two criteria failed (the frame rule and the position change conclusion (a)): the ledger now includes the
# two conditions, with (a) "undecidable", and the tests record the measured fractions. The policy variants replace the
# POLICIES entry, to measure with the same `evaluate` of the stage, without copying the calculation.
import copy  # noqa: E402
import json  # noqa: E402

from find_it_measure_it.pipeline import save_scene_stage  # noqa: E402
import find_it_measure_it.replay as replay_module  # noqa: E402
from find_it_measure_it.plan import (
    UNDECIDED_RANGE,
    REPOSITION_SENSITIVITY_S,
    candidate_blocks,  # noqa: E402
    heuristic_plan,
    replacement_frames,
)
from find_it_measure_it.report import report_stage  # noqa: E402
from find_it_measure_it.relief import NOISE_FACTOR  # noqa: E402
from find_it_measure_it.replay import LINE_MODELS, evaluate, frame_cost, random_order, full_raster  # noqa: E402
from find_it_measure_it.sensors.afm import BAND_UM  # noqa: E402


def _fractions(R):
    return R["both_criteria"]["full raster"], R["wins"]["random order"]


def eds_cheater(knowledge, seed):
    """Orders by the true block phase, read from World.zn_px and cu_px, without going through PurchasedData."""
    m = knowledge.dc.world
    fz = np.array([m.zn_px[p].sum() / (m.zn_px[p].sum() + m.cu_px[p].sum()) for p in m.block_px])
    return heuristic(knowledge, -fz)


@pytest.mark.slow  # 15 s: one counterfactual per cut, across the 43 cuts
def test_review_fence_catches_reading_the_phase_from_the_world():
    """Point 2: the counterfactual changes the AFM outside the purchased windows and the unpurchased EDS steps,
    but leaves World.zn_px and cu_px. Criterion: the cheater that reads the phase from there is caught at some cut."""
    m = small_world()
    ref = reference(m)
    r0 = run_policy(m, ref, "heuristic", 0, generator=eds_cheater)
    assert r0["purchases"] != run_policy(m, ref, "heuristic", 0)["purchases"]
    # measured: repeats in the 43 cuts; in brass, in the four of `cuts` (0, 10, 12, and the end)
    assert not all(repeats(m, ref, "heuristic", 0, r0, k, eds_cheater) for k in range(len(r0["purchases"])))


def test_review_honest_policies_do_not_read_the_world_counts():
    """Point 2: no other path from the World reaches the honest policies. Criterion: with zn_px and cu_px replaced by
    zeros after the thinning draw, the three repeat the purchases and the answer."""
    m = small_world()
    ref = reference(m)
    zero = replace(m, zn_px=np.zeros_like(m.zn_px), cu_px=np.zeros_like(m.cu_px))
    for name in POLICIES:
        dc = PurchasedData(m, 0)
        dc.world = zero
        r0, r1 = run_policy(m, ref, name, 0), run_policy(zero, ref, name, 0, dc=dc)
        assert r1["purchases"] == r0["purchases"] and np.array_equal(r1["p"], r0["p"]), name


@pytest.fixture(scope="module")
def shifted_oracle(plan_ctx):
    """Point 1: the EDS↔SEM bridge with the translation shifted by ±σ (root of cov[2, 2] and cov[5, 5], 1.54 µm) in y
    and x. Returns the World and the reference for each of the four shifts."""
    scene = plan_ctx.scene
    t = scene.transforms[("bsd_composition", "eds_cube")]
    output = {}
    for name, (axis, sign) in {"+y": (0, 1), "-y": (0, -1), "+x": (1, 1), "-x": (1, -1)}.items():
        A = t.A.copy()
        A[axis, 2] += sign * np.sqrt(t.cov[2 + 3 * axis, 2 + 3 * axis])
        tr = {**scene.transforms, ("bsd_composition", "eds_cube"): replace(t, A=A)}
        m = prepare(
            scene,
            tr,
            eds_time_per_pixel(scene.channels["eds_cube"]),
            plan_ctx.cfg.costs_s,
            plan_ctx.results["plan"]["cost"]["relief_window"],
        )
        output[name] = (m, reference(m))
    return output


@pytest.mark.slow
def test_review_position_oracle_changes_the_reference_targets(brass, shifted_oracle):
    """Point 1, record of the measured number (not a criterion): how many blocks switch sides in the reference answer
    when the EDS↔SEM bridge shifts by ±σ. The candidates are the same 281, in the same order, because the AFM window
    does not depend on this bridge."""
    m0, ref0 = brass
    changed = {}
    for name, (m, ref) in shifted_oracle.items():
        assert m.window == m0.window
        changed[name] = (int(ref["target"].sum()), int(np.sum(ref["target"] != ref0["target"])))
    assert changed == {"+y": (102, 39), "-y": (85, 26), "+x": (96, 23), "-x": (87, 16)}  # the base has 89 targets


@pytest.mark.slow
def test_review_position_oracle_changes_the_conclusion(shifted_oracle):
    """Point 1: the EDS↔SEM bridge is “undecidable” (9 of 16 blocks) and gives the position of the EDS pixels of each
    block. Criterion written before, which failed: with the translation shifted by ±σ in y and x, the conclusion does
    not change. Record of the measured fractions (a; b)."""
    fractions = {name: _fractions(evaluate(m, ref, 60.0)) for name, (m, ref) in shifted_oracle.items()}
    assert fractions == {"+y": (0.8, 0.5), "-y": (0.95, 0.75), "+x": (1.0, 0.65), "-x": (1.0, 0.65)}


@pytest.mark.slow
def test_review_position_oracle_with_the_reviewer_seeds(shifted_oracle, monkeypatch):
    """Point 1, record of the measured number (not a criterion; measured after the 20 seeds, to separate seed noise from
    the effect): with seeds 20 to 99, the counts of (a) and (b) in the y shifts."""
    monkeypatch.setattr(replay_module, "SEEDS", tuple(range(20, 100)))
    counts = {
        name: tuple(round(80 * f) for f in _fractions(evaluate(*shifted_oracle[name], 60.0))) for name in ("+y", "-y")
    }
    # with the 20 from the package: in +y, (a) is 71 of 100, below 0.8; in −y, (b) is 61 of 100, “undecidable”
    assert counts == {"+y": (55, 44), "-y": (78, 46)}


@pytest.fixture(scope="module")
def finished_replay(plan_ctx):
    """The context with replay_stage done: the stage test above already runs it in this same context."""
    if "replay" not in plan_ctx.results:
        replay_stage(plan_ctx)
    return plan_ctx


@pytest.mark.slow
def test_review_exemptions_spelled_out_in_the_report(finished_replay):
    """Point 2: the report does not read `exemptions`; the two exemptions reach it only through the evidence tests of
    (a) and (b). Criterion: each one appears, spelled out, in report.json, report.html, and the proof."""
    save_scene_stage(finished_replay)
    report_stage(finished_replay)
    folder = finished_replay.output / "brass"
    texts = {
        "report.json": json.dumps(json.loads((folder / "report.json").read_text(encoding="utf-8")), ensure_ascii=False)
    }
    texts.update({n: (folder / n).read_text(encoding="utf-8") for n in ("report.html", "proof.md")})
    assert {n: [i in t for i in EXEMPTIONS] for n, t in texts.items()} == {n: [True, True] for n in texts}


@pytest.mark.slow
def test_review_ledger_b_declares_the_control_chosen_after_the_number(finished_replay):
    """Point 5: the “passes” of the control with the frequency kept comes from two changes made after the number
    (the F1 and the “windows only”, changes 1 and 4). Criterion: the test of (b), which publishes this “passes”, says
    this."""
    _, b, _ = finished_replay.results["replay"]["ledger"]
    assert "passes with the frequency kept" in b.test
    assert "after the number" in b.test


@pytest.mark.slow
def test_review_the_frame_decides_not_the_line_model(brass, monkeypatch):
    """Point 3. Criterion: with the frame, (a) gives “wins” in the six cases (two line models, three shifts); with
    windows only, at 60 s, it gives “loses” (f ≤ 0.2) in the two models."""
    m, ref = brass
    with_frame = {
        (mod, d): _fractions(evaluate(m, ref, d, mod))[0] for mod in LINE_MODELS for d in REPOSITION_SENSITIVITY_S
    }
    for name, generator in WINDOWS_ONLY.items():
        monkeypatch.setitem(POLICIES, name, generator)
    windows_only = {mod: _fractions(evaluate(m, ref, 60.0, mod))[0] for mod in LINE_MODELS}
    # measured: 0.95 in the six, with seed 16 losing in all six; windows only, 0 in the two
    assert all(f >= 0.8 for f in with_frame.values()) and all(f <= 0.2 for f in windows_only.values()), (
        with_frame,
        windows_only,
    )


def _visits(knowledge, order):
    n = knowledge.dc.world.n
    return heuristic_plan(order, lambda i: float(knowledge.p(i)), np.ones(n, bool), np.ones(n, bool))


def _rent(knowledge, order):
    """The ski rental: windows until the spending on them reaches the frame cost; then the frame."""
    dc, m, spent = knowledge.dc, knowledge.dc.world, 0.0
    for i, k in _visits(knowledge, order):
        if k == "cheap":
            yield ("eds", i)
        elif not dc.afm_step[i]:
            c = m.window_cost(i)
            if spent + c >= frame_cost(m):
                yield from frame(knowledge)
            else:
                spent += c
                yield ("afm", i)


def _partial_frame(knowledge, blocks):
    """The frame that acquires only the windows of `blocks`, with the full times and cost of the package `frame`."""
    actions = list(frame(knowledge))
    end = np.cumsum([a[2] if a[0] == "afm" else a[1] for a in actions])
    t = 0.0
    for a, f in zip(actions[:-1], end[:-1]):
        if a[1] in blocks:
            yield ("afm", a[1], f - t)
            t = f
    yield ("wait", end[-1] - t)


def _on_state_grid(knowledge, order, footprints_without, frames):
    """The frame rule as in its plan: replacement_frames on the state grid, with the SEM footprints plus BAND_UM[1] on
    each side and the probe field extent. The frame that covers the current block acquires only the windows it covers;
    the block outside every frame buys the window."""
    dc, m = knowledge.dc, knowledge.dc.world
    extent, r = (m.frame_lines * m.px_afm[0], m.frame_width_um), BAND_UM[1]
    for i, k in _visits(knowledge, order):
        if k == "cheap":
            yield ("eds", i)
        elif not dc.afm_step[i]:
            p = knowledge.p()
            pending = np.nonzero((UNDECIDED_RANGE[0] < p) & (p < UNDECIDED_RANGE[1]) & (dc.afm_step == 0))[0]
            foot = [(y0 - r, x0 - r, y1 + r, x1 + r) for y0, x0, y1, x1 in (footprints_without[j] for j in pending)]
            q = replacement_frames(foot, [m.window_cost(j) for j in pending], extent, frame_cost(m))
            covers = next((pending[c] for _, c in q if i in pending[c]), None)
            frames.append((pending.size, *(c.size for _, c in q)))  # the open windows and those of each frame
            yield from (_partial_frame(knowledge, covers) if covers is not None else [("afm", i)])


def _indices_without(scene, m):
    """The index in candidate_blocks(bsd_composition) of each replay block, and the footprints: the center of the block
    footprint in the AFM, taken to the SEM by the AFM bridge, falls into a single state grid block."""
    sem, t_afm = scene.channels["bsd_composition"], scene.transforms[("saved_height", "afm_trace")]
    block_slices, footprints = candidate_blocks(sem.mask, sem.px_um)
    corner = {(f[0].start, f[1].start): k for k, f in enumerate(block_slices)}
    side = [block_slices[0][e].stop - block_slices[0][e].start for e in (0, 1)]
    idx = []
    for (fy, fx), foot in zip(m.window, m.footprint):
        r, c = np.nonzero(foot)
        position_um = np.c_[r + fy.start, c + fx.start].mean(0) * np.array(m.px_afm)
        q = t_afm.apply(position_um[None])[0] / np.array(sem.px_um)
        idx.append(corner[tuple(int(np.floor(v + 0.5)) // b * b for v, b in zip(q, side))])
    return idx, footprints


@pytest.mark.slow
def test_review_another_frame_rule_changes_the_conclusion(plan_ctx, brass, monkeypatch):
    """Point 4: in the replay, the frame rule runs in the AFM field, with the cropped windows. Criterion written before,
    which failed: the conclusion does not change with the ski rental or with the frame rule on the state grid. Record of
    the measured fractions (a; b): they are those of condition 1 of the ledger."""
    m, ref = brass
    idx, footprints = _indices_without(plan_ctx.scene, m)
    foot = [footprints[k] for k in idx]
    frames = []
    rules = {"rental": _rent, "state grid": lambda knowledge, o: _on_state_grid(knowledge, o, foot, frames)}
    fractions, halves = {}, {}
    for name, rule in rules.items():
        monkeypatch.setitem(
            POLICIES, "heuristic", lambda knowledge, s, r=rule: r(knowledge, knowledge.dc.world.bsd_order)
        )
        monkeypatch.setitem(
            POLICIES, "random order", lambda knowledge, s, r=rule: r(knowledge, random_order(knowledge.dc.world.n, s))
        )
        R = evaluate(m, ref, 60.0)
        fractions[name] = _fractions(R)
        halves[name] = (R["wins"]["full raster"], R["arrives_first"]["full raster"])
    # measured: rental (0.0; 0.25), with lower Brier in 0 of 20 and F1 ≥ 0.9 earlier in 20 of 20; state grid (0.45;
    # 0.75), with two frames in the first expensive purchase of each run
    assert fractions == {"rental": (0.0, 0.25), "state grid": (0.45, 0.75)}, halves
    assert halves["rental"] == (0.0, 1.0)


@pytest.mark.slow
def test_review_reference_relief_agrees_with_the_product(plan_ctx, brass):
    """Point 6. Margin criterion (written before it): the rule of 3 × noise through the windows agrees with the product
    in ≥ 95% of the candidates. The product is the plan_stage response, matched block by block."""
    m, ref = brass
    idx, _ = _indices_without(plan_ctx.scene, m)
    resp = {c["index"]: c for c in plan_ctx.results["plan"]["response"]}
    product = np.array([resp[k]["relief_measured"] and resp[k]["p_relief"] == 1.0 for k in idx])
    window = ref["rms_nm"] > NOISE_FACTOR * ref["noise_nm"]
    assert np.mean(window == product) >= 0.95  # measured: 0.9680, 9 of 281 disagree


@pytest.mark.slow
def test_review_raster_in_the_design_order_does_not_change_a(brass, monkeypatch):
    """Point 8: the design defines the full raster with EDS in all candidates before the first AFM; the replay puts the
    frame first, the order of the real acquisition. Criterion: in the design order, (a) does not change."""
    m, ref = brass

    def eds_first(knowledge, s):
        # the frame and then the map, with the package times
        actions = list(full_raster(knowledge))
        k = next(j for j, a in enumerate(actions) if a[0] == "wait") + 1
        return iter(actions[k:] + actions[:k])

    monkeypatch.setitem(POLICIES, "full raster", eds_first)
    R = evaluate(m, ref, 60.0)
    assert R["horizon_s"] == 5110.0 and _fractions(R)[0] >= 0.8  # measured: 1.0; raster Brier 0.1542


def _random_without_stopping(knowledge, seed):
    """The random order of case a: EDS and AFM of every block, without skipping the decided ones, with the same Wald and
    the same frame rule."""
    o = random_order(knowledge.dc.world.n, seed)
    for i in sorted(range(o.size), key=lambda k: (-o[k], k)):
        yield ("eds", i)
        if not knowledge.dc.afm_step[i]:
            yield from (frame(knowledge) if switch_to_frame(knowledge) else [("afm", i)])


@pytest.mark.slow
def test_review_random_without_stopping_does_not_change_b(brass, monkeypatch):
    """Point 8, record of the measured number (not a criterion): against the random order of case a, which buys
    everything without skipping, the fraction of (b) is the same as the random order with stopping, and the heuristic
    arrives earlier in all seeds."""
    m, ref = brass
    monkeypatch.setitem(POLICIES, "random order", _random_without_stopping)
    R = evaluate(m, ref, 60.0)
    assert (R["wins"]["random order"], R["arrives_first"]["random order"]) == (0.6, 1.0)


def _differences(a, b, path="replay"):
    if isinstance(a, dict):
        if list(a) != list(b):
            return [path]
        return [d for k in a for d in _differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (list, tuple)):
        return (
            [path]
            if len(a) != len(b)
            else [d for k, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{k}]")]
        )
    if isinstance(a, np.ndarray):
        return [] if np.array_equal(a, b, equal_nan=True) else [path]
    if hasattr(a, "__dataclass_fields__"):
        return _differences(vars(a), vars(b), path)
    return [] if a == b or (a != a and b != b) else [path]


@pytest.mark.slow
def test_review_two_stage_runs_give_the_same_output(finished_replay):
    """Point 9. Criterion: two runs of replay_stage in the same context give the same output (equal arrays, NaN in the
    same place, equal ledger)."""
    first = copy.deepcopy(finished_replay.results["replay"])
    replay_stage(finished_replay)
    assert _differences(first, finished_replay.results["replay"]) == [] and SEEDS == tuple(range(20))


@pytest.mark.slow
def test_review_fraction_of_a_with_one_hundred_seeds(brass, monkeypatch):
    """Point 3, record of the measured number (not a criterion): the fraction of (a), 19 of 20 in the package seeds,
    sits at the threshold of “established”. With the reviewer seeds 20 to 99, in the main variant."""
    m, ref = brass
    monkeypatch.setattr(replay_module, "SEEDS", tuple(range(20, 100)))
    R = evaluate(m, ref, 60.0)
    # (a): 75 of 80, and 94 of 100 with the package's 20, below 0.95; (b): 54 of 80, and 66 of 100
    assert tuple(round(80 * f) for f in _fractions(R)) == (75, 54)


class _KnowledgeWithTrueRate(Knowledge):
    """Diagnostic with oracle, declared: the `p_relief` of the unmeasured blocks is the real fraction of notable relief
    among the unmeasured Cu-rich ones, read from the reference. Only the base rate deviation changes."""

    truth = None

    def p_relief(self, i=slice(None)):
        limit, measured = self.threshold_nm(), np.isfinite(self.rms)
        if limit is None:
            return super().p_relief(i)
        relief, cu_rich = self.truth
        remainder = ~measured & cu_rich
        base = relief[remainder].mean() if remainder.any() else 0.5
        return np.where(measured, measured & (self.rms > limit), base).astype(float)[i]


@pytest.mark.slow
def test_review_base_rate_and_the_loss_with_windows_only(brass, monkeypatch):
    """Point 7, record of the measured number (not a criterion): with windows only, the fraction of seeds in which the
    heuristic beats the random order in the mean Brier, with the planner base rate and with the real rate in the two
    policies."""
    m, ref = brass
    for name, generator in WINDOWS_ONLY.items():
        monkeypatch.setitem(POLICIES, name, generator)
    cases = [("speed", 0.0), ("speed", 60.0), ("speed", 300.0), ("frequency", 60.0)]
    beats = lambda: [evaluate(m, ref, d, model)["wins"]["random order"] for model, d in cases]
    planner = beats()
    _KnowledgeWithTrueRate.truth = (ref["rms_nm"] > NOISE_FACTOR * ref["noise_nm"], ref["p_cu"] > 0.5)
    monkeypatch.setattr(replay_module, "Knowledge", _KnowledgeWithTrueRate)
    assert (planner, beats()) == ([0.3, 0.05, 0.25, 0.2], [0.5, 0.05, 0.9, 0.45])
