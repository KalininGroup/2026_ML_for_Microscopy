import dataclasses

import numpy as np
import pytest

from find_it_measure_it.config import load_config
from find_it_measure_it.features import features_stage
from find_it_measure_it.pipeline import Context, load_stage
from find_it_measure_it.imaging import band_pass
from find_it_measure_it.ingestion import load
from find_it_measure_it.relief import anomalies, relief_stage, notable_relief, relative_relief, block_rms
from find_it_measure_it.sensors.afm import height_nm, noise_background, passes_in_band, afm_band_noise
from synthetic_cases import regions, rules, residual, scratches, afm_noise

CASE_PX = (0.04816, 0.04816)  # 24.08 µm in 500 px, both axes (line 33)
KEYS = {
    "channel",
    "retrace",
    "block_px",
    "retrace_shift_px",
    "noise_nm",
    "rms_nm",
    "notable",
    "relative",
    "pit_blocks",
    "not_applicable",
    "ledger",
}
S1, S2 = 0.111 / CASE_PX[0], 1.11 / CASE_PX[0]  # BAND_UM in case pixels: 2.3 and 23 px
EVERYWHERE = np.ones((500, 500), bool)


def test_rules_equal_to_case_d():
    generator_noise = np.std(band_pass(afm_noise(np.random.default_rng(999)), EVERYWHERE, S1, S2))
    for s in range(20):
        rng = np.random.default_rng(s)
        f0, f1 = np.zeros((500, 500)), scratches(rng, 10 * generator_noise)  # F0 and F1 (lines 71 and 72)
        for h, expected_r1 in ((f0, False), (f1, True)):
            bt, br = (band_pass(h + afm_noise(rng), EVERYWHERE, S1, S2) for _ in range(2))
            noise, rms, r1, r2, _ = rules(bt, br)
            assert afm_band_noise(bt, br) == pytest.approx(noise, rel=1e-12)
            assert np.array_equal(block_rms(bt, CASE_PX), rms)
            assert np.array_equal(notable_relief(rms, noise), r1) and np.array_equal(relative_relief(rms, r1), r2)
            assert (r1.all() if expected_r1 else not r1.any()) and not r2.any()


def test_relative_only_with_the_measured_blocks():
    # a plan grid has blocks without measurement, as NaN: they neither enter the median nor come out marked
    rms = np.exp(np.random.default_rng(0).normal(1.0, 0.3, (12, 12)))
    rms[0, 0] = rms[5, 5] = 30.0
    with_nan = rms.copy()
    with_nan[8:] = np.nan
    measured_masks = relative_relief(rms[:8].ravel()).reshape(8, 12)
    assert (
        measured_masks[0, 0] and measured_masks[5, 5] and np.array_equal(relative_relief(with_nan)[:8], measured_masks)
    )
    assert not relative_relief(with_nan)[8:].any()


def test_brass_with_the_case_mask(data):
    # the case filtered in reflect mode, and the package band-pass renormalizes at the border: the border blocks change
    scene = load("brass", data)
    t, r = (dataclasses.replace(scene.channels[c], px_um=CASE_PX) for c in ("afm_trace", "afm_retrace"))
    bt, br, shift = passes_in_band(t, r)
    at = height_nm(t)
    background, margin = noise_background(
        bt.shape, t.px_um, at < np.median(at) - 100
    )  # background and margin (lines 120 to 122)
    noise = afm_band_noise(bt, br, background)
    rms = block_rms(bt, t.px_um)
    pb = block_rms(margin.astype(float), t.px_um) > 0
    r1 = notable_relief(rms, noise)
    r2 = relative_relief(rms, r1)
    assert shift == pytest.approx((-0.05, 3.55)) and background.sum() == 191_078
    assert noise == pytest.approx(1.1037, abs=5e-5)  # recorded: 1.11 (line 11)
    assert rms.shape == (17, 17) and pb.sum() == 26
    assert (int(r1[~pb].sum()), int((~pb).sum()), int(r2[~pb].sum())) == (103, 263, 4)  # recorded: 102 and 5
    assert (int(r1[pb].sum()), int(r2[pb].sum())) == (26, 21)
    assert np.median(rms[~pb]) == pytest.approx(2.9015, abs=5e-5)  # recorded: 2.90
    assert np.percentile(rms[~pb], 90) == pytest.approx(8.4545, abs=5e-5)  # recorded: 8.41


def test_stage_on_brass_with_the_pit_from_the_features(data, tmp_path):
    ctx = Context("brass", load_config("brass"), data, tmp_path)
    for stage in (load_stage, features_stage, relief_stage):
        stage(ctx)
    rel = ctx.results["relief"]
    pb, r1, r2 = rel["pit_blocks"], rel["notable"], rel["relative"]
    assert set(rel) == KEYS and (rel["channel"], rel["retrace"], rel["block_px"]) == (
        "afm_trace",
        "afm_retrace",
        (28, 28),
    )
    assert rel["retrace_shift_px"] == pytest.approx((-0.05, 3.55))
    assert rel["noise_nm"] == pytest.approx(1.0804, abs=5e-5) and pb.sum() == 32
    assert (int(r1[~pb].sum()), int((~pb).sum()), int(r2[~pb].sum())) == (99, 257, 3)
    assert (int(r1[pb].sum()), int(r2[pb].sum())) == (32, 22)
    ledger = {e.conclusion: e for e in rel["ledger"]}
    assert list(ledger) == ["AFM noise in the band", "notable relief", "relative relief"]
    assert ledger["AFM noise in the band"].value == rel["noise_nm"] and ledger["notable relief"].value == pytest.approx(
        99 / 257
    )
    assert ledger["relative relief"].value == 3 and {e.state for e in rel["ledger"]} == {"established"}


def test_stage_on_polymer_without_pit(data, tmp_path):
    ctx = Context("polymer", load_config("polymer"), data, tmp_path)
    for stage in (load_stage, features_stage, relief_stage):
        stage(ctx)
    rel = ctx.results["relief"]
    assert rel["retrace_shift_px"] == pytest.approx((0.05, 8.15))
    assert rel["noise_nm"] == pytest.approx(6.0692, abs=5e-5) and rel["rms_nm"].shape == (16, 16)
    assert not rel["pit_blocks"].any() and (int(rel["notable"].sum()), int(rel["relative"].sum())) == (18, 0)


def test_stage_on_wire(data, tmp_path):
    ctx = Context("wire", load_config("wire"), data, tmp_path)
    load_stage(ctx)
    features_stage(ctx)
    relief_stage(ctx)  # 0.12 µm/px declared: σ1 of 0.93 px
    rel = ctx.results["relief"]
    assert set(rel) == KEYS and "relief" in rel["not_applicable"] and rel["ledger"] == [] and rel["rms_nm"] is None
    c = ctx.scene.channels["afm_60"]
    ctx.scene.channels["afm_60"] = dataclasses.replace(c, px_um=(0.04, 0.04))  # corrected scale
    features_stage(ctx)
    relief_stage(ctx)
    rel = ctx.results["relief"]
    assert rel["noise_nm"] is None and rel["notable"] is None and "noise" in rel["not_applicable"]
    assert rel["rms_nm"].shape == (14, 14) and int(rel["relative"].sum()) == 2
    assert [(e.conclusion, e.value, e.state) for e in rel["ledger"]] == [("relative relief", 2, "probable")]


def test_anomalies_with_20_px_match_m2():
    for s in range(20):
        for r in (residual(np.random.default_rng(s), False)[0], residual(np.random.default_rng(1000 + s), True)[0]):
            median = np.median(r)
            m2 = regions(np.abs((r - median) / (1.4826 * np.median(np.abs(r - median)))) > 4, min_area=20)  # line 61
            ours_by_draw, area = anomalies(r, min_area_px=20)
            assert (
                area == 20
                and len(ours_by_draw) == len(m2)
                and all(np.array_equal(a, b) for a, b in zip(ours_by_draw, m2))
            )


def test_anomalies_with_the_correlation_area():
    yy, xx = np.mgrid[:256, :256]
    nothing, unknown_keys, findings, areas = [], [], [], []
    for s in range(20):
        regs0, area0 = anomalies(residual(np.random.default_rng(s), False)[0])
        nothing.append(regs0 == [])
        areas.append(area0)
        r, disks = residual(np.random.default_rng(1000 + s), True)
        regs, _ = anomalies(r)
        disks_m = [np.hypot(yy - cy, xx - cx) <= radius for (cy, cx), radius in disks]
        unknown_keys.append(sum(not any((g & d).any() for d in disks_m) for g in regs) / max(len(regs), 1))
        findings.append(np.mean([any((g & d).any() for g in regs) for d in disks_m]))
    assert np.mean(nothing) >= 0.95 and np.mean(unknown_keys) <= 0.05  # measured: 100% and 0.000
    assert np.median(areas) == pytest.approx(22.86, abs=0.005)  # closed count: 8 ln 2 × 2² = 22.18 px
    assert np.mean(findings) == pytest.approx(52 / 60)  # 87%, as recorded M2
