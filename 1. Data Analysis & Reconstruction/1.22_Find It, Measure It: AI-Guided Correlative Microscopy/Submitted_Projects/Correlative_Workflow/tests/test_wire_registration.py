import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from find_it_measure_it.config import load_config
from find_it_measure_it.features import features_stage
from find_it_measure_it.pipeline import STAGES, Context, load_stage, save_scene_stage
from find_it_measure_it.imaging import band_pass, pearson
from find_it_measure_it.registration import center_um, registration_state, registration_evidence, parameters, resample
from find_it_measure_it.wire_registration import choose_scale, wire_registration_stage
from find_it_measure_it.relief import relief_stage

BRIDGES = ("se_60", "eds_nb_60", "eds_cu_60")
SE_BRIDGE = ("eds_nb_60", "se_60")
# Center of the AFM in µm of the fixed, sign and working_k: studies/outputs/probe_t45_real.txt, lines 24 to 26.
# 0.25 µm falls below 2σ of the center by the draws (0.146 to 0.184 µm per axis); the grids of the first version
# change the centers by up to 0.014 µm (lines 41 to 43).
EXPECTED = {"eds_nb_60": ((27.64, 27.51), 1, 2), "eds_cu_60": ((27.64, 27.51), -1, 2), "se_60": ((28.29, 29.01), 1, 8)}


def test_scale_by_majority_of_the_bridges():
    z = {
        "se_60": {"60 µm": 5.15, "20 µm": 12.04},
        "eds_nb_60": {"60 µm": 5.16, "20 µm": 9.09},
        "eds_cu_60": {"60 µm": 5.15, "20 µm": 9.08},
    }  # probe_t45_real.txt, lines 21 to 23
    assert choose_scale(z) == ("20 µm", 1.0)
    z["se_60"] = {"60 µm": 12.1, "20 µm": 12.04}
    h, f = choose_scale(z)
    assert h == "20 µm" and f == pytest.approx(2 / 3)


@pytest.fixture(scope="module")
def ctx(data, tmp_path_factory):
    c = Context("wire", load_config("wire"), data, tmp_path_factory.mktemp("output"))
    load_stage(c)
    wire_registration_stage(c)
    return c


@pytest.mark.slow
def test_20_um_field_corrects_the_px_and_goes_to_the_findings(ctx):
    afm = ctx.scene.channels["afm_60"]
    assert afm.px_um == pytest.approx((0.04, 0.04)) and afm.origin["px_um_declared"] == [0.12, 0.12]
    a = next(x for x in ctx.scene.findings if x["kind"] == "contradicted metadata" and x.get("channel") == "afm_60")
    assert all(a["z"][p]["20 µm"] > a["z"][p]["60 µm"] for p in BRIDGES)  # 12.04 > 5.15; 9.09 > 5.16; 9.08 > 5.15
    # +0.0002; +0.0068; −0.0073; the registered ones go up to 0.009
    assert all(abs(a["r_saved_position"][p]) <= 0.01 for p in BRIDGES)
    assert a["state"] == "established"
    # the JSON does not change
    assert next(c for c in load_config("wire").channels if c.name == "afm_60").px_um == (0.12, 0.12)


@pytest.mark.slow
def test_position_sign_and_scale(ctx):
    afm = ctx.scene.channels["afm_60"]
    center = center_um(afm)[None]
    for fixed, (c, sign, k) in EXPECTED.items():
        t = ctx.scene.transforms[(fixed, "afm_60")]
        assert t.apply(center)[0] == pytest.approx(c, abs=0.25)
        assert (t.diag["sign"], t.diag["working_k"], t.diag["single_estimate"]) == (sign, k, True)
        # 1.000 for Nb and Cu, 1.0003 for SE; 2σ by the SE draws (0.018)
        assert parameters(t)[3] == pytest.approx(1.0, abs=0.036)
        assert t.diag["half_difference_um"] <= 2 * t.diag["width_um"]  # 0.034 to 0.102 µm against 1.37 to 1.65 µm


@pytest.mark.slow
def test_afm_on_nb_grid(ctx):
    nb, t = ctx.scene.channels["eds_nb_60"], ctx.scene.transforms[("eds_nb_60", "afm_60")]
    g = resample(ctx.scene.channels["afm_60"], t, nb)
    m = np.isfinite(g)
    inside = ndi.binary_erosion(m, iterations=10) & nb.mask
    r = pearson(band_pass(g, m, 3, 40), band_pass(nb.data, nb.mask, 3, 40), inside)
    # 0.778 in the fit and 0.768 to 0.779 with 0.12 µm or 0.5° error; swapped (y, x) 0.591;
    # double correction −0.020 (probe_t45_real.txt, lines 30 to 36)
    assert r >= 0.70


@pytest.mark.slow
def test_bridges_and_ledger(ctx):
    reg = ctx.results["registration"]
    ledger = {e.conclusion: e for e in reg["ledger"]}
    scale = ledger["wire AFM scale"]
    assert scale.value == pytest.approx(1 / 3) and scale.state == "established"
    even_blocks = [(f, "afm_60") for f in BRIDGES] + [SE_BRIDGE]
    assert {(p["fixed"], p["moving"]) for p in reg["bridges"]} == set(even_blocks)
    assert all(set(p) == {"fixed", "moving", "physics", "state", "A", "cov", "diag"} for p in reg["bridges"])
    assert reg["not_applicable"] == {}  # the single interface of the report
    for fixed, moving in even_blocks:
        assert ledger[f"registration of {moving} on {fixed}"] == registration_evidence(
            ctx.scene.transforms[(fixed, moving)]
        )


@pytest.mark.slow
def test_bridge_states(ctx):
    # measured "established" in the three (agreement 1.000; probe_t45_real.txt, lines 24 to 26). Independence comes
    # from the SE: two acquisitions, and the AFM, SE and Nb triangle closes (test_afm_position_by_both_paths)
    for fixed in BRIDGES:
        assert registration_state(ctx.scene.transforms[(fixed, "afm_60")]) == "established"


@pytest.mark.slow
def test_afm_position_by_both_paths(ctx):
    p = ctx.results["registration"]["position"]
    # measured: 0.028 µm; 0.25 µm falls below 2σ of the centers by the draws, as in EXPECTED
    assert p["holds"] and p["dist_um"] <= 0.25
    assert p["bridge_state"] == "established"
    # measured: z 24.0 against 11.4 of the competitor; agreement 1.000
    # Nb − SE at the AFM center
    assert p["shift_um"] == pytest.approx([-0.62, -1.52], abs=0.3)
    ledger = {e.conclusion: e for e in ctx.results["registration"]["ledger"]}
    assert ledger["wire AFM position by SE (hypothesis 4)"].state == "established"
    a = next(
        x
        for x in ctx.scene.findings
        if x["kind"] == "contradicted metadata" and x.get("channels") == ["se_60", "eds_nb_60"]
    )
    # the same corner, by the half difference of the pixels
    assert a["declared_shift_um"] == pytest.approx([-0.0225, -0.0225])
    assert a["measured_shift_um"] == pytest.approx(p["shift_um"]) and a["state"] == "established"


@pytest.mark.slow
def test_scene_saved_with_the_corrected_px(ctx):
    save_scene_stage(ctx)
    scene = json.loads((ctx.output / "wire" / "scene.json").read_text(encoding="utf-8"))
    afm = scene["channels"]["afm_60"]
    assert afm["px_um"] == pytest.approx([0.04, 0.04]) and afm["origin"]["px_um_declared"] == [0.12, 0.12]
    assert any(a["kind"] == "contradicted metadata" and a.get("channel") == "afm_60" for a in scene["findings"])
    assert any(
        a["kind"] == "contradicted metadata" and a.get("channels") == ["se_60", "eds_nb_60"] for a in scene["findings"]
    )


def test_registration_before_the_features():
    # the scratches and relief of the wire run on afm_60: with the declared 0.12 µm/px, the sigmas of 0.05 and 0.1 µm
    # would fall below 1 px, without warning
    stages = STAGES["wire"]
    assert stages.index(wire_registration_stage) < stages.index(features_stage) < stages.index(relief_stage)
