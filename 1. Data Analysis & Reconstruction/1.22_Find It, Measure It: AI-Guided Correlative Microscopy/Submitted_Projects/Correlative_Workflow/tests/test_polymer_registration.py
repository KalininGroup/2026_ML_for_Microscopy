import json
from dataclasses import replace

import numpy as np
import pytest
from scipy import ndimage as ndi

from find_it_measure_it.config import load_config
from find_it_measure_it.pipeline import Context, load_stage, save_scene_stage
from find_it_measure_it.imaging import band_pass, pearson
from find_it_measure_it.ingestion import read_channel
from find_it_measure_it.registration import center_um, registration_state, registration_evidence, parameters, resample
from find_it_measure_it.polymer_registration import polymer_registration_stage, nominal_um

PAIR = ("saved_height", "afm_trace")
SE_PAIR = ("se_7kv", "se_15kv")  # not in JSON
NOMINAL_MASK = "Polymer/data/Polymer/fine_area/SEM_BSD_AFM/afm_nominal_overlap_mask.npy"
# numbers from reference outputs unless noted


def test_nominal_from_the_sidecars_with_y_up(data):
    cfg = {c.name: c for c in load_config("polymer").channels}
    bsd, afm = read_channel(data, cfg["saved_height"]), read_channel(data, cfg["afm_trace"])
    nominal = nominal_um(bsd, afm)
    assert nominal == pytest.approx([8.8916, 9.0021], abs=1e-3)  # (222.29, 225.05) px of 0.04 µm
    ys, xs = np.nonzero(np.load(data / NOMINAL_MASK))
    # the organizers' mask starts at (222, 225)
    assert np.abs(nominal / 0.04 - [ys.min(), xs.min()]).max() <= 0.5
    assert nominal_um(bsd, replace(afm, origin={**afm.origin, "sidecar": None})) is None


@pytest.fixture(scope="module")
def ctx(data, tmp_path_factory):
    c = Context("polymer", load_config("polymer"), data, tmp_path_factory.mktemp("output"))
    load_stage(c)
    polymer_registration_stage(c)
    return c


@pytest.mark.slow
def test_placement_from_the_studies(ctx):
    t = ctx.scene.transforms[PAIR]
    # center (16.244, 22.553) µm; 0.25 µm is about 2σ from the center according to the draws (0.127 and 0.130 µm);
    # with 1° rotation step, (16.203, 22.540) (line 40)
    assert t.apply(center_um(ctx.scene.channels["afm_trace"])[None])[0] == pytest.approx([16.24, 22.55], abs=0.25)
    # coarse search, on both grids; findings
    assert t.diag["scale"] == pytest.approx(1.03)
    # final rigid A, 1.030; 2σ of scale from the draws (0.013)
    assert parameters(t)[3] == pytest.approx(1.03, abs=0.026)
    # floor: measured 23.16 (23.09 in another run)
    assert t.diag["z"] >= 19.7


@pytest.mark.slow
def test_only_one_half_decides(ctx):
    t = ctx.scene.transforms[PAIR]
    # z of halves 7.91 and 17.93 (8.28 and 17.95 in another run); floor of 10 from the brass plane test
    assert min(t.diag["z_halves"]) < 10 <= max(t.diag["z_halves"])
    # 0.171 vs 2 × 0.309 µm: with the same matrix, the position agrees
    assert t.diag["half_difference_um"] <= 2 * t.diag["width_um"]
    # 15 out of 16 blocks (0.938); 16 out of 16 in another run: see step 4
    assert registration_state(t) == "probable"


@pytest.mark.slow
def test_afm_on_bsd_grid(ctx):
    fixed, t = ctx.scene.channels["saved_height"], ctx.scene.transforms[PAIR]
    g = resample(ctx.scene.channels["afm_trace"], t, fixed)
    m = np.isfinite(g)
    inside = ndi.binary_erosion(m, iterations=10) & fixed.mask
    r = pearson(band_pass(g, m, 1.5, 20), band_pass(fixed.data, fixed.mask, 1.5, 20), inside)
    # 0.681 when fitted, and 0.650 to 0.677 with 0.04 µm or 0.5° error; the floor only separates from gross errors:
    # swapped (y, x) 0.071 and scale × 1.1 0.009
    assert r >= 0.5


@pytest.mark.slow
def test_nominal_position_in_the_findings(ctx):
    t = ctx.scene.transforms[PAIR]
    a = next(x for x in ctx.scene.findings if x["kind"] == "contradicted metadata" and x.get("channel") == "afm_trace")
    # 4.453 µm; the center tolerance
    assert a["nominal_center_distance_um"] == pytest.approx(4.45, abs=0.25)
    assert a["scale"] == pytest.approx(parameters(t)[3])  # from the final A: 1.030
    assert a["state"] == registration_state(t)


@pytest.mark.slow
def test_15_kv_se_bridge(ctx):
    t = ctx.scene.transforms[SE_PAIR]
    # z 31.95 vs 12.21, halves 24.13 and 28.28, agreement 1.000; pixel (0, 0) at (+4.160, +7.489) µm,
    # with deviation (0.184, 0.178) µm from the draws; sidecars give (-0.100, 0.000)
    assert registration_state(t) == "established"
    # both halves decide, unlike the AFM
    assert min(t.diag["z_halves"]) >= 10
    assert t.A[:, 2] == pytest.approx([4.16, 7.49], abs=0.4)  # about 2σ
    a = next(x for x in ctx.scene.findings if x["kind"] == "contradicted metadata" and x.get("channel") == "se_15kv")
    assert a["nominal_center_distance_um"] == pytest.approx(8.89, abs=0.14)  # 8.887 µm; 2σ from the center


@pytest.mark.slow
def test_bridges_ledger_and_saved_scene(ctx):
    t, reg = ctx.scene.transforms[PAIR], ctx.results["registration"]
    assert reg["ledger"] == [registration_evidence(ctx.scene.transforms[is_even]) for is_even in (PAIR, SE_PAIR)]
    # from registration_stage
    assert all(set(p) == {"fixed", "moving", "physics", "state", "A", "cov", "diag"} for p in reg["bridges"])
    assert [(p["fixed"], p["moving"], p["physics"]) for p in reg["bridges"]] == [
        (*PAIR, "height"),
        (*SE_PAIR, "relief"),
    ]
    assert reg["bridges"][0]["state"] == registration_state(t)
    assert reg["not_applicable"] == {}  # the single report interface
    save_scene_stage(ctx)
    scene = json.loads((ctx.output / "polymer" / "scene.json").read_text(encoding="utf-8"))
    assert any(a["kind"] == "contradicted metadata" and a.get("channel") == "afm_trace" for a in scene["findings"])
