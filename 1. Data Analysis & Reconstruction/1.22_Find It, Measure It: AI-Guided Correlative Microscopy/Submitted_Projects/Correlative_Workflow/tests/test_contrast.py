import numpy as np
import pytest
from scipy import ndimage as ndi

from find_it_measure_it.config import load_config
from find_it_measure_it.contrast import (
    BANDS_UM,
    LABELS,
    band_contrast,
    feature_contrast,
    contrast_stage,
    feature_band,
    relief_predictors,
    label,
)
from find_it_measure_it.features import features_stage
from find_it_measure_it.pipeline import Context, load_stage
from find_it_measure_it.geometry import N_BOOT

PX, F = 0.03, (512, 512)
APPLICABLE = [f for f in BANDS_UM if f[0] >= PX]  # bands 2 to 4
M = np.ones(F, bool)


def field_name(rng, s):
    a = ndi.gaussian_filter(rng.standard_normal(F), s, mode="wrap")
    return a / a.std()


def test_relief_predictors_on_a_plane_and_a_paraboloid():
    yy, xx = np.mgrid[:64, :64] * 0.1
    g, laplacian = relief_predictors(3.0 * xx + 4.0 * yy, 0.1)
    assert np.allclose(g[1:-1, 1:-1], 5.0) and np.allclose(laplacian[1:-1, 1:-1], 0.0, atol=1e-9)
    assert np.allclose(relief_predictors(2.0 * (xx**2 + yy**2), 0.1)[1][1:-1, 1:-1], 8.0)
    h = 3.0 * xx
    h[0, 0] = np.nan
    assert np.isnan(relief_predictors(h, 0.1)[:, 0, 0]).all()


def _R(complete, without_composition, without_relief):
    return {
        "full": np.full(N_BOOT + 1, complete),
        "without composition": np.full(N_BOOT + 1, without_composition),
        "without relief": np.full(N_BOOT + 1, without_relief),
    }


def test_label_from_the_unique_parts():
    assert label(_R(0.50, 0.10, 0.49), 0.02)["label"] == "composition"  # unique 0.40 and 0.01
    assert label(_R(0.50, 0.49, 0.10), 0.02)["label"] == "relief"
    r = label(_R(0.50, 0.30, 0.30), 0.02)  # unique 0.20; shared 0.10
    assert r["label"] == "both" and not r["not_separable"]
    r = label(_R(0.80, 0.70, 0.70), 0.02)  # unique 0.10; shared 0.60
    assert r["label"] == "both" and r["not_separable"] and r["shared"] == pytest.approx(0.60)
    r = label(_R(0.50, 0.49, 0.49), 0.02)  # only the shared part
    assert r["label"] == "undecidable" and r["not_separable"]
    divided = _R(0.50, 0.10, 0.49)
    divided["without composition"][1::2] = 0.49  # half of the draws without the composition unique part
    assert label(divided, 0.02)["label"] == "undecidable"  # frequency 0.5 < MIN_FREQUENCY
    assert label(_R(0.50, 0.10, 0.49), 0.02, composition_applies=False)["label"] == "undecidable"


def test_feature_band_from_the_minor_semi_axis():
    assert feature_band(np.pi * 0.9**2, 1.0, APPLICABLE) == BANDS_UM[2]  # disk of radius 0.9 µm
    assert feature_band(np.pi * 0.2 * 4.0, 20.0, APPLICABLE) == BANDS_UM[1]  # ellipse with semi-axes 4 and 0.2 µm
    assert feature_band(np.pi * 0.05**2, 1.0, APPLICABLE) == APPLICABLE[0]
    assert feature_band(np.pi * 5.0**2, 1.0, APPLICABLE) == APPLICABLE[-1]


def world(seed, a, b, collinear=False):
    """Phase in patches and height in texture; when collinear, the height follows the phase,
    as the polishing on the wire."""
    rng = np.random.default_rng(seed)
    phase = (field_name(rng, 33) > 0.33).astype(float)
    h = (
        20 * ndi.gaussian_filter(phase, 0.2 / PX, mode="wrap") + 2 * field_name(rng, 10)
        if collinear
        else 20 * field_name(rng, 10)
    )
    g = relief_predictors(h, PX)[0]
    return a * phase + b * g / g.std() + field_name(rng, 1.0), phase, h


@pytest.mark.parametrize(
    "a, b, collinear, band, expected, not_separable",
    [
        (1, 0, False, BANDS_UM[2], "composition", False),
        (0, 1, False, BANDS_UM[2], "relief", False),
        (1, 1, False, BANDS_UM[2], "both", False),
        (0, 0, False, BANDS_UM[2], "undecidable", False),
        (1, 1, False, BANDS_UM[3], "both", False),
        (1, 1, True, BANDS_UM[3], "both", True),
    ],
)
def test_global_worlds(a, b, collinear, band, expected, not_separable):
    y, phase, h = world(0, a, b, collinear)
    r = band_contrast(y, phase[None], h, M, PX, band)
    assert r["label"] == expected and r["not_separable"] == not_separable
    # measured on seeds 0 to 4, bands 2 to 4: the four independent worlds with the correct label in the 15 combinations;
    # the collinear one, "both" in all and not separable in 4 of 5 seeds in band 4 and in none in bands 2 and 3


def _line(y0, y1, x0, x1):
    L = np.zeros(F, bool)
    n = int(max(abs(y1 - y0), abs(x1 - x0))) + 1
    L[np.linspace(y0, y1, n).astype(int), np.linspace(x0, x1, n).astype(int)] = True
    return L


def _area_and_elongation(m):
    ys, xs = np.nonzero(m)
    lam = np.linalg.eigvalsh(np.cov(np.c_[ys, xs].T))
    return m.sum() * PX * PX, float(np.sqrt(lam[1] / max(lam[0], 1e-9)))


def test_label_per_feature():
    """Three phase disks; three 30 nm grooves, one crossing the edge of a disk; one empty area."""
    yy, xx = np.mgrid[: F[0], : F[1]]
    phase = np.zeros(F)
    for cy, cx in ((110, 110), (110, 400), (400, 110)):
        phase[(yy - cy) ** 2 + (xx - cx) ** 2 <= 30**2] = 1
    h, masks = np.zeros(F), {}
    for name, (y0, y1, x0, x1) in {
        "groove": (256, 256, 200, 330),
        "groove 2": (330, 480, 256, 256),
        "edge groove": (60, 160, 415, 415),
    }.items():
        L = _line(y0, y1, x0, x1)
        h -= 30.0 * np.exp(-0.5 * (ndi.distance_transform_edt(~L) / 3.0) ** 2)
        masks[name] = ndi.binary_dilation(L, iterations=3)
    masks["disk"] = (yy - 400) ** 2 + (xx - 110) ** 2 <= 30**2
    masks["vazia"] = (yy - 420) ** 2 + (xx - 420) ** 2 <= 20**2
    g = relief_predictors(h, PX)[0]
    y = phase + 0.3 * g / g.std() + 0.3 * field_name(np.random.default_rng(100), 1)
    for name, expected in (
        ("disk", "composition"),
        ("groove", "relief"),
        ("edge groove", "both"),
        ("vazia", "undecidable"),
    ):
        band = feature_band(*_area_and_elongation(masks[name]), APPLICABLE)
        eps = band_contrast(y, phase[None], h, M, PX, band)["eps"]
        r = feature_contrast(y, phase[None], h, M, PX, band, masks[name], eps)
        assert r["label"] == expected and r["freq"] >= 0.9  # measured: frequency 1.00 on seeds 0 to 4


def _bands(ctx):
    return {(b["response"], b["band_um"]): b for b in ctx.results["contrast"]["bands"]}


def _channel_keys(ctx):
    keys = {k for e in ctx.results["contrast"]["ledger"] for k in e.contributions}
    assert keys <= set(ctx.scene.channels)  # channel → unique part; "shared" and "residue" stay in the bands
    return keys


def _labeled_features(ctx):
    for f in ctx.results["contrast"]["features"]:
        assert f.get("label") in LABELS or f.get("not_applicable")


@pytest.mark.slow
def test_brass_contrast_from_relief(data, tmp_path):
    from find_it_measure_it.brass_materials import brass_materials_stage
    from find_it_measure_it.registration import registration_stage

    ctx = Context("brass", load_config("brass"), data, tmp_path)
    for stage in (load_stage, registration_stage, brass_materials_stage, features_stage, contrast_stage):
        stage(ctx)
    f = _bands(ctx)
    assert not f[("se", BANDS_UM[0])]["applies"]  # σ1 of 0.0279 µm below the AFM pixel
    assert f[("se", BANDS_UM[1])]["label"] == "relief"  # measured: 1.00 (in band 3, 0.94; 0.88 before)
    for band in BANDS_UM[1:3]:
        assert f[("bsd_composition", band)]["label"] == "relief"  # measured: 0.98 and 0.97
    for response in ("se", "bsd_composition"):
        for band in BANDS_UM[1:3]:
            assert f[(response, band)]["unique_composition"] == 0.0  # the EDS at 0.444 µm only enters band 4
        assert f[(response, BANDS_UM[3])]["applies"]["composition"]
    assert f[("bsd_composition", BANDS_UM[3])]["unique_composition"] > 0.3  # measured: 0.558, against ε of 0.069
    assert _channel_keys(ctx) == {"eds_cube", "afm_trace"}
    _labeled_features(ctx)


@pytest.mark.slow
def test_wire_shared_part_is_not_separable(data, tmp_path):
    from find_it_measure_it.wire_materials import wire_materials_stage
    from find_it_measure_it.wire_registration import wire_registration_stage  # AFM and SE bridges

    ctx = Context("wire", load_config("wire"), data, tmp_path)
    for stage in (load_stage, wire_registration_stage, wire_materials_stage, features_stage, contrast_stage):
        stage(ctx)
    f = _bands(ctx)
    assert not f[("se_60", BANDS_UM[0])]["applies"]  # σ1 below the 0.06 µm pixel
    b2, b3, b4 = (f[("se_60", band)] for band in BANDS_UM[1:])
    assert b2["label"] == "both"  # measured: 1.00
    assert b3["label"] == "both" and b3["not_separable"]  # measured: shared 0.588 against 0.130 and 0.132
    # measured: "composition" (1.00), relief unique of 0.019 against ε of 0.069; shared 0.655
    assert b4["label"] in ("composition", "both") and b4["not_separable"]
    assert ctx.results["contrast"]["predictors"]["composition"] == ["Nb-rich", "Sn-rich", "Ta"]
    assert _channel_keys(ctx) == {"eds_nb_60", "afm_60"}  # the classes come from the channel declared by the materials
    _labeled_features(ctx)


@pytest.mark.slow
def test_polymer_contrast_from_relief_without_composition(data, tmp_path):
    from find_it_measure_it.polymer_materials import polymer_materials_stage
    from find_it_measure_it.polymer_registration import polymer_registration_stage

    ctx = Context("polymer", load_config("polymer"), data, tmp_path)
    for stage in (load_stage, polymer_registration_stage, polymer_materials_stage, features_stage, contrast_stage):
        stage(ctx)
    f = _bands(ctx)
    assert "FIRE" in ctx.results["contrast"]["not_applicable"]["composition"].upper()
    for band in BANDS_UM[1:]:
        assert f[("bsd_composition", band)]["label"] == "relief"  # measured: 1.00, 1.00 and 0.98
    assert f[("se_7kv", BANDS_UM[1])]["label"] == "relief"  # measured: 0.95
    for band in BANDS_UM[1:3]:
        assert f[("se_15kv", band)]["label"] == "relief"  # by the bridge; measured: 1.00 and 1.00
    assert _channel_keys(ctx) == {"afm_trace"}  # without composition, only the AFM
    _labeled_features(ctx)
    del ctx.scene.transforms[("se_7kv", "se_15kv")]  # without the bridge, the 15 kV SE does not reach the frame
    contrast_stage(ctx)
    assert "se_15kv" in ctx.results["contrast"]["not_applicable"]
    assert all(b["response"] != "se_15kv" for b in ctx.results["contrast"]["bands"])
