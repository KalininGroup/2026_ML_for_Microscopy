"""Audit tests: coordinate transforms, registration, interpolation, units, coverage.
Synthetic data only; expectations come from Grid semantics (pixel i at x0+i*dx), analytic
fields, or construction -- never from the implementation's output.
xfail(strict, raises=AssertionError) marks confirmed defects: XPASS => defect gone or audit wrong.
Run: python -m pytest -q tests/test_registration_audit.py
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmflow import core, eds_bridge          # noqa: E402
from afmflow import io as aio                 # noqa: E402
from afmflow.config import DEFAULTS, FIELDS   # noqa: E402

Grid = aio.Grid
NB03B = ROOT / "EDS" / "03B_Landmark_Based_Registration.ipynb"


def defect(issue):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=issue)


# ------------------------------------------------------------------ helpers / oracles
def field(X, Y):          # bilinear in (X, Y): reproduced exactly by bilinear interpolation
    return 0.37 + 0.80 * X - 2.30 * Y + 0.045 * X * Y


def coords(g):
    r, c = np.mgrid[0:g.ny, 0:g.nx]
    return g.x0 + c * g.dx, g.y0 + r * g.dy


def texture(shape, sigma, seed):
    """Periodic band-limited Gaussian random field, zero mean, unit std (asymmetric, unique)."""
    rng = np.random.default_rng(seed)
    ky, kx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]
    f = np.fft.ifft2(np.fft.fft2(rng.normal(size=shape)) * np.exp(-2 * np.pi**2 * sigma**2 * (kx**2 + ky**2))).real
    return (f - f.mean()) / f.std()


def fshift(a, dy, dx):
    """Content moves by +(dy, dx): out[r, c] = a[r-dy, c-dx] (periodic; exact for band-limited a)."""
    ky, kx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (ky * dy + kx * dx))).real


def footprint(a, r0, r1, c0, c1):
    out = np.full(a.shape, np.nan)
    out[r0:r1, c0:c1] = a[r0:r1, c0:c1]
    return out


def place(content, box, dr=0, dc=0):
    r0, r1, c0, c1 = box
    return footprint(np.roll(content, (dr, dc), axis=(0, 1)), r0 + dr, r1 + dr, c0 + dc, c1 + dc)


REF = Grid(0.0, 0.0, 0.1, 0.1, 256, 256)       # ds=1, px=0.1 um, search R=50 px
S0 = texture((256, 256), 1.5, 10)


def misplaced_afm(S, d_rc, box=(64, 192, 64, 192)):
    """AFM placed with error: its content appears displaced by +d (rows, cols)."""
    return footprint(fshift(S, *d_rc), *box)


def check(afm_on_ref, channels, ref=REF):
    chk = core.registration_check(afm_on_ref, channels, ref)
    assert len(chk), "registration_check returned no rows"
    return chk.set_index("channel")


def _assert_resampled(out, ref, afm, eps=1e-6):
    X, Y = coords(ref)
    u, v = (X - afm.x0) / afm.dx, (Y - afm.y0) / afm.dy
    inside = (u >= eps) & (u <= afm.nx - 1 - eps) & (v >= eps) & (v <= afm.ny - 1 - eps)
    outside = (u < -1) | (u > afm.nx) | (v < -1) | (v > afm.ny)
    assert inside.sum() >= 50, "test geometry gives too little overlap"
    assert np.isfinite(out[inside]).all(), "NaN inside the AFM footprint"
    assert np.isnan(out[outside]).all(), "values outside the AFM footprint (extrapolation/misplacement)"
    np.testing.assert_allclose(out[inside], field(X, Y)[inside], rtol=0, atol=1e-8)


def test_helper_fshift_matches_roll():
    a = texture((40, 50), 2.0, 0)
    np.testing.assert_allclose(fshift(a, 3, -7), np.roll(a, (3, -7), axis=(0, 1)), atol=1e-10)


# ------------------------------------------------------------------ 1-8, 10, 13-15: stage_transform / to_grid
def test_identity_transform_exact():
    g = Grid(3.0, -7.0, 0.1, 0.1, 37, 23)
    a = field(*coords(g))
    T = core.stage_transform(g, g)
    assert T == pytest.approx((1.0, 1.0, 0.0, 0.0), abs=1e-12)
    np.testing.assert_allclose(core.to_grid(a, T, a.shape), a, rtol=0, atol=1e-12)


REF_T = Grid(10.0, 20.0, 0.05, 0.05, 70, 52)


@pytest.mark.parametrize("ox, oy", [(0, 0), (1.3, 0), (-1.3, 0), (0, 0.9), (0, -0.9),
                                    (1.33, -0.87), (-2.21, 0.71)])
def test_translation_nonsquare(ox, oy):
    afm = Grid(10.6 + ox, 20.4 + oy, 0.05, 0.05, 48, 31)           # 31 x 48, partial overlap for large offsets
    out = core.to_grid(field(*coords(afm)), core.stage_transform(afm, REF_T), (REF_T.ny, REF_T.nx))
    _assert_resampled(out, REF_T, afm)


def test_unequal_xy_spacing():
    ref, afm = Grid(-1.0, 2.0, 0.05, 0.03, 60, 90), Grid(-0.63, 2.21, 0.04, 0.07, 41, 23)
    out = core.to_grid(field(*coords(afm)), core.stage_transform(afm, ref), (ref.ny, ref.nx))
    _assert_resampled(out, ref, afm)


def test_reversed_axes_from_metadata():
    meta = {"frame_attributes": {"FRAME_INFO": dict(xStart=12.85, xEnd=10.5, yStart=22.0, yEnd=20.5)}}
    afm = aio.geometry(meta, (31, 48))
    assert afm.dx < 0 and afm.dy < 0                                # accepted silently (see C-15)
    ref = Grid(13.45, 20.0, -0.05, 0.05, 70, 52)                    # descending reference x
    out = core.to_grid(field(*coords(afm)), core.stage_transform(afm, ref), (ref.ny, ref.nx))
    _assert_resampled(out, ref, afm)


def test_detect_area_positive_on_descending_grid():
    gr = np.random.default_rng(1).normal(0.01, 0.002, (80, 80)); gr[40:50, 30:45] = 1.0
    feats, _ = core.detect(dict(gradient=gr, height=np.zeros((80, 80))), Grid(0.0, 8.0, 0.1, -0.1, 80, 80), 0.01, 2.5, 5, 0)
    assert len(feats) >= 1
    assert (feats.area_um2 > 0).all()


def test_forward_map_is_physical_position_and_row_col_not_swapped():
    afm, ref = Grid(0.375, 0.5, 0.25, 0.1875, 13, 7), Grid(0.0, 0.0, 0.125, 0.0625, 40, 50)
    T = core.stage_transform(afm, ref)
    assert T == (2.0, 3.0, 3.0, 8.0)                                # binary-exact construction
    for r, c in [(0, 0), (2, 9), (6, 12), (5, 1)]:
        assert core.px_to_ref_um(T, ref, r, c) == pytest.approx((afm.x0 + c * afm.dx, afm.y0 + r * afm.dy), abs=1e-12)
    assert core.px_to_ref_um(T, ref, 2, 9) != pytest.approx(core.px_to_ref_um(T, ref, 9, 2))


def test_inverse_map_lands_exactly_on_forward_positions():
    afm, ref = Grid(0.375, 0.5, 0.25, 0.1875, 13, 7), Grid(0.0, 0.0, 0.125, 0.0625, 40, 50)
    a = np.random.default_rng(2).normal(size=(afm.ny, afm.nx))      # non-smooth: any off-by-one fails
    out = core.to_grid(a, core.stage_transform(afm, ref), (ref.ny, ref.nx))
    r, c = np.mgrid[0:afm.ny, 0:afm.nx]
    np.testing.assert_array_equal(out[8 + 3 * r, 3 + 2 * c], a)


def test_oracle_rejects_wrong_direction_mutant():
    """Mutation check: applying T instead of T^-1 must be caught by the oracle."""
    afm = Grid(11.93, 19.53, 0.05, 0.05, 48, 31)
    a = field(*coords(afm)); sx, sy, tx, ty = core.stage_transform(afm, REF_T)
    rr, cc = np.mgrid[0:REF_T.ny, 0:REF_T.nx]
    wrong = ndi.map_coordinates(a, [rr * sy + ty, cc * sx + tx], order=1, mode="constant", cval=np.nan)
    with pytest.raises(AssertionError):
        _assert_resampled(wrong, REF_T, afm)


def test_out_of_bounds_is_nan_and_no_extrapolation():
    afm = Grid(0.0, 0.0, 1.0, 1.0, 20, 16)
    ref = Grid(-0.25, 0.5, 1.0, 1.0, 20, 16)                        # col 0 -> u=-0.25 ; row 15 -> v=15.5
    out = core.to_grid(field(*coords(afm)), core.stage_transform(afm, ref), (16, 20))
    assert np.isnan(out[:, 0]).all() and np.isnan(out[-1, :]).all()
    np.testing.assert_allclose(out[:-1, 1:], field(*coords(ref))[:-1, 1:], rtol=0, atol=1e-10)


def test_partial_overlap_fraction_exact():
    ref, afm = Grid(0.0, 0.0, 0.1, 0.1, 100, 80), Grid(7.05, -1.45, 0.1, 0.1, 50, 40)
    out = core.to_grid(field(*coords(afm)), core.stage_transform(afm, ref), (80, 100))
    assert np.isfinite(out).sum() == 29 * 25                        # cols 71..99 x rows 0..24 (0.5-px margins)


def test_nan_propagates_locally_without_zero_fill():
    afm = Grid(0.0, 0.0, 1.0, 1.0, 30, 24)
    a = field(*coords(afm)); a[11, 17] = np.nan
    ref = Grid(-0.3, -0.2, 0.8, 0.8, 38, 30)                        # never an exact unit distance to the NaN
    out = core.to_grid(a, core.stage_transform(afm, ref), (30, 38))
    Xr, Yr = coords(ref); u, v = Xr - afm.x0, Yr - afm.y0
    near = (np.abs(u - 17) < 1) & (np.abs(v - 11) < 1)
    far = ((np.abs(u - 17) > 1) | (np.abs(v - 11) > 1)) & (u > 0) & (u < 29) & (v > 0) & (v < 23)
    assert near.any() and np.isnan(out[near]).all()
    np.testing.assert_allclose(out[far], field(Xr, Yr)[far], rtol=0, atol=1e-10)


# ------------------------------------------------------------------ 9, 20: pixel convention / frame metadata
def test_geometry_sidecar_styles_agree_endpoint_convention():
    a = aio.geometry({"frame_attributes": {"FRAME_INFO": dict(xStart=5.0, xEnd=25.0, yStart=-3.0, yEnd=9.0)}}, (61, 81))
    b = aio.geometry(dict(region_origin_x_um=5.0, region_origin_y_um=-3.0, scan_width_um=20.0, scan_height_um=12.0), (61, 81))
    assert a == b == Grid(5.0, -3.0, 0.25, 0.2, 81, 61)
    assert aio.geometry({"units": "um"}, (4, 4)) is None


def test_downsample_grid_matches_block_mean_of_coordinates():
    g = Grid(1.0, 2.0, 0.1, 0.07, 23, 17)
    X, Y = coords(g); Xd, Yd = coords(g.downsample(4))
    np.testing.assert_allclose(aio.block_mean(X, 4), Xd, atol=1e-12)
    np.testing.assert_allclose(aio.block_mean(Y, 4), Yd, atol=1e-12)


def test_entropy_tile_centre_is_mean_of_pixel_centres():
    g = Grid(0.0, 0.0, 0.1, 0.1, 128, 128); rng = np.random.default_rng(5)
    tiles, _, _ = core.entropy_tiles(rng.normal(0, 0.01, (128, 128)), rng.normal(0, 0.01, (128, 128)), 0.01,
                                     g, 0, (1.0, 1.0, 0.0, 0.0), g, dict(DEFAULTS, tile_px=64))
    for t in tiles.itertuples():
        assert t.x_um == pytest.approx(g.x0 + (t.col_px + 31.5) * g.dx, abs=1e-3 * g.dx)
        assert t.y_um == pytest.approx(g.y0 + (t.row_px + 31.5) * g.dy, abs=1e-3 * g.dy)


def nb_functions(path, names, **env):
    """Exec only the named top-level `def` nodes of notebook code cells; no other notebook code runs."""
    ns, found = {"np": np, **env}, set()
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), f"{path.name}:{node.name}", "exec"), ns)
                found.add(node.name)
    assert found == set(names), f"missing notebook functions: {set(names) - found}"
    return ns


def test_nb03b_axes_vs_afmflow_geometry():
    """Quantifies S-02 / S-N1: afmflow == NB03B only for convention='endpoints' and signs (1, 1)."""
    ns = nb_functions(NB03B, ["axes"])
    b, shape = (5.0, 25.0, -3.0, 9.0), (61, 81)
    X, Y = coords(aio.geometry({"frame_attributes": {"FRAME_INFO": dict(xStart=5.0, xEnd=25.0, yStart=-3.0, yEnd=9.0)}}, shape))
    x, y = ns["axes"](b, shape, (1, 1), "endpoints")
    np.testing.assert_allclose(x, X[0], atol=1e-12); np.testing.assert_allclose(y, Y[:, 0], atol=1e-12)
    xc, _ = ns["axes"](b, shape, (1, 1), "centers"); h = 20.0 / 81
    assert xc[0] - h / 2 == pytest.approx(5.0) and xc[-1] + h / 2 == pytest.approx(25.0)
    assert np.max(np.abs(xc - X[0])) == pytest.approx(h / 2, rel=1e-9)      # <= half pixel
    _, ym = ns["axes"](b, shape, (1, -1), "endpoints")
    assert np.max(np.abs(ym - Y[:, 0])) == pytest.approx(12.0)               # sign -1: full-FOV mirror


def test_nb03b_translation_fit_sign_with_descending_axes():
    ex, ey = np.linspace(0.0, 44.5, 90), np.linspace(30.0, 0.0, 61)
    sx, sy = np.linspace(-2.0, 60.0, 1000), np.linspace(-1.0, 40.0, 800)
    ns = nb_functions(NB03B, ["world", "offsets"], sx=sx, sy=sy, ex=ex, ey=ey)
    t = np.array([1.37, -0.82])
    eds_px = np.array([[10.2, 5.5], [70.0, 40.25], [33.3, 12.0], [5.0, 55.0]])
    s_w = ns["world"](eds_px, ex, ey) + t
    sem_px = np.column_stack([(s_w[:, 0] - sx[0]) / (sx[1] - sx[0]), (s_w[:, 1] - sy[0]) / (sy[1] - sy[0])])
    tab = pd.DataFrame(dict(eds_x=eds_px[:, 0], eds_y=eds_px[:, 1], sem_x=sem_px[:, 0], sem_y=sem_px[:, 1]))
    np.testing.assert_allclose(ns["offsets"](tab).mean(axis=0), t, atol=1e-9)


def test_nb03b_aggregate_translation_and_coverage():
    ns = nb_functions(NB03B, ["aggregate"], MIN_COVERAGE=0.8)
    x, y = np.arange(400) * 0.05, np.arange(300) * 0.05
    a = 0.010 * x[None, :] - 0.030 * y[:, None] + 0.5
    tx, ty = 1.025 + 0.5 * np.arange(30), 1.025 + 0.5 * np.arange(20)          # 10-px cells, edges at mid-pixels
    for ox, oy in [(0.0, 0.0), (0.7, -0.4)]:
        out = ns["aggregate"](a, x, y, tx + ox, ty + oy)
        X, Y = np.meshgrid(tx + ox, ty + oy)
        assert out["valid"].all() and np.allclose(out["coverage"], 1.0)
        np.testing.assert_allclose(out["mean"], 0.010 * X - 0.030 * Y + 0.5, atol=1e-9)


# ------------------------------------------------------------------ 11: units
def _write(tmp_path, a, meta):
    p = tmp_path / "h.npy"; np.save(p, a)
    if meta is not None:
        p.with_suffix(".json").write_text(json.dumps(meta))
    return p


@pytest.mark.parametrize("unit, factor", [("nm", 1e-3), ("um", 1.0), ("µm", 1.0), ("μm", 1.0), ("m", 1e6)])
def test_load_converts_known_units(tmp_path, unit, factor):
    a = np.array([[1.0, -250.0], [42.0, 7.5]])
    np.testing.assert_allclose(aio.load(_write(tmp_path, a, {"units": unit}), to_um=True)[0], a * factor, rtol=1e-15)


@pytest.mark.parametrize("meta", [{"units": "nanometers"}, {"units": ""}, {}, None])
def test_length_unit_metadata_handling(tmp_path, meta):
    a = np.array([[3.0, 4.0]])
    path = _write(tmp_path, a, meta)

    if meta == {"units": "nanometers"}:
        out = aio.load(path, to_um=True)[0]
        np.testing.assert_allclose(out, a * 1e-3)
    else:
        with pytest.raises(ValueError):
            aio.load(path, to_um=True)


@pytest.mark.parametrize("unit", ["unsupported_unit", "", "eV", "counts"])
def test_unknown_units_must_not_be_assumed(tmp_path, unit):
    with pytest.raises(ValueError):
        aio.load(_write(tmp_path, np.ones((2, 2)), {"units": unit}), to_um=True)


def test_every_height_reference_declares_unit_conversion():
    missing = [n for n, c in FIELDS.items() if c.get("height_ref") and not c["height_ref"].get("to_um")]
    assert not missing, missing


def test_relief_stats_gain_reveals_unit_mismatch():
    ref = Grid(0, 0, 0.1, 0.1, 120, 100)
    h = 0.02 * texture((100, 120), 4.0, 3); afm = 1.5 * h + 0.002 * texture((100, 120), 1.5, 4)
    um, _, _ = core.relief_stats(afm, h, ref, 0.15, 0.75, core.grad_img(h, 0.75))
    nm, _, _ = core.relief_stats(afm, h * 1e3, ref, 0.15, 0.75, core.grad_img(h * 1e3, 0.75))
    assert nm["pearson_r"] == pytest.approx(um["pearson_r"], abs=1e-9)
    assert nm["gain"] == pytest.approx(um["gain"] * 1e-3, rel=1e-6) and 1.3 < um["gain"] < 1.7


# ------------------------------------------------------------------ bridge: direction, axes, coverage
def _bridge():
    g = Grid(0.0, 0.0, 0.05, 0.05, 400, 300)
    X, Y = coords(g); h = 0.010 * X - 0.030 * Y + 0.5
    xs, ys = np.arange(1.025, 19.0, 0.5), np.arange(1.025, 14.0, 0.5)
    eds = dict(x_pixel=np.arange(len(xs)), y_pixel=np.arange(len(ys)), x_stage_sem_frame=xs, y_stage_sem_frame=ys)
    return g, h, np.ones_like(h, bool), eds, (len(ys), len(xs))


@pytest.mark.parametrize("ox, oy", [(0.0, 0.0), (0.7, 0.0), (0.0, -0.4), (0.7, -0.4), (-0.35, 0.25)])
def test_bridge_offset_direction_and_axes(ox, oy):
    g, h, m, eds, shape = _bridge()
    height, valid, _ = eds_bridge.afm_to_eds_grid(h, m, g, eds, shape, afm_offset_um=(ox, oy))
    Xc, Yc = np.meshgrid(eds["x_stage_sem_frame"], eds["y_stage_sem_frame"])
    assert valid.all()
    np.testing.assert_allclose(height, 0.010 * (Xc - ox) - 0.030 * (Yc - oy) + 0.5, rtol=0, atol=1e-9)


def test_bridge_descending_eds_y():
    g, h, m, eds, shape = _bridge()
    eds["y_stage_sem_frame"] = eds["y_stage_sem_frame"][::-1].copy()
    height, valid, _ = eds_bridge.afm_to_eds_grid(h, m, g, eds, shape)
    Xc, Yc = np.meshgrid(eds["x_stage_sem_frame"], eds["y_stage_sem_frame"])
    assert valid.all() and height[0, 0] < height[-1, 0]
    np.testing.assert_allclose(height, 0.010 * Xc - 0.030 * Yc + 0.5, atol=1e-9)


def test_bridge_offset_equals_pipeline_T_offset():
    """Both claim to apply the check offset: bridge afm_offset_um vs pipeline.py:109 composition."""
    g, _, _, eds, shape = _bridge(); off = (0.7, -0.4)
    ag = Grid(2.013, 1.537, 0.05, 0.05, 300, 220); Xa, Ya = coords(ag)
    afm = 0.010 * Xa - 0.030 * Ya + 0.5
    T = core.stage_transform(ag, g)
    T_off = (T[0], T[1], T[2] + off[0] / g.dx, T[3] + off[1] / g.dy)            # copy of pipeline.py:109
    a0, a1 = core.to_grid(afm, T, (g.ny, g.nx)), core.to_grid(afm, T_off, (g.ny, g.nx))
    h0, v0, _ = eds_bridge.afm_to_eds_grid(a0, np.isfinite(a0), g, eds, shape, afm_offset_um=off)
    h1, v1, _ = eds_bridge.afm_to_eds_grid(a1, np.isfinite(a1), g, eds, shape)
    both = v0 & v1
    assert both.sum() > 50
    np.testing.assert_allclose(h0[both], h1[both], rtol=0, atol=1e-6)


def test_bridge_full_coverage_valid_for_non_integer_cell_width():
    g = Grid(0.0, 0.0, 0.1, 0.1, 200, 200); xs = np.arange(1.0, 18.0, 0.26)     # 2.6 px cells
    eds = dict(x_pixel=np.arange(len(xs)), y_pixel=np.arange(len(xs)), x_stage_sem_frame=xs, y_stage_sem_frame=xs)
    _, valid, _ = eds_bridge.afm_to_eds_grid(np.zeros((200, 200)), np.ones((200, 200), bool), g, eds, (len(xs), len(xs)))
    assert valid.all(), f"{(~valid).sum()}/{valid.size} fully covered cells rejected"


def test_bridge_single_nan_stays_local():
    g, h, m, eds, shape = _bridge(); h = h.copy(); h[40, 60] = np.nan
    _, valid, _ = eds_bridge.afm_to_eds_grid(h, m, g, eds, shape)
    assert valid[-5:, -5:].all()


def test_bridge_rejects_transposed_export(tmp_path):
    ex = tmp_path / "f" / "exports"; ex.mkdir(parents=True)
    np.save(ex / "afm_on_ref_grid_um.npy", np.zeros((30, 20))); np.save(ex / "afm_valid_mask_on_ref.npy", np.ones((30, 20), bool))
    (ex / "registration.json").write_text(json.dumps(dict(ref_grid=Grid(0.0, 0.0, 0.1, 0.1, 30, 20).as_dict())))
    with pytest.raises(ValueError, match="shape"):
        eds_bridge.load_afm_field(tmp_path / "f")


def test_measure_disk_not_truncated_when_dy_lt_dx():
    ref = Grid(0.0, 0.0, 0.1, 0.05, 100, 200); X, Y = coords(ref)
    h = np.where((np.abs(X - 5) <= 0.1 + 1e-9) & (np.abs(np.abs(Y - 5) - 0.40) <= 0.05 + 1e-9), 1.0, 0.0)
    disk = (X - 5) ** 2 + (Y - 5) ** 2 <= 0.25
    expect = np.subtract(*np.percentile(h[disk], [95, 5])) / 0.01               # brute force over full grid
    rz, _, inside = core.measure(dict(x_sem_um=5.0, y_sem_um=5.0, radius_um=0.5), h, {}, ref, 0.01)
    assert inside and expect > 50
    assert rz == pytest.approx(expect, rel=1e-6)


# ------------------------------------------------------------------ 2-4, 6, 8, 12, 16, 19: registration_check
@pytest.mark.parametrize("dr, dc", [(0, 0), (0, 7), (0, -7), (5, 0), (-5, 0), (-9, 13), (4, -18)])
def test_check_reports_correction_sign_and_axes(dr, dc):
    r = check(misplaced_afm(S0, (dr, dc)), {"S": S0}).loc["S"]
    assert r["best_shift_x_um"] == pytest.approx(-dc * 0.1, abs=0.005)
    assert r["best_shift_y_um"] == pytest.approx(-dr * 0.1, abs=0.005)
    assert r["sign"] == 1 and r["ncc_best"] > 0.9 and r["prominence"] > 6


@pytest.mark.parametrize("dr, dc", [(2.5, -3.3), (-0.4, 0.6), (6.7, 1.2)])
def test_check_fractional_shift_within_half_pixel(dr, dc):
    r = check(misplaced_afm(S0, (dr, dc)), {"S": S0}).loc["S"]
    assert abs(r["best_shift_x_um"] + dc * 0.1) <= 0.065 and abs(r["best_shift_y_um"] + dr * 0.1) <= 0.065


def test_check_row_shift_on_anisotropic_grid():
    r = check(misplaced_afm(S0, (8, 0)), {"S": S0}, Grid(0.0, 0.0, 0.1, 0.05, 256, 256)).loc["S"]
    assert r["best_shift_x_um"] == pytest.approx(0.0, abs=0.005)
    assert r["best_shift_y_um"] == pytest.approx(-8 * 0.05, abs=0.005)


@pytest.mark.parametrize("sd", [0.0, 1.0, 3.0])
def test_check_shift_exact_under_channel_noise(sd):
    noisy = S0 + sd * np.random.default_rng(42).normal(size=S0.shape)
    r = check(misplaced_afm(S0, (4, -6)), {"S": noisy}).loc["S"]
    assert (r["best_shift_x_um"], r["best_shift_y_um"]) == pytest.approx((0.6, -0.4), abs=0.005)
    assert r["prominence"] > 6


def test_check_invariant_to_amplitude_and_offset():
    a = check(misplaced_afm(S0, (-9, 13)), {"S": S0}).loc["S"]
    b = check(1e-6 * misplaced_afm(S0, (-9, 13)) + 1e3, {"S": 1e-6 * S0 - 50.0}).loc["S"]
    for k in ("best_shift_x_um", "best_shift_y_um", "sign"):
        assert a[k] == b[k]
    assert a["ncc_best"] == pytest.approx(b["ncc_best"], abs=2e-3)


def test_constant_channel_never_enters_consensus():
    chk = core.registration_check(misplaced_afm(S0, (3, 4)), {"flat": np.full((256, 256), 3.0)}, REF)
    assert len(chk) == 1
    assert chk.evidence_status.iloc[0] == "NO_INFORMATION"
    assert np.isnan(chk.prominence.iloc[0])
    assert core.consensus_offset(chk) is None and core.registration_flag(chk)[0] == "UNVERIFIED"


def test_constant_channel_reports_no_shift():
    chk = core.registration_check(misplaced_afm(S0, (3, 4)), {"flat": np.full((256, 256), 3.0)}, REF)
    assert not np.isfinite(chk.best_shift_x_um.iloc[0]) and not np.isfinite(chk.best_shift_y_um.iloc[0])


def test_constant_afm_carries_no_registration_information():      # outcome not confidently predicted
    chk = core.registration_check(footprint(np.full((256, 256), 0.7), 64, 192, 64, 192), {"S": S0}, REF)
    assert chk.empty or (chk.prominence.fillna(0) < 5).all()


# ------------------------------------------------------------------ 13 + C-04: edge-clipped search window
BOX_EDGE, REF_E = (64, 192, 160, 288), Grid(0.0, 0.0, 0.1, 0.1, 300, 256)   # searchable dx: [-50, +24] px
S_E = texture((256, 300), 1.5, 11)


def test_check_search_window_clipped_asymmetrically_near_edge():
    ok = check(footprint(fshift(S_E, 0, 30), *BOX_EDGE), {"S": S_E}, REF_E).loc["S"]     # correction -30 px
    bad = check(footprint(fshift(S_E, 0, -30), *BOX_EDGE), {"S": S_E}, REF_E).loc["S"]   # correction +30 px
    assert ok["best_shift_x_um"] == pytest.approx(-3.0, abs=0.005)
    assert abs(bad["best_shift_x_um"] - 3.0) >= 0.5                                       # unrecoverable, silently


def test_check_flags_edge_limited_search():
    chk = core.registration_check(footprint(fshift(S_E, 0, -30), *BOX_EDGE), {"S": S_E}, REF_E)
    assert any("edge" in c for c in chk.columns)


# ------------------------------------------------------------------ C-04 logic: consensus / flag
def _chk(rows):
    return pd.DataFrame([dict(channel=n, ncc_at_saved=0.1, ncc_best=v, prominence=p, best_shift_x_um=x,
                              best_shift_y_um=y, sign=1) for n, v, p, x, y in rows])


def test_offset_not_applied_from_channel_flag_calls_unclear():
    chk = _chk([("BSD composition", 0.4, 5.5, 2.0, -1.5)])
    assert core.registration_flag(chk)[0] == "UNVERIFIED"
    off = core.consensus_offset(chk)
    assert off is None or np.hypot(off[0], off[1]) <= 1.0


def test_consensus_never_returns_unsupported_shift():
    chk = _chk([("SEM SE", 0.6, 10, 3.0, 0.0), ("BSD height", 0.5, 9, 0.0, 3.0)])
    off = core.consensus_offset(chk)
    if off is not None:
        assert np.hypot(chk.best_shift_x_um - off[0], chk.best_shift_y_um - off[1]).min() <= 1.0


def test_single_channel_match_not_called_verified():
    assert core.registration_flag(_chk([("SEM SE", 0.8, 12, 0.3, 0.2)]))[0] != "verified"


def test_conflicting_channels_detected_end_to_end():
    S = texture((256, 256), 1.5, 31)
    chk = check(misplaced_afm(S, (0, 0)), {"SEM SE": S, "BSD height": fshift(S, 0, 30)}).reset_index()
    off = core.consensus_offset(chk)
    if off is not None:
        assert np.hypot(chk.best_shift_x_um - off[0], chk.best_shift_y_um - off[1]).min() <= 1.0


# ------------------------------------------------------------------ 17 + C-01: independent validation channel
def test_fit_channel_exclusion_by_prefix():
    chk = _chk([("EDS Nb", 0.9, 20, 4.0, 0.0), ("SEM SE", 0.5, 8, 0.2, 0.1)])
    assert core.registration_flag(chk)[0] == "CONFLICT"
    assert core.consensus_offset(chk, exclude_prefix="EDS") is None
    status, detail = core.registration_flag(chk, exclude_prefix="EDS")
    assert status == "UNVERIFIED"
    assert "SEM SE" in detail
    assert "EDS Nb" not in detail
    assert core.registration_flag(_chk([("EDS Nb", 0.9, 20, 4.0, 0.0)]), exclude_prefix="EDS")[0] == "unchecked"


def _fit_and_evidence(cfg):          # channel roles as wired in pipeline.py:62-63, 97-101, 140, 153
    reg, mats = cfg.get("registration", {}), cfg.get("material", [])
    href, excl = (cfg.get("height_ref") or {}).get("label"), reg.get("check_exclude_prefix") or "\0"
    fit = {reg["target"]} if reg.get("method") == "match" else set()
    if (cfg.get("params") or {}).get("apply_found_offset"):
        chk = {"SEM SE", href, *[m["name"] for m in mats if not m.get("same_scan_as_afm")]} - {None}
        fit |= {c for c in chk if not c.startswith(excl)}
    return fit, ({href} - {None}) | {m["name"] for m in mats}


def test_registration_fit_reuse_has_explicit_provenance():
    from afmflow.pipeline import registration_evidence_provenance

    for cfg in FIELDS.values():
        prov = registration_evidence_provenance(cfg)
        fit, evidence = _fit_and_evidence(cfg)

        for name in fit & evidence:
            role = prov["channels"][name]
            assert role["role"] == "FIT_CHANNEL"
            assert not role["corroboration_eligible"]
            assert not role["independent_validation_established"]

        assert not prov["independent_validation_established"]


def test_fit_channel_agreement_is_selection_biased_null():
    ref, box, fit, held = Grid(0.0, 0.0, 0.1, 0.1, 200, 200), (52, 148, 52, 148), [], []
    for seed in range(12):
        afm, F, H = (texture((200, 200), 2.0, 1000 * k + seed) for k in (1, 2, 3))
        rf = check(place(afm, box), {"F": F}, ref).loc["F"]
        dr, dc = int(round(rf["best_shift_y_um"] / 0.1)), int(round(rf["best_shift_x_um"] / 0.1))
        held.append(check(place(afm, box, dr, dc), {"H": H}, ref).loc["H"]["ncc_at_saved"])
        fit.append(rf["ncc_best"])
    fit, held = np.array(fit), np.array(held)
    assert fit.mean() - held.mean() > 0.10
    assert abs(held.mean()) < 3 * held.std(ddof=1) / np.sqrt(len(held)) + 0.02


def test_independent_channel_confirms_correct_offset():
    S = texture((256, 256), 1.5, 21); rng = np.random.default_rng(22)
    F, H = S + 0.5 * rng.normal(size=S.shape), S + 0.5 * rng.normal(size=S.shape)
    afm, T = S[64:192, 64:192], (1.0, 1.0, 53.0, 70.0)               # saved: -11 cols, +6 rows
    fit = check(core.to_grid(afm, T, (256, 256)), {"SEM SE": F})
    row = fit.loc["SEM SE"]
    assert row["evidence_status"] == "CANDIDATE"
    assert core.consensus_offset(fit.reset_index()) is None
    # Deliberately test the single-channel hypothesis on held-out data.
    off = (row["best_shift_x_um"], row["best_shift_y_um"])
    T_off = (T[0], T[1], T[2] + off[0] / REF.dx, T[3] + off[1] / REF.dy)    # pipeline.py:109
    assert (T_off[2], T_off[3]) == pytest.approx((64.0, 64.0), abs=1e-6)
    h = check(core.to_grid(afm, T_off, (256, 256)), {"H": H}).loc["H"]
    assert (h["best_shift_x_um"], h["best_shift_y_um"]) == pytest.approx((0.0, 0.0), abs=0.005)


# ------------------------------------------------------------------ 18: match_register (wire placement)
def test_match_register_recovers_planted_scale_offset_sign():
    ds, n, k = 2, 121, 0.30
    keff = (round(n * k) - 1) / (n - 1)                      # scipy zoom: corner-aligned, size round(n*k)
    s, cpx = ds * keff, max(1, int(round(n * k) * 0.1))
    tx, ty = ds * (40 - cpx) + (ds - 1) / 2, ds * (25 - cpx) + (ds - 1) / 2   # on the block lattice
    rng = np.random.default_rng(51)
    kv, ang, ph = rng.uniform(1 / 40, 1 / 15, 12), rng.uniform(0, np.pi, 12), rng.uniform(0, 2 * np.pi, 12)
    phi = lambda x, y: sum(np.cos(2 * np.pi * q * (x * np.cos(a) + y * np.sin(a)) + p) for q, a, p in zip(kv, ang, ph))
    rr, cc = np.mgrid[0:n, 0:n]
    R, C = np.mgrid[0:200, 0:220]; u, v = (C - tx) / s, (R - ty) / s
    inside = (u >= 0) & (u <= n - 1) & (v >= 0) & (v <= n - 1)
    target = np.where(inside, -phi(u, v), 3.0 * texture((200, 220), 3.0, 52))
    T, info = core.match_register(phi(cc, rr), target, Grid(0.0, 0.0, 0.1, 0.1, 220, 200),
                                  FIELDS["wire_afm"]["registration"]["scales"])
    assert info["match_sign"] == -1 and info["match_scale"] == pytest.approx(k)
    assert T == pytest.approx((s, s, tx, ty), abs=0.1)


# ------------------------------------------------------------------ C-06: ECC
def test_ecc_reports_displacement_check_reports_correction():
    pytest.importorskip("cv2")
    S = texture((200, 200), 3.0, 61); ref = Grid(0.0, 0.0, 0.1, 0.1, 200, 200)
    afm = footprint(fshift(S, 2, -1), 30, 170, 30, 170)            # AFM content +2 rows, -1 col
    _, (ex, ey) = core.ecc_refine(afm, core.grad_img(S, 0.75), 0.75, ref)
    r = check(afm, {"S": S}, ref).loc["S"]
    assert (ex, ey) == pytest.approx((-0.1, 0.2), abs=0.015)
    assert (r["best_shift_x_um"], r["best_shift_y_um"]) == pytest.approx((0.1, -0.2), abs=0.005)


def test_ecc_subpixel_displacement():
    pytest.importorskip("cv2")
    S = texture((200, 200), 3.0, 63)
    _, (ex, ey) = core.ecc_refine(footprint(fshift(S, 1.6, -0.9), 30, 170, 30, 170), core.grad_img(S, 0.75),
                                  0.75, Grid(0.0, 0.0, 0.1, 0.1, 200, 200))
    assert (ex, ey) == pytest.approx((-0.09, 0.16), abs=0.015)


def test_ecc_shift_composes_into_T_with_minus_sign():
    pytest.importorskip("cv2")
    S = texture((200, 200), 3.0, 62); ref = Grid(0.0, 0.0, 0.1, 0.1, 200, 200)
    afm, T = S[40:160, 40:160], (1.0, 1.0, 38.6, 41.7)
    moved, (ex, ey) = core.ecc_refine(core.to_grid(afm, T, (200, 200)), core.grad_img(S, 0.75), 0.75, ref)
    minus = core.to_grid(afm, (1.0, 1.0, T[2] - ex / ref.dx, T[3] - ey / ref.dy), (200, 200))
    plus = core.to_grid(afm, (1.0, 1.0, T[2] + ex / ref.dx, T[3] + ey / ref.dy), (200, 200))
    ok = np.isfinite(moved) & np.isfinite(minus) & np.isfinite(plus)
    rms = lambda a: np.sqrt(np.mean((a[ok] - moved[ok]) ** 2))
    assert rms(minus) < 0.05 and rms(plus) > 0.3


# ------------------------------------------------------------------ C-03: landmarks
def _lm():
    S = texture((256, 256), 2.0, 71)
    return core.landmarks({"registration": fshift(S, 12, -8)}, "registration", S, REF, None, DEFAULTS)


def test_landmark_vectors_have_correction_sign():
    _, good, _, _ = _lm()
    assert len(good) >= 3
    np.testing.assert_allclose(good.dx_um, 0.8, atol=1e-9); np.testing.assert_allclose(good.dy_um, -1.2, atol=1e-9)


def test_landmark_verdict_reports_systematic_shift():
    verdict = _lm()[3]
    assert "random" not in verdict, verdict


@pytest.mark.parametrize("unit,factor", [
    ("nm", 1e-3),
    ("nanometers", 1e-3),
    ("nanometres", 1e-3),
    ("um", 1.0),
    ("µm", 1.0),
    ("μm", 1.0),
    ("micrometers", 1.0),
    ("m", 1e6),
])
def test_explicit_length_conversion(tmp_path, unit, factor):
    raw = np.array([[0., 1.], [10., 100.]])
    out, _, _ = aio.load(
        _write(tmp_path, raw, {"units": unit}),
        to_um=True
    )
    np.testing.assert_allclose(out, raw * factor)


def test_missing_length_units_rejected(tmp_path):
    with pytest.raises(ValueError):
        aio.load(
            _write(tmp_path, np.ones((2, 2)), {}),
            to_um=True
        )


@pytest.mark.parametrize("tp,dx,dy", [
    (3, 0.1, 0.2),
    (4, 0.2, 0.1),
    (6, 0.2, -0.1),
    (5, -0.1, 0.2),
])
def test_entropy_centres_on_varied_grids(tp, dx, dy):
    g = Grid(2., -3., dx, dy, 24, 24)
    rng = np.random.default_rng(42)

    tiles, _, _ = core.entropy_tiles(
        rng.normal(0, 0.01, (24, 24)),
        rng.normal(0, 0.01, (24, 24)),
        0.01, g, 2,
        (1., 1., 0., 0.),
        g,
        dict(DEFAULTS, tile_px=tp)
    )

    assert len(tiles) > 0

    for tile in tiles.itertuples():
        x = np.mean(
            g.x0 + np.arange(
                tile.col_px, tile.col_px + tp
            ) * dx
        )
        y = np.mean(
            g.y0 + np.arange(
                tile.row_px, tile.row_px + tp
            ) * dy
        )

        assert tile.x_um == pytest.approx(x)
        assert tile.y_um == pytest.approx(y)
        assert tile.x_sem_um == pytest.approx(x)
        assert tile.y_sem_um == pytest.approx(y)


def test_bridge_area_weighted_height_analytical():
    g = Grid(0., 0., 1., 1., 3, 3)
    h = np.tile([0., 1., 2.], (3, 1))
    m = np.ones_like(h, dtype=bool)

    eds = {
        "x_stage_sem_frame": np.array([0.25, 1.75]),
        "y_stage_sem_frame": np.array([0.25, 1.75]),
    }

    out, valid, cov = eds_bridge.afm_to_eds_grid(
        h, m, g, eds, (2, 2), min_coverage=1.0
    )

    assert valid.all()
    np.testing.assert_allclose(cov, 1.0, atol=1e-12)
    np.testing.assert_allclose(
        out, [[1/3, 5/3], [1/3, 5/3]]
    )


def test_bridge_area_weighted_missing_pixel():
    g = Grid(0., 0., 1., 1., 3, 3)
    h = np.tile([0., 1., 2.], (3, 1))
    m = np.ones_like(h, dtype=bool)
    h[0, 0] = np.nan

    eds = {
        "x_stage_sem_frame": np.array([0.25, 1.75]),
        "y_stage_sem_frame": np.array([0.25, 1.75]),
    }

    out, valid, cov = eds_bridge.afm_to_eds_grid(
        h, m, g, eds, (2, 2), min_coverage=0.5
    )

    assert valid.all()
    assert cov[0, 0] == pytest.approx(5/9)
    assert out[0, 0] == pytest.approx(0.6)
    assert cov[1, 1] == pytest.approx(1.0)

    out, valid, cov = eds_bridge.afm_to_eds_grid(
        h, m, g, eds, (2, 2), min_coverage=0.8
    )
    assert not valid[0, 0]
    assert np.isnan(out[0, 0])


@pytest.mark.parametrize("threshold", [0.0, 0.8])
def test_bridge_area_weighted_partial_edges(threshold):
    g = Grid(0., 0., 1., 1., 3, 3)
    h = np.full((3, 3), 7.)
    m = np.ones_like(h, dtype=bool)

    eds = {
        "x_stage_sem_frame": np.array([-0.5, 1., 2.5, 4.]),
        "y_stage_sem_frame": np.array([0.25, 1.75]),
    }

    out, valid, cov = eds_bridge.afm_to_eds_grid(
        h, m, g, eds, (2, 4), min_coverage=threshold
    )

    expected = np.tile([0.5, 1., 0.5, 0.], (2, 1))
    np.testing.assert_allclose(cov, expected)

    expected_valid = (expected >= threshold) & (expected > 0)

    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_allclose(out[valid], 7.)
    assert np.isnan(out[~valid]).all()


@pytest.mark.parametrize("sx,sy", [
    (1, 1), (-1, 1), (1, -1), (-1, -1)
])
def test_bridge_area_weights_against_brute_force(sx, sy):
    g = Grid(
        0.1 if sx > 0 else 2.3,
        -0.6 if sy > 0 else 0.45,
        sx * 0.55, sy * 0.35, 5, 4
    )

    rng = np.random.default_rng(42)
    h = rng.normal(size=(4, 5))
    m = rng.random((4, 5)) > 0.2
    h[1, 2] = np.nan

    ox, oy = 0.17, -0.08
    xs = np.array([-0.2, 0.65, 1.8, 3.2])
    ys = np.array([-0.9, -0.2, 0.55])[::-1]

    eds = {
        "x_stage_sem_frame": xs * 1000,
        "y_stage_sem_frame": ys * 1000,
    }

    out, valid, cov = eds_bridge.afm_to_eds_grid(
        h, m, g, eds, (3, 4),
        unit_scale=0.001,
        afm_offset_um=(ox, oy),
        min_coverage=0.3
    )

    def bounds(c, i):
        a = ((c[i-1] + c[i]) / 2 if i > 0
             else c[0] - (c[1] - c[0]) / 2)
        b = ((c[i] + c[i+1]) / 2 if i < len(c)-1
             else c[-1] + (c[-1] - c[-2]) / 2)
        return sorted((a, b))

    expected_cov = np.zeros((3, 4))
    expected_h = np.full((3, 4), np.nan)

    for j in range(3):
        for i in range(4):
            xl, xr = bounds(xs, i)
            yl, yr = bounds(ys, j)

            area = 0.
            integral = 0.

            for r in range(g.ny):
                for c in range(g.nx):
                    if not m[r, c] or not np.isfinite(h[r, c]):
                        continue

                    x = g.x0 + c * g.dx + ox
                    y = g.y0 + r * g.dy + oy

                    wx = max(
                        0.,
                        min(xr, x + abs(g.dx)/2)
                        - max(xl, x - abs(g.dx)/2)
                    )
                    wy = max(
                        0.,
                        min(yr, y + abs(g.dy)/2)
                        - max(yl, y - abs(g.dy)/2)
                    )

                    area += wx * wy
                    integral += wx * wy * h[r, c]

            expected_cov[j, i] = area / ((xr-xl)*(yr-yl))

            if expected_cov[j, i] >= 0.3:
                expected_h[j, i] = integral / area

    np.testing.assert_allclose(cov, expected_cov, atol=1e-12)
    np.testing.assert_array_equal(valid, np.isfinite(expected_h))
    np.testing.assert_allclose(
        out, expected_h, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("value", [0., -7., np.nan])
def test_registration_rejects_information_free_channels(value):
    ch = np.full((256, 256), value)

    chk = core.registration_check(
        misplaced_afm(S0, (3, 4)),
        {"flat": ch},
        REF
    )

    assert len(chk) == 1
    row = chk.iloc[0]

    assert row.evidence_status == "NO_INFORMATION"
    assert np.isnan(row.best_shift_x_um)
    assert np.isnan(row.best_shift_y_um)
    assert core.consensus_offset(chk) is None
    assert core.registration_flag(chk)[0] == "UNVERIFIED"


def test_registration_exact_clipped_boundary_peak():
    chk = core.registration_check(
        footprint(fshift(S_E, 0, -24), *BOX_EDGE),
        {"S": S_E},
        REF_E
    )

    row = chk.iloc[0]

    assert row.search_window_clipped
    assert row.best_shift_x_um == pytest.approx(2.4, abs=0.005)
    assert row.peak_on_search_edge
    assert row.evidence_status == "EDGE_LIMITED"
    assert core.consensus_offset(chk) is None
    assert core.registration_flag(chk)[0] == "UNVERIFIED"


def test_registration_clipped_window_interior_peak():
    chk = core.registration_check(
        footprint(fshift(S_E, 0, 30), *BOX_EDGE),
        {"S": S_E},
        REF_E
    )

    row = chk.iloc[0]

    assert row.search_window_clipped
    assert not row.peak_on_search_edge
    assert row.evidence_status == "CANDIDATE"
    assert row.best_shift_x_um == pytest.approx(-3., abs=0.005)


def test_registration_high_prominence_edge_is_rejected():
    chk = _chk([
        ("edge", 0.99, 50., 5., 0.)
    ])

    chk["evidence_status"] = "EDGE_LIMITED"

    assert core.consensus_offset(chk) is None
    assert core.registration_flag(chk)[0] == "UNVERIFIED"


def test_policy_shared_threshold():
    chk = _chk([
        ("SEM SE", 0.8, 10., 2., 0.),
        ("BSD height", 0.8, 5.99, 2.1, 0.)
    ])
    assert core.registration_flag(chk)[0] == "UNVERIFIED"
    assert core.consensus_offset(chk) is None

    chk.loc[1, "prominence"] = 6.
    assert core.registration_flag(chk)[0] == "OFFSET"
    assert core.consensus_offset(chk) is not None


def test_policy_same_family_not_consensus():
    chk = _chk([
        ("BSD height", 0.8, 10., 2., 0.),
        ("BSD composition", 0.8, 10., 2.1, 0.)
    ])
    assert core.registration_flag(chk)[0] == "UNVERIFIED"
    assert core.consensus_offset(chk) is None


def test_policy_agreement_near_saved():
    chk = _chk([
        ("SEM SE", 0.8, 10., 0.2, 0.1),
        ("BSD height", 0.8, 10., 0.3, 0.2)
    ])
    assert core.registration_flag(chk)[0] == "CONSISTENT"
    assert core.consensus_offset(chk) is None


def test_policy_medoid_is_observed_and_order_invariant():
    chk = _chk([
        ("SEM SE", 0.8, 10., 2., 0.),
        ("BSD height", 0.8, 10., 2.2, 0.1),
        ("EDS Cu", 0.8, 10., 2.4, 0.15)
    ])
    off = core.consensus_offset(chk)
    assert off is not None
    assert off[:2] == pytest.approx((2.2, 0.1))
    assert core.consensus_offset(chk.iloc[::-1]) == off
    assert core.registration_flag(chk)[0] == "OFFSET"


def test_policy_conflict_despite_majority():
    chk = _chk([
        ("SEM SE", 0.8, 10., 2., 0.),
        ("BSD height", 0.8, 10., 2.1, 0.),
        ("EDS Cu", 0.8, 10., -2., 0.)
    ])
    assert core.registration_flag(chk)[0] == "CONFLICT"
    assert core.consensus_offset(chk) is None


def test_policy_displacement_threshold_straddled():
    chk = _chk([
        ("SEM SE", 0.8, 10., 0.9, 0.),
        ("BSD height", 0.8, 10., 1.1, 0.)
    ])
    assert core.registration_flag(chk)[0] == "UNVERIFIED"
    assert core.consensus_offset(chk) is None


def test_policy_unknown_family_not_corroboration():
    chk = _chk([
        ("SEM SE", 0.8, 10., 2., 0.),
        ("UNKNOWN", 0.8, 10., 2., 0.)
    ])
    assert core.registration_flag(chk)[0] == "UNVERIFIED"
    assert core.consensus_offset(chk) is None


def test_policy_duplicate_channel_rejected():
    chk = _chk([
        ("SEM SE", 0.8, 10., 2., 0.),
        ("SEM SE", 0.8, 10., 2., 0.),
        ("BSD height", 0.8, 10., 2., 0.)
    ])
    assert core.registration_flag(chk)[0] == "UNVERIFIED"
    assert core.consensus_offset(chk) is None



def test_wire_registration_evidence_provenance():
    from afmflow.pipeline import registration_evidence_provenance

    prov = registration_evidence_provenance(FIELDS["wire_afm"])

    assert prov["fit_channels"] == ["EDS Nb"]
    assert prov["channels"]["EDS Nb"]["role"] == "FIT_CHANNEL"

    for name in ("EDS Cu", "EDS Sn", "EDS Ta"):
        assert prov["channels"][name]["role"] == "FIT_FAMILY"
        assert not prov["channels"][name]["corroboration_eligible"]

    assert prov["channels"]["SEM SE"]["corroboration_eligible"]
    assert not prov["independent_validation_established"]


def test_brass_package_provenance_remains_unknown():
    from afmflow.pipeline import registration_evidence_provenance

    prov = registration_evidence_provenance(FIELDS["brass"])

    assert not prov["fit_provenance_known"]
    assert not prov["independent_validation_established"]
    assert prov["channels"]["SEM SE"]["role"] == "PACKAGE_FIT_UNKNOWN"


def test_polymer_same_scan_evidence_not_independent():
    from afmflow.pipeline import registration_evidence_provenance

    cfg = FIELDS["polymer_fine"]
    prov = registration_evidence_provenance(cfg)

    assert not cfg.get("params", {}).get("apply_found_offset", False)

    for name in ("FIRE stiffness", "FIRE adhesion"):
        assert prov["channels"][name]["role"] == "SAME_AFM_SCAN"
        assert not prov["channels"][name]["corroboration_eligible"]


def test_wire_survey_has_no_afm_registration_evidence():
    from afmflow.pipeline import registration_evidence_provenance

    prov = registration_evidence_provenance(FIELDS["wire_700um_survey"])

    assert not prov["has_afm"]

    for role in prov["channels"].values():
        assert role["role"] == "NO_AFM"
        assert not role["corroboration_eligible"]



def _synthetic_landmarks(vectors, registration="base"):
    return pd.DataFrame([
        dict(
            registration=registration,
            landmark=i,
            ncc=0.9,
            dx_um=x,
            dy_um=y
        )
        for i, (x, y) in enumerate(vectors)
    ])


def test_landmark_summary_pure_systematic_displacement():
    good = _synthetic_landmarks([(3., -4.)] * 5)

    summ, verdict = core.summarize_landmark_displacements(good, "base")
    row = summ.loc["base"]

    assert row.systematic_shift_um == pytest.approx(5.)
    assert row.median_centered_residual_um == pytest.approx(0.)
    assert "systematic displacement exceeds" in verdict


def test_landmark_summary_symmetric_scatter():
    good = _synthetic_landmarks([
        (1., 0.), (-1., 0.), (0., 1.), (0., -1.)
    ])

    summ, verdict = core.summarize_landmark_displacements(good, "base")
    row = summ.loc["base"]

    assert row.systematic_shift_um == pytest.approx(0.)
    assert row.median_centered_residual_um == pytest.approx(1.)
    assert "centered scatter exceeds" in verdict


def test_landmark_summary_mixed_bias_and_scatter():
    good = _synthetic_landmarks([
        (2., -1.), (1.8, -1.), (2.2, -1.)
    ])

    summ, _ = core.summarize_landmark_displacements(good, "base")
    row = summ.loc["base"]

    assert row.systematic_shift_um == pytest.approx(np.sqrt(5))
    assert row.median_centered_residual_um == pytest.approx(0.2)


def test_landmark_summary_insufficient_landmarks():
    good = _synthetic_landmarks([(1., 0.), (1., 0.)])
    _, verdict = core.summarize_landmark_displacements(good, "base")

    assert verdict.startswith("inconclusive")


def test_landmark_summary_zero_displacement():
    good = _synthetic_landmarks([(0., 0.)] * 4)

    summ, verdict = core.summarize_landmark_displacements(good, "base")
    row = summ.loc["base"]

    assert row.systematic_shift_um == 0.
    assert row.median_centered_residual_um == 0.
    assert "random" not in verdict
    assert "not a calibrated uncertainty" in verdict


def test_landmark_summary_missing_base():
    good = _synthetic_landmarks([(1., 0.)] * 4, "alternative")
    _, verdict = core.summarize_landmark_displacements(good, "base")

    assert verdict.startswith("inconclusive")
