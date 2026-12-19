"""Crystal model, stage geometry and upload decoding, against the original programs and independent constructions."""

import io
import sys

import numpy as np
import pytest
import tifffile
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from conftest import DATA, PROJECT, WORKBENCH, flucam_files
from workbench import bandmodel, crystal, decode, fitting, stage
from workbench.calibration import CAL, LIMITS
from workbench.crystal import Crystal, gaas
from workbench.optics import VOLTAGE_V

# --- Crystal and band model ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def original():
    """src/simulator of the project, the zinc blende code that crystal.py was generalised from."""
    if not (PROJECT / "src" / "simulator").exists():
        pytest.skip("the project sources are not here")
    sys.path.append(str(PROJECT / "src"))
    from simulator import intensity, zincblende
    return intensity, zincblende


@pytest.mark.parametrize("x", [0.0, 0.3, 1.0])
def test_zinc_blende_equals_the_original_simulator(original, x):
    intensity, zincblende = original
    old, new = zincblende.AlGaAs(x), gaas(x)
    hkl = [(h, k, l) for h in range(-4, 5) for k in range(-4, 5) for l in range(-4, 5) if (h, k, l) != (0, 0, 0)]
    assert new.structure_factors(hkl) == pytest.approx(np.array([old.structure_factor(g) for g in hkl]), abs=1e-10)
    assert new.allowed(hkl).tolist() == [bool(zincblende.allowed(g)) for g in hkl]
    assert set(new.rows(1.0)) == set(zincblende.plane_rows(old, 1.0))
    for base in ((1, 1, 1), (0, 0, 2), (2, 2, 0)):
        assert bandmodel.systematic_row_profile(new, base, VOLTAGE_V) == pytest.approx(
            intensity.systematic_row_profile(old, base, VOLTAGE_V, bandmodel.ANGLE), abs=1e-9)


def test_band_widths_of_gaas():
    """Multiple scattering doubles the width of {111}; {220} keeps its Bragg width (measured: 15.6 and 11.2 px)."""
    lib = bandmodel.library(gaas(), VOLTAGE_V)
    width = {hkl: bandmodel.flank_width(lib.profile(lib.rows.index(hkl)), 1.5 * CAL.deg_per_px) / CAL.deg_per_px for hkl in ((1, 1, 1), (2, 2, 0))}
    bragg = {hkl: fitting.band_width_px(hkl) for hkl in width}
    assert width[1, 1, 1] == pytest.approx(2.03 * bragg[1, 1, 1], rel=0.02) and width[2, 2, 0] == pytest.approx(bragg[2, 2, 0], rel=0.02)


def test_fewer_beams_for_long_rows_change_little(monkeypatch):
    """bandmodel.LONG_ROW saves time on large cells; the smoothed profile may change by 0.5% of its range."""
    crystal = Crystal("x", (5.1, 6.2, 7.3, 78.0, 95.0, 109.0), (((0.0, 0.0, 0.0), "Ga", 1.0), ((0.31, 0.22, 0.43), "As", 0.9)))
    quick = bandmodel.systematic_row_profile(crystal, (0, 0, 1), VOLTAGE_V)
    monkeypatch.setattr(bandmodel, "LONG_ROW", 0.0)
    quick, full = (gaussian_filter1d(p, 1.5 * CAL.deg_per_px / bandmodel.STEP) for p in (quick, bandmodel.systematic_row_profile(crystal, (0, 0, 1), VOLTAGE_V)))
    assert 0 < np.abs(quick - full).max() < 0.005 * np.ptp(full)


def test_scattering_factor_approximation_is_as_good_as_stated():
    """crystal.electron_factor: 5 to 41% too high for s = 0.15 to 0.5, within 7% above."""
    low, high = np.arange(0.15, 0.501, 0.05), np.arange(0.6, 1.51, 0.1)
    for element in crystal.WAASMAIER_KIRFEL:
        ratio = lambda s: crystal.moliere_factor(crystal.NUMBER[element], s) / crystal.electron_factor(element, s)  # noqa: E731
        assert 1.04 < ratio(low).min() and ratio(low).max() < 1.415
        assert np.abs(ratio(high) - 1).max() < 0.07


def test_absences_and_symmetry():
    silicon = Crystal("Si", (5.431,) * 3 + (90.0,) * 3, tuple((r, "Si", 1.0) for r, _, _ in gaas().atoms), crystal.F_CENTRING)
    assert silicon.allowed([(0, 0, 2), (2, 2, 2), (1, 0, 0), (1, 1, 1), (2, 2, 0)]).tolist() == [False, False, False, True, True]
    assert gaas().allowed([(0, 0, 2)]).all()
    iron = Crystal("Fe", (2.866,) * 3 + (90.0,) * 3, (((0.0, 0.0, 0.0), "Fe", 1.0), ((0.5, 0.5, 0.5), "Fe", 1.0)), ((0.5, 0.5, 0.5),))
    atom = (((0.0, 0.0, 0.0), "Fe", 1.0),)
    tetragonal, triclinic = (Crystal("x", cell, atom) for cell in ((4.0, 4.0, 6.0, 90.0, 90.0, 90.0), (4.0, 5.0, 6.0, 70.0, 80.0, 95.0)))
    assert [len(c.rotations) for c in (gaas(), silicon, iron, tetragonal, triclinic)] == [24, 24, 24, 8, 1]
    axes = gaas().main_axes(10, (1, -1, 0))
    assert axes[0] == (1, -1, 0) and (1, 0, 0) in axes and (1, 1, 1) in axes and (1, 1, 0) not in axes  # one name per set


def test_large_cells_are_refused_before_they_fill_the_memory():
    atoms = tuple(((i / 800, 0.0, 0.0), "Fe", 1.0) for i in range(800))
    with pytest.raises(ValueError, match="Too many reflections"):
        Crystal("big", (25.0,) * 3 + (90.0,) * 3, atoms).rows(1.0)


# --- Stage geometry -----------------------------------------------------------------------------------

CENTRE = (257.6, 255.4)
RNG = np.random.default_rng(42)
CASES = [(tuple(CENTRE + RNG.uniform(-90, 90, 2)), tuple(RNG.uniform(-15, 15, 2))) for _ in range(5)]


def physical_move(lab, start, target, sign):
    """The stage move built from scratch: alpha about lab x, beta about the y axis that alpha carries."""
    def holder(alpha, beta):
        return Rotation.from_rotvec([-np.radians(alpha), 0, 0]) * Rotation.from_rotvec([0, -np.radians(sign * beta), 0])
    return (holder(*target) * holder(*start).inv()).apply(lab)


@pytest.mark.parametrize("pole, current", CASES)
@pytest.mark.parametrize("sign", [1, -1])
def test_stated_tilts_put_the_axis_on_the_beam(pole, current, sign):
    for start in (None, current):
        r = stage.report(CENTRE, pole, CAL.pattern.rotation, sign, start)
        shown = np.zeros(2) if start is None else np.array(start)
        lab = CAL.stage.directions(np.array(pole), CENTRE)
        assert physical_move(lab, shown, shown + [r["d_alpha"], r["d_beta"]], sign) == pytest.approx([0, 0, 1], abs=1e-9)
        assert stage.correction(CENTRE, pole, sign, start) == pytest.approx((r["d_alpha"], r["d_beta"]), abs=1e-12)
        u = stage.orientation(CAL, fitting.theory_frame(gaas(), (1, 1, 0)), CENTRE, pole, CAL.pattern.rotation, (shown[0], sign * shown[1]))
        assert u @ gaas().direction((1, 1, 0)) == pytest.approx(lab, abs=1e-12)
        for z in r["nearby"][:8]:
            moved = physical_move(u @ gaas().direction(z["uvw"]), shown, shown + [z["d_alpha"], z["d_beta"]], sign)
            assert moved == pytest.approx([0, 0, 1], abs=1e-4)  # listed tilts are rounded to 0.001 deg


def test_pixel_to_stage_direction_written_out_again():
    """The way from a lab direction to a pixel, step by step and with a textbook wavelength: turn by the detector rotation,
    flip the row axis, distort, scale. The program inverts it, so the pixel must lead back to the direction and its angle."""
    wavelength = 12.2643 / np.sqrt(300e3 * (1 + 0.97845e-6 * 300e3))  # angstrom, relativistic
    per_radian = 1 / (wavelength * 0.1 * 0.39559)  # px; the EMI files store 0.39559 1/nm per px
    assert np.degrees(1 / per_radian) == pytest.approx(CAL.deg_per_px, rel=1e-4)
    turn, e1, e2 = np.radians(CAL.detector_rotation), CAL.pattern.e1, CAL.pattern.e2
    for theta, azimuth in ((0.5, 10.0), (3.0, 100.0), (5.5, 215.0), (2.0, 330.0)):
        t, a = np.tan(np.radians(theta)), np.radians(azimuth)
        x, y = t * np.cos(a + turn), -t * np.sin(a + turn)  # rows grow downwards
        pixel = np.add(CENTRE, per_radian * np.array([(1 - e1 / 2) * x + e2 / 2 * y, e2 / 2 * x + (1 + e1 / 2) * y]))
        direction = [np.sin(np.radians(theta)) * np.cos(a), np.sin(np.radians(theta)) * np.sin(a), np.cos(np.radians(theta))]
        assert CAL.stage.directions(pixel, CENTRE) == pytest.approx(direction, abs=1e-5)
        assert stage.tilt_deg(CENTRE, pixel) == pytest.approx(theta, abs=2e-4)


def test_axis_with_a_common_factor_is_marked_in_the_table():
    u = stage.orientation(CAL, fitting.theory_frame(gaas(), (2, 2, 0)), CENTRE, (300.0, 200.0), CAL.pattern.rotation)
    assert [z["uvw"] for z in stage.zone_axes(gaas(), u, (2, 2, 0)) if z["found"]] == [[1, 1, 0]]


def test_beta_switch_changes_beta_values_only():
    plus, minus = (stage.report(CENTRE, (300.0, 200.0), CAL.pattern.rotation, s) for s in (1, -1))
    assert minus["d_alpha"] == pytest.approx(plus["d_alpha"]) and minus["d_beta"] == pytest.approx(-plus["d_beta"])
    assert minus["directions"] == plus["directions"]  # the physical move is the same
    with pytest.raises(ValueError):
        stage.report(CENTRE, CENTRE, 8.3, beta_sign=0)


@pytest.fixture(scope="module")
def zone_axis_finder():
    """(calibration, geometry) of zone_axis_finder, the program whose measurement is used here."""
    if not (PROJECT / "zone_axis_finder" / "geometry.py").exists() or not (PROJECT / "results" / "physical").exists():
        pytest.skip("zone_axis_finder or its result tables are not here")
    sys.path[:0] = [str(PROJECT), str(PROJECT / "src")]
    from zone_axis_finder import calibration, geometry
    return calibration, geometry


def test_stored_calibration_equals_the_result_tables(zone_axis_finder):
    """zone_axis_finder reads results/physical/tables; calibration.py keeps copies of the numbers."""
    old = zone_axis_finder[0].load()
    for name in ("rotation", "scale", "e1", "e2"):
        assert getattr(CAL.pattern, name) == pytest.approx(getattr(old.pattern, name), rel=1e-12), name
    for name in ("detector_rotation", "alpha_gain", "alpha_rms_deg", "scatter_px", "deg_per_px"):
        assert getattr(CAL, name) == pytest.approx(getattr(old, name), rel=1e-12), name
    assert {k: limit.value for k, limit in LIMITS.items()} == {k: limit.value for k, limit in zone_axis_finder[0].LIMITS.items()}


def test_numbers_equal_the_zone_axis_finder(zone_axis_finder):
    """The same report, field by field, as the program whose measurement is used here."""
    calibration, geometry = zone_axis_finder
    old_cal = calibration.load()
    for pole, current in CASES:
        for start in (None, current):
            old, new = geometry.report(old_cal, CENTRE, pole, old_cal.pattern.rotation, 1, start), stage.report(CENTRE, pole, CAL.pattern.rotation, 1, start)
            for key in ("d_alpha", "d_beta", "tilt_deg", "sd_alpha", "sd_beta", "d_alpha_if_scale_6pct", "d_beta_if_scale_6pct", "target_alpha", "target_beta"):
                assert new[key] == (None if old[key] is None else pytest.approx(old[key], abs=1e-9)), key
            assert new["directions"] == old["directions"]
            assert [{k: v for k, v in z.items() if k != "family"} for z in old["nearby"]] == new["nearby"]


# --- Decoding of uploads ---------------------------------------------------------------------------------


def png_bytes(array) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_tif_exports_give_back_the_emi_counts():
    if not flucam_files():
        pytest.skip("the project data are not here")
    emi = {decode.decode(p.name, p.read_bytes()).counts.tobytes() for p in flucam_files()}
    tifs = sorted((DATA / "TIF Files Known").glob("FluCam*.tif"))
    frames = [decode.decode(p.name, p.read_bytes()) for p in tifs]
    assert all(f.true_counts for f in frames)
    assert sum(f.counts.tobytes() in emi for f in frames) == len(tifs) - 2 == 16  # two TIFs have no EMI file


@pytest.mark.parametrize("name, data, message", [
    ("a.emi", b"", "empty"), ("a.txt", b"hello", "Unsupported file type"), ("a.emi", b"\0" * 2_000_000, "not a FluCam diffraction frame"),
    ("a.tif", b"II*\x00" + b"\x13" * 500, "no image|could not be read"), ("a.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 100, "could not be read"),
    ("big.emi", b"\0" * (decode.MAX_BYTES + 1), "larger than 40 MB"), ("GaAs.cif", b"data_x", "CIF file. Load it under"),
    ("x.png", png_bytes(np.full((600, 600), 7, np.uint8)), "calibration holds only for 512 x 512"), ("x.png", png_bytes(np.zeros((512, 512), np.uint8)), "blank"),
])
def test_bad_files_are_refused_with_a_message(name, data, message):
    with pytest.raises(decode.UploadError, match=message):
        decode.decode(name, data)


def test_real_space_images_are_refused():
    if not DATA.exists():
        pytest.skip("the project data are not here")
    for path, message in ((next(DATA.glob("22.37.53 Scanning Acquire*.emi")), "Real-space"), (next((DATA / "TIF Files Known").glob("Acquire HAADF*.tif")), "4096 x 4096")):
        with pytest.raises(decode.UploadError, match=message):
            decode.decode(path.name, path.read_bytes())


def test_values_that_are_not_counts_are_marked():
    buffer = io.BytesIO()
    tifffile.imwrite(buffer, (np.random.default_rng(0).random((512, 512)) * 1000 + 0.37).astype(np.float32))
    frame = decode.decode("x.tif", buffer.getvalue())
    assert not frame.true_counts and any("display grey levels" in n for n in frame.notes)
    # Every file but the EMI original may have been turned by other software, also a TIF that kept its counts: all say so.
    picture = decode.decode("x.png", png_bytes(np.random.default_rng(0).integers(0, 255, (512, 512), dtype=np.uint8)))
    example = decode.decode("x.tif", (WORKBENCH / "examples" / "FluCam CCD -518 +329.tif").read_bytes())
    assert [any("turned or mirrored" in n for n in f.notes) for f in (frame, picture, example)] == [True, True, True] and example.true_counts
    for path in flucam_files()[:2]:
        assert not any("turned or mirrored" in n for n in decode.decode(path.name, path.read_bytes()).notes)


# --- Provenance ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("here, origin", [
    ("static/js/linalg.js", "viewer/js/linalg.js"), ("static/js/projection.js", "viewer/js/projection.js"), ("static/js/electron.js", "viewer/js/electron.js"),
    ("examples/GaAs_F-43m.cif", "viewer/examples/GaAs_F-43m.cif"), ("examples/AlGaAs_x0.30_F-43m.cif", "viewer/examples/AlGaAs_x0.30_F-43m.cif"),
    ("examples/GaAs_supplied.cif", "Hackathon Files/GaAs.cif"), ("examples/FluCam CCD -518 +329.tif", "Hackathon Files/Hackathon Files/TIF Files Known/FluCam CCD -518 +329.tif"),
])
def test_files_stated_as_copies_are_copies(here, origin):
    if not (PROJECT / origin).exists():
        pytest.skip("the original is not here")
    assert (WORKBENCH / here).read_bytes() == (PROJECT / origin).read_bytes()
