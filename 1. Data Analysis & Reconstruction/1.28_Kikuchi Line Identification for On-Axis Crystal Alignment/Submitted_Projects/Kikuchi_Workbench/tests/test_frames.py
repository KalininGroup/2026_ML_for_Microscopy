"""The analysis and the comparison on the known frames (some minutes; without them: -m "not slow")."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import BLOCKED, DATA, flucam_files, load
from evidence import crystals, cubic
from workbench import analysis, compare, fitting, stage
from workbench.calibration import CAL
from workbench.crystal import gaas

# --- One frame -----------------------------------------------------------------------------------------


def placed(found, uvw=(1, 1, 0)) -> compare.Placement:
    return compare.Placement(uvw, (found["pole"]["x"], found["pole"]["y"]), found["pattern_rotation"])


def test_example_frame(example):
    pattern, found = example
    result = analysis.analyse(pattern)
    assert result["status"] == "accepted" and (result["report"]["d_alpha"], result["report"]["d_beta"]) == pytest.approx((2.484, -2.046), abs=0.003)
    assert len(result["bands"]) == 6 and all(c["passed"] for c in result["checks"])


def test_right_theory_matches_and_wrong_theory_does_not(example):
    pattern, found = example
    place, crystal = placed(found), gaas()
    right = compare.run(pattern, crystal, place)
    assert right["verdict"]["result"] == "match" and right["verdict"]["strong_matched"] == right["verdict"]["strong"] == 8
    assert right["correlation"] == pytest.approx(found["correlation"], abs=1e-6)  # the same model as in the analysis
    assert right["correction"]["d_alpha"] == pytest.approx(2.484, abs=0.003) and right["moved_px"] == 0
    assert right["correction"]["tilt_deg"] == pytest.approx(3.218, abs=0.003)
    assert right["correction"]["tilt_deg"] == pytest.approx(stage.report(pattern.centre, place.pole, place.rotation)["tilt_deg"], abs=1e-9)  # as on the Measured page
    for wrong in (place.turned(place.rotation + 45), replace(place, pole=(place.pole[0] + 10, place.pole[1])), replace(place, uvw=(1, 1, 1))):
        assert compare.run(pattern, crystal, wrong)["verdict"]["result"] == "none"


@pytest.mark.parametrize("name", ["Supplied GaAs.cif (a = 5.7502)", "Al0.3Ga0.7As", "Si"])
def test_tilts_from_the_loaded_structure(example, name):
    """What the page does first: only the position of the loaded structure's pattern is fitted, and the tilts follow from it."""
    pattern, found = example
    place = placed(found)
    result = compare.run(pattern, crystals()[name], place, free=())
    measured = stage.correction(pattern.centre, place.pole)
    assert result["verdict"]["result"] == "match" and result["moved_px"] < 0.5 and result["place"]["rotation"] == pytest.approx(place.rotation)
    assert np.hypot(result["correction"]["d_alpha"] - measured[0], result["correction"]["d_beta"] - measured[1]) < 0.02
    assert result["correction"]["tilt_deg"] == pytest.approx(3.218, abs=0.02)


def test_total_tilt_is_the_angle_to_the_zone_axis():
    """One degree is 1 / deg_per_px pixels in every direction, apart from the small image distortion."""
    centre = (256.0, 255.0)
    for angle in range(0, 360, 45):
        pole = (centre[0] + 3 / CAL.deg_per_px * np.cos(np.radians(angle)), centre[1] + 3 / CAL.deg_per_px * np.sin(np.radians(angle)))
        assert stage.tilt_deg(centre, pole) == pytest.approx(3.0, rel=0.02)
        d_alpha, d_beta = stage.correction(centre, pole)
        assert np.hypot(d_alpha, d_beta) == pytest.approx(stage.tilt_deg(centre, pole), rel=2e-3)  # for small tilts the two moves add up to it
    assert stage.tilt_deg(centre, centre) == 0


def test_scale_and_voltage_of_the_placement_do_not_change_the_tilts(example):
    """A fitted scale follows the lattice parameter of the structure as much as the camera: the larger cell of InAs is
    taken up by a scale below 1. The stage moves must therefore come from the position of the zone axis alone."""
    pattern, found = example
    place = placed(found)
    plain = compare.run(pattern, gaas(), place)["correction"]
    for other in (replace(place, scale=1.05), replace(place, voltage=200e3)):
        assert compare.run(pattern, gaas(), other)["correction"] == plain
    fitted = compare.run(pattern, crystals()["InAs"], place, free=("rotation", "scale"))
    assert 0.92 < fitted["place"]["scale"] < 0.97
    pole, tilts = fitted["place"]["pole"], fitted["correction"]
    assert (tilts["d_alpha"], tilts["d_beta"], tilts["tilt_deg"]) == pytest.approx((*stage.correction(pattern.centre, pole), stage.tilt_deg(pattern.centre, pole)), abs=1e-12)
    assert tilts["tilt_deg"] == pytest.approx(plain["tilt_deg"], abs=0.1)  # with the scale applied it was 0.15 degrees off


def test_a_structure_with_few_bands_gives_no_verdict_and_no_error(example):
    """Simple cubic with a small cell at a high-index axis: at most one band crosses the analysed area, at some rotations none."""
    pattern, found = example
    sparse, place = cubic("simple cubic", 2.2, [("Cu", (0, 0, 0))], ()), replace(placed(found), uvw=(4, 2, 1))
    assert fitting.correlation(pattern.observation, np.zeros_like(pattern.observation.contrast)) == 0.0  # no band, no correlation
    result = compare.run(pattern, sparse, place, search=True)
    assert result["verdict"]["result"] == "unclear" and np.isfinite(result["correlation"])
    assert all(np.isfinite(axis["r"]) for axis in compare.rank_axes(pattern, sparse, place, count=4)["axes"])


def test_fit_finds_the_way_back(example):
    pattern, found = example
    place = placed(found)
    start = replace(place, pole=(place.pole[0] + 4, place.pole[1] - 3), rotation=place.rotation + 1.5)
    end = compare.run(pattern, gaas(), start, free=("rotation",))
    assert np.hypot(*np.subtract(end["place"]["pole"], place.pole)) < 0.3 and end["place"]["rotation"] == pytest.approx(place.rotation, abs=0.3)
    assert end["moved_px"] == pytest.approx(5, abs=0.3) and end["verdict"]["result"] == "match"


@pytest.mark.parametrize("dx, dy, turn", [(-70, 60, 40), (-40, 80, -30), (30, 45, 20)])
def test_fit_from_a_far_start_never_claims_a_match(example, dx, dy, turn):
    """The fit only finds the nearest optimum. It may stop, or end in a wrong place; then the verdict must say so."""
    pattern, found = example
    place = placed(found)
    try:
        end = compare.run(pattern, gaas(), replace(place, pole=(place.pole[0] + dx, place.pole[1] + dy), rotation=place.rotation + turn), free=("rotation", "scale"))
    except ValueError as error:
        assert "ran away" in str(error)
    else:
        assert end["verdict"]["result"] == "none"


def test_rotation_search(example):
    """Any start finds the rotation; of the two equal ones (180 degrees apart) the nearer is taken."""
    pattern, found = example
    place = placed(found)
    for offset, expected in ((60, 0), (130, 180), (-100, 180)):
        turned, r = compare.find_rotation(pattern, gaas(), place.turned(place.rotation + offset))
        assert abs((turned.rotation - place.rotation - expected + 180) % 360 - 180) < 0.5, offset
        assert r == pytest.approx(compare.find_rotation(pattern, gaas(), place)[1], abs=0.01)


def test_zone_axis_ranking(example):
    pattern, found = example
    ranked = compare.rank_axes(pattern, gaas(), placed(found), count=4)["axes"]
    assert ranked[0]["uvw"] == [1, 1, 0] and ranked[0]["current"] and ranked[0]["r"] > 1.2 * ranked[1]["r"]


def test_band_offsets_are_measured_correctly(example):
    """The image is replaced by the model itself, shifted by a known amount: every band must show its part of the shift."""
    pattern, found = example
    place, crystal, shift = placed(found), gaas(), np.array([1.5, -1.0])
    observation = pattern.observation
    moved = compare._model(crystal, replace(place, pole=tuple(np.add(place.pole, shift))), observation)
    fake = SimpleNamespace(observation=SimpleNamespace(window=observation.window, contrast=moved, valid=observation.valid))
    bands = compare.measure_bands(fake, crystal, place, compare._model(crystal, place, observation))
    turn = fitting.orientation(fitting.theory_frame(crystal, place.uvw), place.geometry, observation.window.centre, place.pole)
    strong = [b for b in bands if b["strength"] >= compare.STRONG and b["offset_px"] is not None]
    assert len(strong) == 8
    for b in strong:
        normal, _ = fitting.centreline(crystal.normal(b["hkl"]), turn, place.geometry, observation.window.centre)
        assert b["offset_px"] == pytest.approx(normal @ shift, abs=0.35), b["hkl"]
        assert b["matched"]


def test_comparison_needs_a_beam():
    pattern = analysis.Pattern("x", SimpleNamespace(counts=np.ones((512, 512))))
    with pytest.raises(ValueError, match="No direct beam"):
        compare.run(pattern, gaas(), compare.Placement((1, 1, 0), (255.0, 255.0)))


def test_verdict_rules():
    def bands(matched, total, strength=0.5):
        return [dict(matched=i < matched, strength=strength, offset_px=0.5) for i in range(total)]
    assert compare.verdict(0.5, dict(best=0.2), bands(8, 8))["result"] == "match"
    assert compare.verdict(0.5, dict(best=0.45), bands(8, 8))["result"] == "partial"  # turned theory fits almost as well
    assert compare.verdict(0.5, dict(best=0.2), bands(5, 8))["result"] == "partial"
    assert compare.verdict(0.5, dict(best=0.2), bands(3, 8))["result"] == "none"
    assert compare.verdict(0.1, dict(best=0.05), bands(8, 8))["result"] == "none"
    assert compare.verdict(0.5, dict(best=0.2), bands(2, 2) + bands(9, 9, 0.05))["result"] == "unclear"  # weak bands do not count
    assert compare.verdict(0.1, dict(best=0.05), bands(2, 2))["result"] == "unclear"  # decided first, whatever the correlation; the page gives no tilts for it


# --- All known frames ----------------------------------------------------------------------------------


@pytest.mark.slow
def test_known_frames_against_the_report_table(detections, correction_table):
    by_time = {row["time"]: row for row in correction_table}
    accepted = {name: d for name, d in detections.items() if not d["found"]["reasons"]}
    assert len(detections) == 19 and len(accepted) == 15 and len({d["md5"] for d in accepted.values()}) == len(correction_table) == 14
    for name, d in accepted.items():
        row = by_time[name[:5].replace(".", ":")]
        tilts = stage.correction(d["centre"], (d["found"]["pole"]["x"], d["found"]["pole"]["y"]))
        assert tilts == pytest.approx((float(row["d_alpha"]), float(row["d_beta"])), abs=0.003), name
        for method in ("solver", "network"):  # the two methods of the hackathon code
            m = d["cross"][method]
            assert m["reliable"] and np.hypot(m["d_alpha"] - tilts[0], m["d_beta"] - tilts[1]) < 0.4, (name, method)


@pytest.mark.slow
def test_haadf_blocked_frames_are_refused_by_every_method(detections):
    refused = {name: d for name, d in detections.items() if d["found"]["reasons"]}
    assert {name[:8] for name in refused} == set(BLOCKED)
    for name, d in refused.items():
        assert "HAADF" in d["found"]["reasons"][0] and "pole" not in d["found"], name
        assert not d["cross"]["solver"].get("reliable") and not d["cross"]["network"].get("reliable"), name


def _verdicts(path):
    pattern = load(path)
    found = analysis.detect(pattern)
    if found["reasons"]:
        return None
    place, crystal = placed(found), gaas()
    cases = dict(right=(crystal, place), turned=(crystal, place.turned(place.rotation + 45)), shifted=(crystal, replace(place, pole=(place.pole[0] + 6, place.pole[1]))),
                 copper=(crystals()["Cu"], place))
    out = {k: compare.run(pattern, *v)["verdict"]["result"] for k, v in cases.items()}
    # As the page does it with the supplied CIF: the position of its pattern is fitted, the tilts follow.
    own, measured = compare.run(pattern, crystals()["Supplied GaAs.cif (a = 5.7502)"], place, free=()), stage.correction(pattern.centre, place.pole)
    out.update(supplied=own["verdict"]["result"], away=float(np.hypot(own["correction"]["d_alpha"] - measured[0], own["correction"]["d_beta"] - measured[1])))
    return path.name, out


@pytest.mark.slow
def test_verdicts_on_the_known_frames():
    """README, section "Evidence": GaAs always matches; a wrong rotation or a shift of 6 px never does; copper sometimes does.
    The supplied CIF, fitted on its own, gives the measured tilts to 0.03 degrees."""
    if not flucam_files():
        pytest.skip("the project data are not here")
    with ProcessPoolExecutor(2) as pool:
        results = dict(r for r in pool.map(_verdicts, flucam_files()) if r)
    assert len(results) == 15
    assert all(v["right"] == "match" and v["turned"] == "none" and v["shifted"] == "none" for v in results.values()), results
    assert all(v["supplied"] == "match" and v["away"] < 0.03 for v in results.values()), results
    copper = [v["copper"] for v in results.values()]
    assert 0 < copper.count("match") < 15  # a match does not identify the material, as the page says


@pytest.mark.slow
def test_jpg_export_agrees_with_its_emi_file(detections):
    """The JPG export of frame 22:53 holds grey levels only; it is accepted and lies 0.01 degrees from the EMI result."""
    path = next((DATA / "TIF Files Known").glob("*.jpg"))
    pattern = load(path)
    found = analysis.detect(pattern)
    reference = next(d for name, d in detections.items() if name.startswith("22.53"))
    assert not found["reasons"]
    assert np.hypot(found["pole"]["x"] - reference["found"]["pole"]["x"], found["pole"]["y"] - reference["found"]["pole"]["y"]) * CAL.deg_per_px < 0.05
    assert any("less reliable" in n for n in pattern.frame.notes) and any("turned or mirrored" in n for n in pattern.frame.notes)
