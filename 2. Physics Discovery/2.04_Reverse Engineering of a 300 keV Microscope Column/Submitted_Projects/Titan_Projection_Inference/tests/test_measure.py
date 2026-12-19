from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import measure

HERE = Path(__file__).resolve().parent
REAL_RUN = HERE.parent / "outputs" / "run_L1_seed3"


# --------------------------------------------------------------- synthetic images


def grating_image(period_px: float, angle_deg: float, radius_px: float, *,
                  size: int = 192, duty: float = 0.65, seed: int = 0,
                  counts: float = 400.0, noisy: bool = False) -> np.ndarray:
    """Illuminated disc times a cross grating, in camera coordinates (y up)."""
    rng = np.random.default_rng(seed)
    rows, cols = np.indices((size, size), dtype=float)
    x = cols - size / 2
    y = -(rows - size / 2)
    theta = np.radians(angle_deg)
    u = (np.cos(theta) * x + np.sin(theta) * y) / period_px
    v = (-np.sin(theta) * x + np.cos(theta) * y) / period_px
    bars = (np.mod(u, 1.0) < 1 - duty) | (np.mod(v, 1.0) < 1 - duty)
    envelope = np.exp(-0.5 * (np.hypot(x, y) / radius_px) ** 2)
    image = (~bars) * envelope
    image = image / image.sum() * image.size * counts
    if noisy:
        image = rng.poisson(image)
    return image.astype(float)


def beam_image(radius_px: float, *, size: int = 128, center=(0.0, 0.0),
               counts: float = 1e5) -> np.ndarray:
    rows, cols = np.indices((size, size), dtype=float)
    x = cols - size / 2 - center[0]
    y = -(rows - size / 2 - center[1])
    image = np.exp(-0.5 * (np.hypot(x, y) / radius_px) ** 2)
    return (image / image.sum() * image.size * counts).astype(float)


def write_run(tmp_path: Path, records: list[dict], images: dict[str, np.ndarray]) -> Path:
    run = tmp_path / "run"
    (run / "images").mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        np.save(run / "images" / name, image)
    (run / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "plan_digest": "x", "level": "L1", "seed": 3,
        "backend": "local", "images": records,
    }))
    return run


def record(shot_id: str, specimen: bool = True, pixel_size_m: float = 56e-6) -> dict:
    return {
        "shot_id": shot_id, "setting_id": shot_id.rsplit("-", 1)[0], "kind": "reference",
        "label": shot_id, "status": "completed", "path": f"images/{shot_id}.npy",
        "commands": {"lens": {}, "deflector": {}}, "specimen": specimen,
        "ht_offset_V": 0.0, "exposure_s": 0.01, "binning": 4,
        "pixel_size_m": pixel_size_m,
    }


# --------------------------------------------------------------------- lattice


@pytest.mark.parametrize("period,angle,radius", [
    (11.9, -8.4, 18.0),
    (9.0, 73.0, 16.0),
    (14.7, 0.8, 22.0),
    (4.9, 45.0, 14.0),
    (20.1, -17.6, 30.0),
])
def test_lattice_recovers_period_and_angle(period, angle, radius):
    image = grating_image(period, angle, radius, seed=7)
    result = measure.measure_lattice(image, 56e-6, ensemble=False)
    assert result["ok"], result["flags"]
    assert abs(result["period_m"] / 56e-6 - period) / period < 0.01
    assert abs(measure.canonical_angle(result["angle_deg"] - angle)) < 1.0
    assert result["period_sigma_m"] > 0
    assert result["angle_sigma_deg"] > 0


def test_lattice_survives_poisson_noise():
    image = grating_image(11.9, -8.4, 18.0, seed=3, counts=40.0, noisy=True)
    result = measure.measure_lattice(image, 56e-6, ensemble=False)
    assert result["ok"]
    assert abs(result["period_m"] / 56e-6 - 11.9) / 11.9 < 0.02


def test_empty_image_has_no_lattice():
    assert measure.measure_lattice(np.zeros((64, 64)), 56e-6)["ok"] is False


# ----------------------------------------------------------------------- beam


def test_centroid_and_radius_of_a_gaussian_beam():
    image = beam_image(12.0, center=(7.0, -5.0))
    beam = measure.beam_centroid(image, 56e-6)
    # ``beam_image`` puts the peak at pixel (size/2 + cx, size/2 + cy); the
    # camera convention places the *centre* of pixel i at (i + 0.5 - n/2) px
    # along x and (n/2 - i - 0.5) px along y, so cx = 7, cy = -5 (five rows
    # above the centre) reads as (+7.5, +4.5) px.
    expected = np.array([7.0 + 0.5, -(-5.0) - 0.5]) * 56e-6
    assert np.allclose(beam["beam_cam_m"], expected, atol=0.15 * 56e-6)
    # a 2D Gaussian of width s has RMS radius s * sqrt(2)
    radius = measure.envelope_radius(image, 56e-6, None)
    assert radius == pytest.approx(12.0 * np.sqrt(2) * 56e-6, rel=0.05)


def test_envelope_radius_ignores_the_grating():
    grating = grating_image(11.9, -8.4, 18.0, seed=1)
    plain = beam_image(18.0)
    with_grating = measure.envelope_radius(grating, 56e-6, 11.9)
    without = measure.envelope_radius(plain, 56e-6, None)
    assert with_grating == pytest.approx(without, rel=0.05)


# ------------------------------------------------------------------- angles


def test_canonical_angle_is_modulo_90():
    assert measure.canonical_angle(81.4) == pytest.approx(-8.6)
    assert measure.canonical_angle(-106.3) == pytest.approx(-16.3)
    assert measure.canonical_angle(0.8) == pytest.approx(0.8)


def test_unwrap_angles_keeps_one_branch():
    raw = [81.4, -8.6, 171.4, -98.6, 261.4]
    unwrapped = measure.unwrap_angles(raw)
    assert unwrapped[0] == 81.4
    assert max(abs(a - 81.4) for a in unwrapped) < 45.0


# ------------------------------------------------------------------ shot level


def test_specimen_out_shot_measures_only_the_beam(tmp_path):
    run = write_run(tmp_path, [record("a0", specimen=False)],
                    {"a0.npy": beam_image(10.0)})
    shot = measure.measure_shot(record("a0", specimen=False), run)
    assert shot["ok"] is True
    assert shot["beam_radius_m"] > 0
    assert "period_m" not in shot
    assert shot["flags"] == []


def test_missing_image_is_flagged(tmp_path):
    run = write_run(tmp_path, [], {})
    shot = measure.measure_shot(record("a0"), run)
    assert shot["ok"] is False
    assert shot["flags"] == ["missing"]


def test_measure_run_writes_a_document(tmp_path):
    records = [record("a0"), record("a1", specimen=False)]
    images = {"a0.npy": grating_image(11.9, -8.4, 18.0, seed=5),
              "a1.npy": beam_image(10.0)}
    run = write_run(tmp_path, records, images)
    document = measure.measure_run(run)
    assert document["n_shots"] == 2
    assert document["n_ok"] == 2
    assert document["grating_period_m"] == measure.GRATING_PERIOD_M
    assert document["extraction_mode"] == "fast_single"
    assert document["extraction_variants"] == 1
    assert document["magnification_range"][0] > 0
    assert len(document["shots"][0]["beam_cam_m"]) == 2


# ------------------------------------------------------------------- rules


def test_grating_period_matches_the_public_specification():
    # Official statement of titan_column_L1: "cross grating, 463 nm period".
    # The value is taken from the public specification, not from the oracle's
    # internal module.
    assert measure.GRATING_PERIOD_M == 463e-9


def test_measure_does_not_import_the_oracle():
    """The extractor must stay usable against the evaluation server."""
    import ast

    source = (HERE.parent / "measure.py").read_text()
    tree = ast.parse(source)
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    assert not any(name.startswith("tem_twin3") for name in modules)
    for forbidden in ("_paraxial_map", ".truth(", "hidden_parameters", "ColumnOracle"):
        assert forbidden not in source


# ------------------------------------------------------------- practice run


@pytest.mark.skipif(not (REAL_RUN / "manifest.json").exists(),
                    reason="outputs/run_L1_seed3 has not been acquired yet")
def test_practice_run_smoke():
    document = measure.measure_run(REAL_RUN, quiet=True)
    assert document["n_shots"] == 37
    assert document["n_ok"] == 37, document["flags"]

    shots = document["shots"]
    assert all("few_variants" in s["flags"] for s in shots)
    assert all(
        set(s["flags"]) <= {"few_variants", "near_nyquist", "no_second_order", "unstable"}
        and (s["shot_id"].endswith("016-a0") or set(s["flags"]) == {"few_variants"})
        for s in shots
    )
    for shot in shots:
        assert 200.0 < shot["magnification"] < 5000.0
        assert shot["period_sigma_m"] > 0
        assert shot["beam_radius_m"] > 0
        # angular continuity: every direction stays within 45 degrees of the first
        assert abs(shot["angle_deg"] - shots[0]["angle_deg"]) < 45.0
        assert shot["quality"]["n_variants"] == 1

    # the same lens stepped in opposite directions moves magnification apart
    by_label = {s["label"]: s for s in shots}
    assert by_label["diffraction_lens=0.9"]["magnification"] < \
        by_label["diffraction_lens=1.1"]["magnification"]
    # a deflected beam moves on the camera, a lens step does not
    moved = np.array(by_label["image_deflector_upper=(0.3,0)"]["beam_cam_m"]) - \
        np.array(by_label["nominal"]["beam_cam_m"])
    assert np.linalg.norm(moved) > 1e-4
